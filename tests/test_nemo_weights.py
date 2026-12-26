import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from heretic.nemo_weights import NemoWeights

GDP = "layers.0.attention.wo.weight"
DENSE = "layers.1.ffn.ffn.w2.weight"
DSA = "layers.3.attention.wo.weight"
SHARED = "layers.3.shared_experts.w2.weight"
ROUTED = "layers.3.routed_expert_up_proj.weight"
SCALE = "layers.3.attention.wo.qscale_weight"
EXPERT = "layers.3.experts.0.w2.weight"
INDEX = "consolidated.safetensors.index.json"
SHARD = "consolidated-00001-of-00002.safetensors"
OTHER = "consolidated-00002-of-00002.safetensors"


class NemoWeightsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "base"
        self.destination = Path(temp.name) / "export"
        self.source.mkdir()
        params = {
            "hybrid_layer_pattern": "M-M*E",
            "n_layers": 5,
            "dim": 4,
            "hidden_dim": 128,
            "n_heads": 2,
            "head_dim": 32,
            "gdp": {"n_v_heads": 1, "v_head_dim": 32},
            "moe": {"expert_hidden_dim": 96, "expert_latent_dim": 32},
            "quantization": {"block_size_out": 1, "block_size_in": 32},
        }
        (self.source / "params.json").write_text(json.dumps(params))
        (self.source / "tekken.json").write_text("{}")
        (self.source / "LICENSE.md").write_text("License")
        self.index: dict[str, dict] = {"metadata": {"total_size": 0}, "weight_map": {}}
        self.tensors = {
            SHARD: {
                GDP: torch.ones(4, 32, dtype=torch.bfloat16),
                DENSE: torch.ones(4, 128, dtype=torch.bfloat16),
                "layers.2.attention.wo.weight": torch.ones(4, 32, dtype=torch.bfloat16),
                DSA: torch.ones(4, 64, dtype=torch.bfloat16),
                "layers.1.ffn.ffn.w2.qscale_weight": torch.full((4, 4), 0.125),
            },
            OTHER: {
                SHARED: torch.ones(4, 96, dtype=torch.bfloat16),
                ROUTED: torch.ones(4, 32, dtype=torch.bfloat16),
                SCALE: torch.full((4, 2), 0.5),
                EXPERT: torch.arange(64, dtype=torch.uint8),
            },
        }
        for shard, tensors in self.tensors.items():
            save_file(tensors, self.source / shard, metadata={"format": "native"})
            for name, value in tensors.items():
                self.index["weight_map"][name] = shard
                self.index["metadata"]["total_size"] += value.nbytes
        self.write_index()
        self.weights = NemoWeights(self.source)

    def write_index(self):
        (self.source / INDEX).write_text(json.dumps(self.index))

    def test_logical_blocks_and_selected_fp16(self):
        self.assertEqual(
            self.weights.blocks,
            [
                {"attn.o_proj": [GDP], "mlp.down_proj": [DENSE]},
                {"attn.o_proj": ["layers.2.attention.wo.weight"]},
                {"attn.o_proj": [DSA], "mlp.down_proj": [SHARED, ROUTED]},
            ],
        )
        value = self.weights.load(DSA)
        self.assertEqual(value.device.type, "cpu")
        torch.testing.assert_close(value, self.tensors[SHARD][DSA].half())
        with self.assertRaises(ValueError):
            self.weights.load(EXPERT)

    def test_standalone_export_preserves_original_and_all_unedited_bytes(self):
        original = {p.name: p.read_bytes() for p in self.source.iterdir()}
        edit = torch.zeros(4, 64)
        edit[:, 0] = -448
        edit[:, 32] = 449.9
        edit[0, 0] = 0
        edit[1, 0] = 1.002
        self.destination.mkdir()
        self.weights.export(self.destination, {DSA: edit, ROUTED: torch.zeros(4, 32)})
        self.assertEqual(
            original, {p.name: p.read_bytes() for p in self.source.iterdir()}
        )
        self.assertEqual(set(original), {p.name for p in self.destination.iterdir()})
        for name in original.keys() - {SHARD, OTHER}:
            self.assertEqual(original[name], (self.destination / name).read_bytes())

        exported = NemoWeights(self.destination)
        torch.testing.assert_close(exported.load(DSA), edit.bfloat16().half())
        torch.testing.assert_close(exported.load(ROUTED), torch.zeros(4, 32).half())
        scales = load_file(self.destination / OTHER)[SCALE]
        self.assertGreater(scales[0, 0].item(), 0)
        torch.testing.assert_close(scales[1:, 0], torch.tensor([2**-8, 1.0, 1.0]))
        torch.testing.assert_close(scales[:, 1], torch.full((4,), 2.0))

        for shard in (SHARD, OTHER):
            result = bytearray((self.destination / shard).read_bytes())
            start = 8 + int.from_bytes(result[:8], "little")
            header = json.loads(result[8:start])
            for key in {DSA, SCALE, ROUTED} & header.keys():
                begin, end = header[key]["data_offsets"]
                result[start + begin : start + end] = original[shard][
                    start + begin : start + end
                ]
            self.assertEqual(result, original[shard])

    def test_reject_invalid_edits_before_copy(self):
        for key, edit in (
            (EXPERT, torch.zeros(64)),
            (DSA, torch.zeros(4, 32)),
            (DSA, torch.full((4, 64), float("nan"))),
            (DSA, torch.full((4, 64), float("inf"))),
            (DSA, torch.full((4, 64), 65504.0)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.weights.export(self.destination, {key: edit})
            self.assertFalse(self.destination.exists())

    def test_unsafe_destination_and_failed_copy(self):
        for path in (self.source, self.source / "nested", self.source.parent):
            with self.assertRaises(ValueError):
                self.weights.export(path, {})
        self.destination.symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.weights.export(self.destination, {})
        self.destination.unlink()
        with patch("heretic.nemo_weights.shutil.copyfile", side_effect=OSError):
            with self.assertRaises(OSError):
                self.weights.export(self.destination, {})
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_reject_unsafe_or_inconsistent_index(self):
        for shard in (f"../base/{SHARD}", str(self.source / SHARD), OTHER):
            with self.subTest(shard=shard):
                self.index["weight_map"][DSA] = shard
                self.write_index()
                with self.assertRaises(ValueError):
                    NemoWeights(self.source)

    def test_reject_bad_writer_and_scale_layout(self):
        for shard, name, invalid in (
            (SHARD, DSA, torch.zeros(4, 64)),
            (OTHER, SCALE, torch.zeros(2, 4)),
        ):
            tensors = self.tensors[shard]
            save_file({**tensors, name: invalid}, self.source / shard)
            with self.assertRaisesRegex(ValueError, name):
                NemoWeights(self.source)
            save_file(tensors, self.source / shard)
