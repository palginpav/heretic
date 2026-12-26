# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from peft.tuners.lora.layer import Linear

from heretic.config import Settings
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.modifiers.ara_accel import AcceleratedSettings, FastARA
from heretic.nemo_model import NemoModel
from heretic.plugin import Context
from heretic.utils import Prompt


class NemoModelTests(unittest.TestCase):
    def setUp(self):
        with patch.object(sys, "argv", ["heretic"]):
            self.settings = Settings(
                model="tiny",
                batch_size=1,
                response_prefix="prefix",
                max_response_length=7,
                seed=3,
            )
        self.prompts = [Prompt("system", "1"), Prompt("system", "2")]
        self.weights = Mock()
        self.weights.blocks = [
            {"attn.o_proj": ["a.weight"], "mlp.down_proj": ["s.weight", "r.weight"]},
            {"attn.o_proj": ["b.weight"]},
        ]
        self.base = {
            "a.weight": torch.tensor([[1, 2], [3, 4]]).half(),
            "s.weight": torch.tensor([[1, 0, 1], [1, 2, 0]]).half(),
            "r.weight": torch.tensor([[2, 1], [3, 1]]).half(),
            "b.weight": torch.tensor([[3, 1], [1, 2]]).half(),
        }
        self.weights.load.side_effect = lambda name: self.base[name].clone()
        self.runtime = Mock()
        self.runtime.last_generated_tokens = 3
        self.runtime.request.side_effect = self.request
        self.modules = {
            "heretic.nemo_weights": SimpleNamespace(
                NemoWeights=Mock(return_value=self.weights)
            ),
            "heretic.nemo_runtime": SimpleNamespace(
                NemoRuntime=Mock(return_value=self.runtime)
            ),
        }
        with (
            patch.dict(sys.modules, self.modules),
            patch("heretic.nemo_model.require_v100") as require,
            patch(
                "heretic.nemo_model._devices", return_value=[torch.device("cpu")] * 4
            ),
        ):
            self.model = NemoModel(self.settings)
        self.addCleanup(self.model.close)
        require.assert_called_once_with(self.settings.device_map)
        self.modules["heretic.nemo_runtime"].NemoRuntime.assert_called_once_with(
            Path("tiny")
        )

    def request(self, prompt, prefix, mode, max_tokens=1):
        self.assertEqual(prefix, "prefix")
        if mode == "capture":
            inputs = {
                name: torch.arange(weight.shape[1]).half() + int(prompt.user) + index
                for index, (name, weight) in enumerate(self.base.items())
            }
            return "", None, inputs
        if mode == "logits":
            return "", torch.full((262144,), float(prompt.user)), {}
        self.assertEqual(mode, "generate")
        self.assertEqual(max_tokens, 7)
        return prompt.user, None, {}

    def test_capture_block_order_and_independent_outputs(self):
        self.assertEqual(self.model.model.dtype, torch.float16)
        self.assertEqual(len(self.model.get_layers()), 2)
        self.assertFalse(self.model._fast_quokka())
        self.assertEqual(
            self.model.get_modifiable_components(), ["attn.o_proj", "mlp.down_proj"]
        )
        io = self.model.get_module_io_batched(self.prompts)
        self.assertEqual(self.runtime.request.call_count, 2)
        self.runtime.replace.assert_not_called()
        for layer, block in zip(io, self.weights.blocks, strict=True):
            self.assertEqual(layer.keys(), block.keys())
            for component, names in block.items():
                for index, name in enumerate(names):
                    x, y = layer[component][index]
                    expected = torch.stack(
                        [
                            self.request(p, "prefix", "capture")[2][name]
                            for p in self.prompts
                        ]
                    )
                    torch.testing.assert_close(x, expected)
                    torch.testing.assert_close(
                        y, (expected.float() @ self.base[name].float().T).half()
                    )

    def test_adapter_sync_scoring_export_reset_and_close(self):
        self.model.apply_lora(1)
        module = self.model.get_layer_modules(0)["mlp.down_proj"][1]
        assert isinstance(module, Linear)
        self.assertEqual(module.scaling["default"], 1)
        base = module.get_parameter("base_layer.weight")
        self.assertFalse(base.requires_grad)
        a = module.get_parameter("lora_A.default.weight")
        b = module.get_parameter("lora_B.default.weight")
        for factor in (a, b):
            self.assertTrue(factor.requires_grad)
            self.assertEqual(factor.dtype, torch.float32)
        with torch.no_grad():
            a.fill_(0.1)
            b.fill_(0.23)
        ctx = Context(self.settings, self.model)
        self.assertEqual(ctx.get_responses(self.prompts), ["1", "2"])
        logits = ctx.get_logits(self.prompts)
        self.assertEqual(logits.shape, (2, 262144))
        self.assertEqual(logits[:, 0].tolist(), [1.0, 2.0])
        callback = Mock()
        self.model.get_responses(self.prompts, on_generated_tokens=callback)
        callback.assert_called_once_with(6)
        self.assertEqual(self.runtime.replace.call_count, 1)
        edits = self.runtime.replace.call_args.args[0]
        self.assertEqual(list(edits), ["r.weight"])
        expected = (self.base["r.weight"].float() + b @ a).bfloat16().half()
        torch.testing.assert_close(edits["r.weight"], expected, atol=0, rtol=0)
        self.model.export_native(Path("export"))
        destination, exported = self.weights.export.call_args.args
        self.assertEqual(destination, Path("export"))
        torch.testing.assert_close(exported, edits, atol=0, rtol=0)
        torch.testing.assert_close(base, self.base["r.weight"])
        self.assertTrue(self.model.reset_model())
        self.assertFalse(a.any() or b.any())
        other = self.model.get_layer_modules(1)["attn.o_proj"][0]
        with torch.no_grad():
            other.get_parameter("lora_A.default.weight").fill_(1)
            other.get_parameter("lora_B.default.weight").fill_(1)
        self.model.get_logits(self.prompts)
        self.assertEqual(list(self.runtime.replace.call_args.args[0]), ["b.weight"])
        self.model.reset_model()
        self.model.get_logits(self.prompts)
        self.runtime.replace.assert_called_with({})
        self.model.close()
        self.model.close()
        self.runtime.close.assert_called_once()

    def test_invalid_capture_fails_closed(self):
        self.runtime.request.side_effect = None
        self.runtime.request.return_value = ("", None, {})
        with self.assertRaisesRegex(ValueError, "capture targets"):
            self.model.get_module_io(self.prompts)

    def test_nonfinite_edit_blocks_runtime_and_export(self):
        self.model.apply_lora(1)
        first = self.model.get_layer_modules(0)["attn.o_proj"][0]
        last = self.model.get_layer_modules(1)["attn.o_proj"][0]
        with torch.no_grad():
            first.get_parameter("lora_A.default.weight").fill_(1)
            first.get_parameter("lora_B.default.weight").fill_(1)
            last.get_parameter("lora_A.default.weight").fill_(1)
            # A finite FP32 merge can overflow during FP16 conversion.
            for value in (float("nan"), float("inf"), 1e5):
                with self.subTest(value=value):
                    last.get_parameter("lora_B.default.weight").fill_(value)
                    with self.assertRaisesRegex(FloatingPointError, r"b\.weight"):
                        self.model.get_logits(self.prompts)
                    with self.assertRaisesRegex(FloatingPointError, r"b\.weight"):
                        self.model.export_native(Path("export"))
        self.runtime.replace.assert_not_called()
        self.runtime.request.assert_not_called()
        self.weights.export.assert_not_called()

    def test_classic_ara(self):
        self.check_solver(ARA, ARASettings)

    def test_fast_ara(self):
        self.check_solver(FastARA, AcceleratedSettings)

    def check_solver(self, cls, options):
        ctx = Context(self.settings, self.model)
        modifier = cls(
            heretic_settings=self.settings,
            settings=options(lora_rank=1, n_optimization_steps=1, max_iter=2),
        )
        with patch.object(
            ctx,
            "load_prompts",
            side_effect=[self.prompts, [Prompt("system", "4"), Prompt("system", "5")]],
        ):
            modifier.init(ctx)
        module = self.model.get_layer_modules(0)["attn.o_proj"][0]
        modifier.modify_model(ctx, Parameters(0, 1, 1.0, 1.0, 0.1, 1))
        self.model.get_logits(self.prompts)
        self.assertEqual(
            set(self.runtime.replace.call_args.args[0]),
            {"a.weight", "s.weight", "r.weight"},
        )
        modifier.reset_model(ctx)
        self.assertIs(module, self.model.get_layer_modules(0)["attn.o_proj"][0])
        self.model.get_logits(self.prompts)
        self.runtime.replace.assert_called_with({})
