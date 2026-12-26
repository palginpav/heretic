# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from heretic import nemo_runtime as rt
from heretic.utils import Prompt


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        cache = Path(__file__).resolve().parents[1] / ".cache"
        cache.mkdir(exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)

    def test_tp_order_and_validation(self):
        def files():
            for i in range(4):
                order = [("a", 2), ("b", 1)]
                if i % 2:
                    order.reverse()
                with (self.folder / f"result-{i}.bin").open("wb") as file:
                    file.write(json.dumps(order).encode() + b"\n")
                    for name, _ in order:
                        np.array(
                            [i, 10 + i] if name == "a" else [20 + i], dtype="<f2"
                        ).tofile(file)

        files()
        data = rt._results(self.folder, {"a": 2, "b": 1})
        self.assertEqual(data["a"].tolist(), [0, 10, 1, 11, 2, 12, 3, 13])
        self.assertEqual(data["b"].tolist(), [20, 21, 22, 23])
        self.assertEqual(data["a"].dtype, torch.float16)
        self.assertFalse(any(self.folder.iterdir()))
        for bad in [
            b'[["a",2],["a",1]]\n',
            b'[["a",2],["b",1]]\n',
            b'[["a",2],["b",1]]\n' + b"\xff" * 6,
        ]:
            files()
            (self.folder / "result-2.bin").write_bytes(bad)
            with self.assertRaises(ValueError):
                rt._results(self.folder, {"a": 2, "b": 1})

    def test_snapshot_replaces_and_restores_by_column(self):
        runtime = rt.NemoRuntime.__new__(rt.NemoRuntime)
        runtime.directory = self.folder
        runtime.active = {"a"}
        base = torch.arange(16).half().reshape(2, 8)
        weights = Mock(shapes={"a": (2, 8), "b": (2, 8)})
        weights.load.return_value = base
        runtime.weights = weights
        with self.assertRaises(ValueError):
            runtime.replace({"b": base.float()})
        with self.assertRaises(ValueError):
            runtime.replace({"unknown": base})
        runtime.replace({"a": base + 100})
        runtime.replace({"b": base + 50})
        self.assertEqual(runtime._stage(), ["a", "b"])
        weights.load.assert_called_once_with("a")
        for i in range(4):
            actual = np.fromfile(self.folder / f"edit-{i}.bin", dtype="<f2").reshape(
                4, 2
            )
            expected = torch.cat((base, base + 50))[:, i * 2 : i * 2 + 2]
            np.testing.assert_array_equal(actual, expected.numpy())

    def test_cache_identity_and_integrity(self):
        base = self.folder
        for name in (
            "params.json",
            "tekken.json",
            "consolidated.safetensors.index.json",
            "consolidated-1.safetensors",
        ):
            (base / name).write_text("{}")
        path = rt._pack_path(base)
        (base / "tekken.json").write_text("different")
        self.assertNotEqual(path, rt._pack_path(base))
        (base / "pack_meta.json").write_text(
            json.dumps(
                {
                    "source_model": str(base),
                    "model_arch": "Mistral5ForConditionalGeneration",
                    "tp_size": 4,
                    "expert_quant": "mxfp4",
                    "lm_head_sharded": True,
                    "total_disk_bytes": 4,
                }
            )
        )
        for i in range(4):
            (base / f"rank{i}.1cw").write_bytes(b"0")
        rt._check_pack(base, base)
        (base / "rank3.1cw").write_bytes(b"")
        with self.assertRaises(ValueError):
            rt._check_pack(base, base)

    def test_one_engine_no_stale_edits_or_reuse_on_error(self):
        cache = self.folder
        binary = cache / "onecat"
        binary.write_text("""#!/usr/bin/env python3
import json,sys
def send(**fields):print('HERETIC '+json.dumps(fields),flush=True)
send(ready=1,prefill=2048,context=4096)
for line in sys.stdin:
    job=json.loads(line)
    if job['user']=='fail':
        sys.exit(1)
    send(text=','.join(job['changes']),tokens=2,first=0)
""")
        binary.chmod(0o700)
        (cache / "lib1cat_sm70.so").touch()
        lock = cache / "lock"
        lock.touch()
        weights = Mock(shapes={str(i): (2, 8) for i in range(100)}, blocks=[{}] * 40)
        weight = torch.ones(2, 8, dtype=torch.float16)
        weights.load.return_value = weight
        with (
            patch.multiple(
                rt,
                _CACHE=cache,
                _BINARY=binary,
                _LIBRARY=cache,
                _LOCK=lock,
                _LOG=cache / "log",
            ),
            patch.object(rt, "_pack", return_value=cache),
            patch.object(rt, "NemoWeights", return_value=weights),
        ):
            engine = rt.NemoRuntime(cache)
            self.addCleanup(engine.close)
            with self.assertRaisesRegex(RuntimeError, "LLRunner"):
                rt.NemoRuntime(cache)

            def run(user="test"):
                return engine.request(
                    Prompt(system="system", user=user), "", "generate", 2
                )[0]

            engine.replace({"1": weight})
            self.assertEqual(run(), "1")
            self.assertEqual(run(), "")
            self.assertEqual(engine.last_generated_tokens, 2)
            engine.replace({"2": weight})
            self.assertEqual(run(), "1,2")
            engine.replace({})
            self.assertEqual(run(), "2")
            with self.assertRaisesRegex(RuntimeError, "terminated"):
                run("fail")
            with self.assertRaisesRegex(RuntimeError, "closed"):
                run()
            self.assertFalse(engine.directory.exists())
            self.assertTrue(engine.lock.closed)
