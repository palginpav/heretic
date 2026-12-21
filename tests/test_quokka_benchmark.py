# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import torch
from torch import FloatTensor, LongTensor
from transformers import BatchEncoding
from transformers.generation import GenerateDecoderOnlyOutput

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model, quokka_mode
from heretic.quokka_benchmark import DECODE_TOKENS, PROMPTS, run_benchmark
from heretic.utils import Prompt

ROOT = Path(__file__).resolve().parents[1]


class QuokkaBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache/tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "benchmark.json"
        self.model = Mock()
        self.model.settings = SimpleNamespace(
            model="test/local/model",
            response_prefix="</think>\n\n",
            system_prompt="Be helpful.",
            quantization=QuantizationMethod.BNB_4BIT,
        )
        self.model.dtype = torch.float16
        self.counts = None
        self.calls = []

    @contextmanager
    def fast_decode(self, model):
        self.assertIs(model, self.model.model)
        self.assertIsNone(self.counts)
        counts = {"gdn": 0, "conv": 0}
        self.counts = counts
        try:
            yield counts
        finally:
            self.counts = None

    def generate(self, prompts, **kwargs):
        fast = self.counts is not None
        batch = len(prompts)
        self.calls.append((fast, tuple(prompts), kwargs))
        if fast:
            self.counts["gdn"] += batch
            self.counts["conv"] += batch * 2
            if batch == 8:
                # OOM must restore the original model and still write a report.
                raise torch.cuda.OutOfMemoryError("out of memory")
        inputs = BatchEncoding({"input_ids": torch.ones((batch, 3), dtype=torch.long)})
        tokens = torch.arange(DECODE_TOKENS).repeat(batch, 1)
        if fast and batch == 2:
            tokens[0, 0] = 123
        return inputs, torch.cat([inputs["input_ids"], tokens], dim=1)

    def test_benchmark_warms_and_measures_same_prompts_reports_mismatch_and_oom(self):
        self.model.generate.side_effect = self.generate
        # Two monotonic measurements per successful mode, with fast runs
        # slower than original ones to exercise the slowdown report.
        times = [0, 1, 1, 3] * 3 + [0, 1]
        with (
            patch.dict(
                sys.modules,
                {
                    "heretic.quokka_kernels": SimpleNamespace(
                        fast_decode=self.fast_decode
                    )
                },
            ),
            patch("heretic.quokka_benchmark.torch.cuda.device_count", return_value=2),
            patch(
                "heretic.quokka_benchmark.torch.cuda.get_device_name",
                return_value="V100",
            ),
            patch("heretic.quokka_benchmark.torch.cuda.synchronize") as synchronize,
            patch(
                "heretic.quokka_benchmark.torch.cuda.reset_peak_memory_stats"
            ) as reset,
            patch(
                "heretic.quokka_benchmark.torch.cuda.max_memory_allocated",
                return_value=12345,
            ),
            patch(
                "heretic.quokka_benchmark.torch.cuda.max_memory_reserved",
                return_value=23456,
            ),
            patch(
                "heretic.quokka_benchmark.time",
                SimpleNamespace(perf_counter=Mock(side_effect=times)),
            ),
            patch("heretic.quokka_benchmark.empty_cache") as clear_cache,
            patch("heretic.quokka_benchmark.print") as output,
            patch.dict(os.environ, {"HERETIC_PROGRESS": "0"}),
        ):
            report = run_benchmark(self.model, self.path)

        self.assertEqual(
            json.loads(self.path.read_text())["batches"], report["batches"]
        )
        self.assertIsNone(self.counts)
        self.assertEqual(clear_cache.call_count, 8)
        self.assertEqual(reset.call_count, 14)
        self.assertEqual(synchronize.call_count, 42)
        self.assertEqual(len(self.calls), 15)
        for offset in range(0, 12, 4):
            calls = self.calls[offset : offset + 4]
            self.assertEqual([call[0] for call in calls], [False, False, True, True])
            for _, prompts, kwargs in calls:
                self.assertEqual(prompts, calls[0][1])
                self.assertEqual(kwargs["min_new_tokens"], DECODE_TOKENS)
                self.assertEqual(kwargs["max_new_tokens"], DECODE_TOKENS)
                self.assertTrue(kwargs["use_cache"])

        rows = report["batches"]
        self.assertEqual([row["batch_size"] for row in rows], [1, 2, 4, 8])
        for row in rows[:3]:
            batch = row["batch_size"]
            self.assertEqual(row["original"]["generated_tokens"], batch * DECODE_TOKENS)
            self.assertEqual(
                row["original"]["tokens_per_second"], batch * DECODE_TOKENS
            )
            self.assertEqual(
                row["fast"]["kernel_calls"], {"gdn": batch, "conv": batch * 2}
            )
            self.assertEqual(
                row["fast"]["peak_memory"],
                [
                    {
                        "device": i,
                        "peak_allocated_bytes": 12345,
                        "peak_reserved_bytes": 23456,
                    }
                    for i in range(2)
                ],
            )
            self.assertEqual(row["speedup"], 0.5)
        self.assertTrue(rows[0]["tokens_match"])
        self.assertFalse(rows[1]["tokens_match"])
        self.assertTrue(rows[2]["tokens_match"])
        self.assertEqual(rows[3]["fast"]["status"], "oom")
        self.assertIsNone(rows[3]["tokens_match"])
        self.assertIsNone(rows[3]["speedup"])
        messages = "\n".join(call.args[0] for call in output.call_args_list)
        self.assertIn("MISMATCH", messages)
        self.assertIn("slower", messages)
        self.assertIn("CUDA out of memory", messages)

    def test_model_fast_mode_wraps_generation_and_restores_after_failure(self):
        trusted = self.path.parent / "Matilda-Quokka-1-40B"
        trusted.mkdir()
        model = Model.__new__(Model)
        model.settings = cast(
            Settings, SimpleNamespace(model=str(trusted), response_prefix=None)
        )
        model.supports_system_role = True
        model.tokenizer = Mock(pad_token_id=0)
        model.tokenizer.apply_chat_template.return_value = ["chat"]
        model.tokenizer.return_value = BatchEncoding(
            {"input_ids": torch.ones((1, 3), dtype=torch.long)}
        )
        model.model = Mock(device=torch.device("cpu"))
        self.model.model = model.model
        prompts = [Prompt(system="", user="hello")]

        def inference(**kwargs):
            self.assertIsNotNone(self.counts)
            self.assertFalse(kwargs["do_sample"])
            return torch.zeros((1, 4), dtype=torch.long)

        model.model.generate.side_effect = inference
        with (
            patch("heretic.model.QUOKKA_MODEL_PATH", trusted),
            patch.dict(
                os.environ,
                {
                    "HERETIC_TRUSTED_MODEL_PATH": str(trusted),
                    "HERETIC_QUOKKA_MODE": "fast",
                    "HERETIC_REQUIRE_V100": "1",
                },
            ),
            patch.dict(
                sys.modules,
                {
                    "heretic.quokka_kernels": SimpleNamespace(
                        fast_decode=self.fast_decode
                    )
                },
            ),
        ):
            self.assertEqual(quokka_mode(str(trusted)), "fast")
            self.assertIsNone(quokka_mode("unrelated/model"))
            model.generate(prompts, max_new_tokens=3)
            self.assertIsNone(self.counts)

            model.model.generate.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                model.generate(prompts, max_new_tokens=3)
            self.assertIsNone(self.counts)

            model.model.generate.side_effect = lambda **kwargs: self.assertIsNone(
                self.counts
            )
            model.generate(prompts, max_new_tokens=1)
            for mode in ("benchmark", "benchmark-long"):
                with patch.dict(os.environ, {"HERETIC_QUOKKA_MODE": mode}):
                    self.assertEqual(quokka_mode(str(trusted)), mode)
                    model.generate(prompts, max_new_tokens=3)
            with patch.dict(os.environ, {"HERETIC_REQUIRE_V100": "0"}):
                self.assertIsNone(quokka_mode(str(trusted)))
                model.generate(prompts, max_new_tokens=3)
            model.settings.model = "unrelated/model"
            model.generate(prompts, max_new_tokens=3)

    def test_fast_profile_defers_cache_cleanup_to_batch_stage_boundary(self):
        model = Model.__new__(Model)
        model.settings = cast(
            Settings, SimpleNamespace(batch_size=2, offload_outputs_to_cpu=True)
        )
        model.model = SimpleNamespace(config=SimpleNamespace())
        prompts = [Prompt(system="", user=str(i)) for i in range(5)]

        def generate(batch, **kwargs):
            values = torch.tensor([float(prompt.user) for prompt in batch]).unsqueeze(1)
            outputs = GenerateDecoderOnlyOutput(
                sequences=cast(
                    LongTensor, torch.ones((len(batch), 2), dtype=torch.long)
                ),
                logits=(cast(FloatTensor, values),),
                hidden_states=((cast(FloatTensor, values.unsqueeze(1)),),),
            )
            return None, outputs

        with (
            patch.object(model, "generate", side_effect=generate),
            patch("heretic.model.empty_cache") as clear_cache,
            patch.dict(os.environ, {"HERETIC_PROGRESS": "0"}),
        ):
            for operation, expected in (
                (model.get_logits_batched, torch.arange(5.0).unsqueeze(1)),
                (model.get_residuals_batched, torch.arange(5.0).reshape(5, 1, 1)),
                (model.get_residuals_mean, torch.tensor([[2.0]])),
            ):
                for fast, calls in ((False, 3), (True, 1)):
                    with self.subTest(operation=operation.__name__, fast=fast):
                        clear_cache.reset_mock()
                        with patch.object(model, "_fast_quokka", return_value=fast):
                            result = operation(prompts)
                        self.assertTrue(torch.equal(result, expected))
                        self.assertEqual(result.device.type, "cpu")
                        self.assertEqual(clear_cache.call_count, calls)

    def test_benchmark_long_cycles_prompts_and_preserves_short_report(self):
        self.path.write_text("previous short report")
        long_path = self.path.with_name("benchmark-long.json")
        measurement = {
            "status": "ok",
            "tokens_per_second": 40,
            "generated_ids": [[1, 2, 3]],
            "peak_memory": [],
            "kernel_calls": {"gdn": 3, "conv": 3},
        }
        with (
            patch("heretic.quokka_benchmark.REPORT_PATH", self.path),
            patch("heretic.quokka_benchmark.LONG_REPORT_PATH", long_path),
            patch("heretic.quokka_benchmark.torch.cuda.device_count", return_value=0),
            patch(
                "heretic.quokka_benchmark._measure_or_oom", return_value=measurement
            ) as measure,
            patch("heretic.quokka_benchmark.print"),
        ):
            report = run_benchmark(self.model, long=True)
        self.assertEqual(self.path.read_text(), "previous short report")
        self.assertEqual(json.loads(long_path.read_text())["decode_tokens"], 32)
        self.assertEqual(
            [row["batch_size"] for row in report["batches"]], [8, 16, 24, 32]
        )
        self.assertEqual(measure.call_count, 8)
        for index, batch_size in enumerate((8, 16, 24, 32)):
            original, fast = measure.call_args_list[index * 2 : index * 2 + 2]
            for call, mode in ((original, False), (fast, True)):
                model, prompts = call.args
                self.assertIs(model, self.model)
                self.assertEqual(
                    [prompt.user for prompt in prompts],
                    list(PROMPTS) * (batch_size // 8),
                )
                self.assertEqual(call.kwargs, {"fast": mode, "decode_tokens": 32})

    def test_benchmark_entry_point_loads_once_and_skips_study_and_prompts(self):
        from heretic import main

        settings = SimpleNamespace(
            model="test/local/model",
            collect_reproducibles=None,
            reproduce=None,
            evaluate_model=None,
            seed=4,
            print_debug_information=False,
        )
        with (
            patch.object(main, "Settings", return_value=settings),
            patch.object(
                main, "quokka_mode", side_effect=["benchmark", "benchmark-long"]
            ),
            patch.object(main, "require_v100") as guard,
            patch.object(main, "Model", return_value=self.model) as load,
            patch.object(main, "JournalFileBackend") as journal,
            patch.object(main, "load_prompts") as load_prompts,
            patch.object(main, "Evaluator") as evaluator,
            patch.object(main, "get_accelerator_info", return_value="V100"),
            patch.object(main, "print"),
            patch("heretic.quokka_benchmark.run_benchmark") as benchmark,
            patch("heretic.main.transformers.set_seed"),
            patch("heretic.main.transformers.logging.set_verbosity_error"),
            patch("heretic.main.torch.set_grad_enabled"),
            patch("heretic.main.os.makedirs") as mkdir,
            patch.object(sys, "argv", ["heretic", "--model", settings.model]),
        ):
            main.run()
            main.run()
        self.assertEqual(guard.call_count, 2)
        self.assertEqual(
            [call.args for call in load.call_args_list], [(settings,), (settings,)]
        )
        self.assertEqual(
            [call.args for call in benchmark.call_args_list],
            [(self.model,), (self.model,)],
        )
        self.assertEqual(
            [call.kwargs for call in benchmark.call_args_list],
            [{"long": False}, {"long": True}],
        )
        journal.assert_not_called()
        load_prompts.assert_not_called()
        evaluator.assert_not_called()
        mkdir.assert_not_called()


if __name__ == "__main__":
    unittest.main()
