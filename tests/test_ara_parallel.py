# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
import signal
import threading
import time
import unittest
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from pydantic import ValidationError
from torch import Tensor, nn

from heretic.config import QuantizationMethod
from heretic.config import Settings as HereticSettings
from heretic.model import Model, ModuleIO
from heretic.modifier import Modifier
from heretic.modifiers.ara import Parameters, Settings
from heretic.modifiers.ara_accel import (
    AcceleratedSettings,
    FastARA,
    TurboARA,
    _dispatch,
    _Job,
    _solve_job,
)
from heretic.plugin import Context, load_plugin
from heretic.utils import Prompt


class _TinyModel:
    def __init__(self) -> None:
        self.settings = HereticSettings.model_construct(model="tiny-test", seed=17)
        self.model = SimpleNamespace(config=SimpleNamespace())
        self.capture_calls = 0
        self.apply_calls = 0
        self.reset_calls = 0
        self.reload = False
        self._create_layers()

    def _create_layers(self) -> None:
        self.layers: list[dict[str, list[nn.Module]]] = []
        generator = torch.Generator().manual_seed(7)
        for _ in range(2):
            layer = {"attn": [], "mlp": []}
            for modules in layer.values():
                linear = nn.Linear(5, 4, bias=True)
                with torch.no_grad():
                    linear.weight.copy_(torch.randn((4, 5), generator=generator))
                    linear.bias.copy_(torch.randn(4, generator=generator))
                modules.append(linear)
            self.layers.append(layer)

    def get_layers(self):
        return self.layers

    def get_layer_modules(self, index: int):
        return self.layers[index]

    @torch.no_grad()
    def get_module_io_batched(self, prompts: list[Prompt]) -> ModuleIO:
        self.capture_calls += 1
        generator = torch.Generator().manual_seed(23 + self.capture_calls)
        results = []
        for layer in self.layers:
            captured_layer = {}
            for component, modules in layer.items():
                captured_component = {}
                for index, module in enumerate(modules):
                    x = torch.randn((len(prompts), 5), generator=generator)
                    captured_component[index] = (x, module(x))
                captured_layer[component] = captured_component
            results.append(captured_layer)
        return results

    def apply_lora(self, rank: int) -> None:
        self.apply_calls += 1
        cfg = LoraConfig(r=rank, lora_alpha=rank, target_modules=["dummy"])
        for layer in self.layers:
            for modules in layer.values():
                for index, base in enumerate(modules):
                    modules[index] = Linear(
                        base, "default", cfg, r=rank, lora_alpha=rank
                    )
        self._zero()

    @torch.no_grad()
    def _zero(self) -> None:
        for layer in self.layers:
            for modules in layer.values():
                for wrapped in modules:
                    module = cast(Linear, wrapped)
                    cast(Tensor, module.lora_A["default"].weight).zero_()
                    cast(Tensor, module.lora_B["default"].weight).zero_()

    def reset_model(self) -> bool:
        self.reset_calls += 1
        if self.reload:
            self.reload = False
            self._create_layers()
            return False
        self._zero()
        return True

    def adapters(self) -> list[tuple[Tensor, Tensor]]:
        return [
            (
                cast(Tensor, cast(Linear, wrapped).lora_A["default"].weight)
                .detach()
                .clone(),
                cast(Tensor, cast(Linear, wrapped).lora_B["default"].weight)
                .detach()
                .clone(),
            )
            for layer in self.layers
            for modules in layer.values()
            for wrapped in modules
        ]

    def weights(self) -> list[Tensor]:
        return [
            cast(Tensor, cast(Linear, wrapped).base_layer.weight).detach().clone()
            for layer in self.layers
            for modules in layer.values()
            for wrapped in modules
        ]


class _TinyContext(Context):
    def __init__(self, model: _TinyModel, prefix: str = "tiny") -> None:
        super().__init__(settings=model.settings, model=cast(Model, model))
        self.prefix = prefix
        self.loads = 0

    def load_prompts(self, specification):
        self.loads += 1
        return [
            Prompt("system", f"{self.prefix}-{self.loads}-{index}")
            for index in range(4)
        ]


class ParallelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _TinyModel()
        self.ctx = _TinyContext(self.model)
        self.settings = AcceleratedSettings(
            lora_rank=2,
            max_iter=2,
            n_optimization_steps=1,
            history_size=2,
            profile=False,
            cache_mib=1,
        )
        self.parameters = Parameters(0, 2, 0.6, 0.9, 0.5, 2)
        self.modifier = FastARA(self.model.settings, self.settings)

    def _init(self) -> None:
        self.modifier.init(self.ctx)
        self.assertEqual(self.model.capture_calls, 2)
        self.assertEqual(self.model.apply_calls, 1)

    def _jobs(self) -> list[_Job]:
        return list(
            self.modifier._make_jobs(self.ctx, self.parameters)[torch.device("cpu")]
        )

    def _assert_same_adapters(self, expected: list[tuple[Tensor, Tensor]]) -> None:
        for actual, reference in zip(self.model.adapters(), expected):
            for got, want in zip(actual, reference):
                torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_plugin_contract_defaults_and_validation(self) -> None:
        for cls in (FastARA, TurboARA):
            cls.validate_contract()
            actual = load_plugin(
                f"heretic.modifiers.ara_accel.{cls.__name__}", Modifier
            )
            self.assertIs(actual, cls)
            self.assertIs(cls.get_settings_model(), AcceleratedSettings)
            self.assertIs(
                cls(self.model.settings, self.settings).parameters_class, Parameters
            )
        defaults = AcceleratedSettings()
        self.assertEqual(
            defaults.model_dump(
                exclude={
                    "workers",
                    "rebalance",
                    "cache_mib",
                    "profile",
                    "dense_row_norms",
                }
            ),
            Settings().model_dump(),
        )
        self.assertEqual(defaults.workers, 0)
        self.assertEqual(defaults.cache_mib, 4096)
        self.assertTrue(defaults.profile)
        self.assertTrue(defaults.rebalance)
        self.assertFalse(defaults.dense_row_norms)
        for name in ("workers", "cache_mib"):
            with self.assertRaises(ValidationError):
                AcceleratedSettings.model_validate({name: -1})

    def test_reject_quantization_before_capture(self) -> None:
        self.model.settings.quantization = QuantizationMethod.BNB_4BIT
        with self.assertRaisesRegex(ValueError, "quantization"):
            self.modifier.init(self.ctx)
        self.assertEqual(self.ctx.loads, 0)
        self.assertEqual(self.model.capture_calls, 0)
        self.model.settings.quantization = QuantizationMethod.NONE
        self.model.model.is_loaded_in_8bit = True
        with self.assertRaisesRegex(ValueError, "quantization"):
            self.modifier.init(self.ctx)
        self.model.model.is_loaded_in_8bit = False
        weight = cast(nn.Linear, self.model.layers[0]["attn"][0]).weight
        with patch.object(weight, "quant_state", object(), create=True):
            with self.assertRaisesRegex(ValueError, "unquantized"):
                self.modifier.init(self.ctx)
        self.assertEqual(self.model.capture_calls, 0)

    def test_seed_and_capture_digest(self) -> None:
        self._init()
        generator = torch.Generator().manual_seed(17)
        for job in self._jobs():
            expected = torch.empty(job.a.shape)
            torch.nn.init.kaiming_uniform_(
                expected, a=math.sqrt(5), generator=generator
            )
            torch.testing.assert_close(job.initial_a, expected, rtol=0, atol=0)
        first = self.modifier.capture_prompt_digest
        self.assertEqual(len(first), 64)
        second_model = _TinyModel()
        second = FastARA(second_model.settings, self.settings)
        second.init(_TinyContext(second_model))
        self.assertEqual(second.capture_prompt_digest, first)
        third_model = _TinyModel()
        third = FastARA(third_model.settings, self.settings)
        third.init(_TinyContext(third_model, prefix="changed"))
        self.assertNotEqual(third.capture_prompt_digest, first)

    def test_cpu_restore_cache_invalidation_and_budget(self) -> None:
        self._init()
        weights = self.model.weights()
        with torch.no_grad():
            self.modifier.modify_model(self.ctx, self.parameters)
        expected = self.model.adapters()
        self.assertTrue(all(b.abs().sum().item() > 0 for _, b in expected))
        self.assertEqual(self.modifier._product_cache.misses, 4)
        self.assertGreater(self.modifier._product_cache.bytes_used, 0)
        self.modifier.reset_model(self.ctx)
        self.assertTrue(
            all(
                a.count_nonzero().item() == b.count_nonzero().item() == 0
                for a, b in self.model.adapters()
            )
        )
        self.modifier.modify_model(self.ctx, self.parameters)
        self._assert_same_adapters(expected)
        self.assertEqual(self.modifier._product_cache.hits, 4)
        for actual, reference in zip(self.model.weights(), weights):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

        self.modifier.reset_model(self.ctx)
        self.model.reload = True
        self.modifier.reset_model(self.ctx)
        self.assertEqual(self.model.apply_calls, 2)
        self.assertEqual(self.modifier._product_cache.bytes_used, 0)
        self.modifier.modify_model(self.ctx, self.parameters)
        self._assert_same_adapters(expected)
        self.assertEqual(self.modifier._product_cache.misses, 8)

        budgets = []
        self.modifier.reset_model(self.ctx)
        with patch("heretic.modifiers.ara_accel.solve") as fake_solve:

            def solve_budget(**kwargs):
                settings = kwargs["settings"]
                budgets.append(
                    (
                        settings.n_optimization_steps,
                        settings.max_iter,
                        kwargs["dense_row_norms"],
                    )
                )
                return kwargs["initial_a"], torch.zeros(4, 2), 1

            fake_solve.side_effect = solve_budget
            self.settings.dense_row_norms = True
            self.modifier.modify_budget(self.ctx, self.parameters, steps=3, max_iter=4)
            self.modifier.reset_model(self.ctx)
            self.modifier.modify_model(self.ctx, self.parameters)
        self.assertEqual(budgets, [(3, 4, True)] * 4 + [(1, 2, True)] * 4)
        self.assertEqual(
            (self.settings.n_optimization_steps, self.settings.max_iter), (1, 2)
        )
        with self.assertRaises(ValueError):
            self.modifier.modify_budget(self.ctx, self.parameters, steps=0, max_iter=1)

    def test_cpu_failure_zeros_partial_adapters_and_stops(self) -> None:
        self._init()
        calls = []

        def fail(**kwargs):
            calls.append(kwargs["key"])
            if len(calls) == 2:
                raise FloatingPointError("failed")
            return kwargs["initial_a"], torch.ones(4, 2), 1

        with patch("heretic.modifiers.ara_accel.solve", side_effect=fail):
            with self.assertRaisesRegex(FloatingPointError, "failed"):
                self.modifier.modify_model(self.ctx, self.parameters)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.model.reset_calls, 1)
        self.assertTrue(
            all(
                a.count_nonzero().item() == b.count_nonzero().item() == 0
                for a, b in self.model.adapters()
            )
        )

    def test_simulated_gpu_scheduling_and_restoration(self) -> None:
        self._init()
        self.modifier.modify_model(self.ctx, self.parameters)
        expected = self.model.adapters()
        cards = [torch.device(f"cuda:{index}") for index in range(3)]
        for rebalance, cap in ((True, 0), (False, 1), (True, 1)):
            self.modifier.reset_model(self.ctx)
            jobs = self._jobs()
            # Simulate one owner with three jobs, a second owner with one, and
            # an idle model-owned GPU. Actual solves run only on CPU.
            assignments = {}
            owners = {
                job.key: cards[0] if index < 3 else cards[1]
                for index, job in enumerate(jobs)
            }
            queues = {
                card: deque(job for job in jobs if owners[job.key] == card)
                for card in cards
            }
            active = set()
            lock = threading.Lock()

            def run(job, device):
                with lock:
                    self.assertNotIn(device, active)
                    active.add(device)
                    if cap:
                        self.assertLessEqual(len(active), cap)
                    assignments[job.key] = device
                try:
                    return _solve_job(
                        job,
                        torch.device("cpu"),
                        self.modifier._product_cache,
                        self.parameters,
                        self.settings,
                    )
                finally:
                    with lock:
                        active.remove(device)

            completed = Counter()
            _dispatch(
                queues,
                workers=cap,
                rebalance=rebalance,
                run=run,
                completed=lambda device, _: completed.update([device]),
            )
            self.assertEqual(len(assignments), 4)
            self.assertEqual(sum(completed.values()), 4)
            self.assertFalse(active)
            if not rebalance:
                self.assertEqual(assignments, owners)
            elif cap == 0:
                self.assertIn(cards[2], assignments.values())
            self._assert_same_adapters(expected)

    def test_parallel_error_and_interrupt_join_running_worker(self) -> None:
        self._init()
        jobs = self._jobs()
        first, second = torch.device("cuda:0"), torch.device("cuda:1")

        queues = {first: deque(jobs[:2]), second: deque(jobs[2:])}
        both_started = threading.Barrier(2)
        other_done = threading.Event()
        assignments = []

        def fail(job, device):
            assignments.append(job.key)
            both_started.wait(timeout=5)
            if device == first:
                raise RuntimeError("failed worker")
            time.sleep(0.06)
            other_done.set()
            return 1

        with self.assertRaisesRegex(RuntimeError, "failed worker"):
            _dispatch(
                queues, workers=2, rebalance=True, run=fail, completed=lambda *_: None
            )
        self.assertTrue(other_done.is_set())
        self.assertEqual(len(assignments), 2)

        queues = {first: deque(jobs), second: deque()}
        started = threading.Event()
        done = threading.Event()
        assignments.clear()

        def run(job, device):
            assignments.append(job.key)
            started.set()
            time.sleep(0.06)
            done.set()
            return 1

        def interrupt(*args, **kwargs):
            self.assertTrue(started.wait(timeout=5))
            raise KeyboardInterrupt

        with patch("heretic.modifiers.ara_accel.wait", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                _dispatch(
                    queues,
                    workers=1,
                    rebalance=True,
                    run=run,
                    completed=lambda *_: None,
                )
        self.assertTrue(done.is_set())
        self.assertEqual(len(assignments), 1)

    def test_repeated_sigint_during_submission_and_cleanup_waits_for_worker(
        self,
    ) -> None:
        self._init()
        card = torch.device("cuda:0")
        queues = {card: deque(self._jobs())}
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        assignments = []
        original_submit = ThreadPoolExecutor.submit
        original_result = Future.result
        handler = signal.getsignal(signal.SIGINT)
        self.assertEqual(handler, signal.default_int_handler)

        def run(job, device):
            assignments.append(job.key)
            started.set()
            release.wait(timeout=5)
            finished.set()
            return 1

        def interrupt_submission(executor, *args, **kwargs):
            future = original_submit(executor, *args, **kwargs)
            self.assertTrue(started.wait(timeout=5))
            # The task is already running but the dispatcher has not received
            # its Future. Interrupt this exact submission window.
            signal.raise_signal(signal.SIGINT)
            return future

        def interrupt_cleanup(future, *args, **kwargs):
            self.assertFalse(finished.is_set())
            signal.raise_signal(signal.SIGINT)
            release.set()
            return original_result(future, *args, **kwargs)

        with (
            patch.object(ThreadPoolExecutor, "submit", interrupt_submission),
            patch.object(Future, "result", interrupt_cleanup),
            self.assertRaises(KeyboardInterrupt),
        ):
            _dispatch(
                queues, workers=1, rebalance=True, run=run, completed=lambda *_: None
            )
        self.assertTrue(finished.is_set())
        self.assertEqual(len(assignments), 1)
        self.assertEqual(signal.getsignal(signal.SIGINT), handler)

    def test_idle_model_owned_gpu_joins_single_owner_edit_and_reuses_stream(
        self,
    ) -> None:
        self._init()
        owner, idle = torch.device("cuda:0"), torch.device("cuda:1")
        self.modifier._owner_devices = {owner, idle}
        original_make_jobs = self.modifier._make_jobs
        assignments: set[torch.device] = set()
        seen_streams = {}

        def fake_jobs(ctx, parameters):
            return {owner: original_make_jobs(ctx, parameters)[torch.device("cpu")]}

        def run(job, device, cache, parameters, settings, stream):
            assignments.add(device)
            if device in seen_streams:
                self.assertIs(stream, seen_streams[device])
            else:
                seen_streams[device] = stream
            return _solve_job(job, torch.device("cpu"), cache, parameters, settings)

        with (
            patch.object(self.modifier, "_make_jobs", side_effect=fake_jobs),
            patch("heretic.modifiers.ara_accel._solve_job", side_effect=run),
            patch(
                "heretic.modifiers.ara_accel.torch.cuda.Stream",
                side_effect=lambda **_: object(),
            ) as create_stream,
            patch("heretic.modifiers.ara_accel._synchronize") as synchronize,
        ):
            self.modifier.modify_model(self.ctx, self.parameters)
            self.assertEqual(assignments, {owner, idle})
            reference = self.model.adapters()
            self.modifier.reset_model(self.ctx)
            self.modifier.modify_model(self.ctx, self.parameters)
            self._assert_same_adapters(reference)
            self.assertEqual(create_stream.call_count, 2)
            self.assertEqual(synchronize.call_count, 4)
            for call in synchronize.call_args_list:
                self.assertEqual(call.args[0], {owner, idle, torch.device("cpu")})


if __name__ == "__main__":
    unittest.main()
