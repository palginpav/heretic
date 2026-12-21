# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import json
import math
import signal
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from typing import cast

import torch
from peft.tuners.lora.layer import Linear
from pydantic import Field, NonNegativeInt
from torch import Tensor
from torch.nn import Module

from heretic.config import DatasetSpecification, QuantizationMethod
from heretic.model import Model
from heretic.plugin import Context
from heretic.progress import work_progress
from heretic.utils import Prompt, print

from ._ara_solver import ProductCache, solve
from .ara import ARA, Parameters, Settings


class AcceleratedSettings(Settings):
    workers: NonNegativeInt = Field(
        default=0,
        description="Concurrent GPU workers (0 uses all GPUs eligible for the edit).",
    )
    cache_mib: NonNegativeInt = Field(
        default=4096,
        description="Maximum CPU cache size in MiB for base products (0 disables it).",
    )
    profile: bool = Field(
        default=True, description="Print per-edit timing, cache and worker statistics."
    )
    rebalance: bool = Field(
        default=True,
        description="Allow workers to process weights resident on other GPUs.",
    )
    dense_row_norms: bool = Field(
        default=False,
        description="Use original ARA dense row normalization with a larger GPU workspace.",
    )


class _CaptureContext(Context):
    """Record exact prompt content identity while ARA performs its normal capture."""

    def __init__(self, original: Context, model: Model) -> None:
        super().__init__(settings=model.settings, model=model)
        self.original = original
        self.digest = hashlib.sha256()

    def load_prompts(self, specification: DatasetSpecification) -> list[Prompt]:
        prompts = self.original.load_prompts(specification)
        for prompt in prompts:
            self.digest.update(
                json.dumps([prompt.system, prompt.user], ensure_ascii=True).encode()
            )
        # Distinguish the good and bad capture groups even when they are empty.
        self.digest.update(b"\n")
        return prompts


def _base_weight(module: Module) -> Tensor:
    base = getattr(module, "base_layer", module)
    weight = getattr(base, "weight", None)
    if (
        not isinstance(weight, Tensor)
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or weight.ndim != 2
        or weight.layout != torch.strided
        or weight.device.type not in ("cpu", "cuda")
        or weight.is_quantized
        or getattr(weight, "quant_state", None) is not None
        or type(weight).__module__.startswith("bitsandbytes")
        or type(base).__module__.startswith("bitsandbytes")
    ):
        raise ValueError(
            "Accelerated ARA requires resident, unquantized FP16/BF16/FP32 linear weights."
        )
    return weight


def _validate_model(model: Model) -> set[torch.device]:
    root = model.model
    if (
        model.settings.quantization != QuantizationMethod.NONE
        or getattr(root, "is_quantized", False)
        or getattr(root, "is_loaded_in_4bit", False)
        or getattr(root, "is_loaded_in_8bit", False)
        or getattr(getattr(root, "config", None), "quantization_config", None)
        is not None
    ):
        raise ValueError("Accelerated ARA requires quantization = 'none'.")
    devices = set()
    for layer_index in range(len(model.get_layers())):
        for modules in model.get_layer_modules(layer_index).values():
            for module in modules:
                device = _base_weight(module).device
                if device.type == "cuda":
                    devices.add(device)
    return devices


@dataclass(frozen=True)
class _Job:
    key: tuple[int, str, int]
    weight: Tensor
    bias: Tensor | None
    a: Tensor
    b: Tensor
    good: tuple[Tensor, Tensor]
    bad: tuple[Tensor, Tensor]
    initial_a: Tensor

    @property
    def devices(self) -> set[torch.device]:
        tensors = [self.weight, self.a, self.b, *self.good, *self.bad]
        if self.bias is not None:
            tensors.append(self.bias)
        return {tensor.device for tensor in tensors}


def _synchronize(devices: set[torch.device]) -> None:
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def _solve_job(
    job: _Job,
    device: torch.device,
    cache: ProductCache,
    parameters: Parameters,
    settings: AcceleratedSettings,
    stream: torch.cuda.Stream | None = None,
) -> int:
    # Separate compute stream per device. Peer copies can involve the source and
    # adapter devices' current streams, so both sides are synchronized before
    # returning. Each compute device receives at most one job at a time.
    if device.type == "cuda":
        assert stream is not None
        device_context = torch.cuda.device(device)
        stream_context = torch.cuda.stream(stream)
    else:
        device_context = nullcontext()
        stream_context = nullcontext()
    with device_context, stream_context:
        try:
            a, b, closures = solve(
                key=job.key,
                cache=cache,
                weight=job.weight.detach(),
                bias=job.bias.detach() if job.bias is not None else None,
                good=job.good,
                bad=job.bad,
                initial_a=job.initial_a,
                parameters=parameters,
                settings=settings,
                device=device,
                dense_row_norms=settings.dense_row_norms,
            )
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            with torch.no_grad():
                job.a.copy_(a)
                job.b.copy_(b)
            return closures
        finally:
            for touched in job.devices | {device}:
                if touched.type == "cuda":
                    torch.cuda.current_stream(touched).synchronize()


def _run_parallel(
    queues: dict[torch.device, deque[_Job]],
    workers: list[torch.device],
    *,
    rebalance: bool,
    run: Callable[[_Job, torch.device], int],
    completed: Callable[[torch.device, int], None],
) -> None:
    """Dynamically dispatch at most one job per worker, preferring local weights."""
    # Keep one dedicated thread per compute device, so CUDA thread-local state
    # and cuBLAS handles are reused for every job assigned to that device.
    executors = {
        device: ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"ara-{device.index}"
        )
        for device in workers
    }
    active: dict[Future[int], torch.device] = {}
    interrupted = False

    def defer_interrupt(_signum, _frame) -> None:
        nonlocal interrupted
        interrupted = True

    def check_interrupt() -> None:
        if interrupted:
            raise KeyboardInterrupt

    def submit(device: torch.device) -> None:
        check_interrupt()
        owner = device
        if not queues[owner] and rebalance:
            # Prefer the largest remaining backlog. Mapping insertion order
            # supplies a stable tie break without moving local work needlessly.
            owner = max(queues, key=lambda source: len(queues[source]))
        if queues[owner]:
            future = executors[device].submit(run, queues[owner].popleft(), device)
            active[future] = device
        check_interrupt()

    # SIGINT can otherwise arrive inside submit(), after queuing work but
    # before the caller receives its Future. A second SIGINT can also abort
    # Thread.join() while a solve is still writing its factors. Defer the
    # standard Ctrl+C handler until safe points and throughout worker cleanup.
    defer_sigint = (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGINT) == signal.default_int_handler
    )
    if defer_sigint:
        signal.signal(signal.SIGINT, defer_interrupt)
    try:
        try:
            for device in workers:
                submit(device)
            while active:
                # Bound cancellation latency while keeping the main thread
                # blocked on completions rather than spinning on them.
                done, _ = wait(active, timeout=0.25, return_when=FIRST_COMPLETED)
                check_interrupt()
                available = []
                # Propagate any failed job before dispatching more work.
                for future in done:
                    device = active.pop(future)
                    completed(device, future.result())
                    available.append(device)
                for device in available:
                    submit(device)
        finally:
            # Cancel queued work, then wait for the solves themselves. A
            # thread join alone is not proof of completion if interrupted.
            for future in active:
                future.cancel()
            for future in active:
                while not future.done():
                    try:
                        future.result()
                    except KeyboardInterrupt:
                        interrupted = True
                    except BaseException:
                        # The primary failure is already unwinding. Secondary
                        # worker failures must not bypass cleanup of other jobs.
                        if future.done():
                            break
            for executor in executors.values():
                while True:
                    try:
                        executor.shutdown(wait=True, cancel_futures=True)
                        break
                    except KeyboardInterrupt:
                        interrupted = True
    finally:
        if defer_sigint:
            signal.signal(signal.SIGINT, signal.default_int_handler)
    check_interrupt()


def _dispatch(
    queues: dict[torch.device, deque[_Job]],
    *,
    workers: int,
    rebalance: bool,
    run: Callable[[_Job, torch.device], int],
    completed: Callable[[torch.device, int], None],
) -> None:
    cpu = torch.device("cpu")
    cpu_jobs = queues.pop(cpu, deque())
    while cpu_jobs:
        completed(cpu, run(cpu_jobs.popleft(), cpu))

    devices = sorted(queues, key=lambda device: device.index or 0)
    if not devices:
        return
    cap = min(workers or len(devices), len(devices))
    if rebalance:
        # Prioritize the GPUs with the most local work when workers are capped.
        selected = sorted(devices, key=lambda device: -len(queues[device]))[:cap]
        _run_parallel(queues, selected, rebalance=True, run=run, completed=completed)
    else:
        # Every weight must be processed on its owner, even when workers < GPUs.
        # Activate groups of owners serially in that case.
        for start in range(0, len(devices), cap):
            _run_parallel(
                queues,
                devices[start : start + cap],
                rebalance=False,
                run=run,
                completed=completed,
            )


class FastARA(ARA):
    settings: AcceleratedSettings
    capture_prompt_digest: str

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA-fast)"

    @property
    def parameters_class(self) -> type[Parameters]:
        return Parameters

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        self._owner_devices = _validate_model(model)
        self._worker_streams: dict[torch.device, torch.cuda.Stream] = {}
        capture_ctx = _CaptureContext(ctx, model)
        super().init(capture_ctx)
        self.capture_prompt_digest = capture_ctx.digest.hexdigest()
        self._product_cache = ProductCache(self.settings.cache_mib * 1024**2)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        try:
            fast_path = model.reset_model()
        except BaseException:
            self._product_cache.clear()
            raise
        if not fast_path:
            self._product_cache.clear()
            self._owner_devices = _validate_model(model)
            self._worker_streams = {
                device: stream
                for device, stream in self._worker_streams.items()
                if device in self._owner_devices
            }
            model.apply_lora(self.settings.lora_rank)

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        self._modify(ctx, parameters, self.settings)

    def modify_budget(
        self, ctx: Context, parameters: Parameters, *, steps: int, max_iter: int
    ) -> None:
        if steps < 1 or max_iter < 1:
            raise ValueError("ARA optimization budgets must be positive.")
        budget_settings = self.settings.model_copy(
            update={"n_optimization_steps": steps, "max_iter": max_iter}
        )
        self._modify(ctx, parameters, budget_settings)

    def _make_jobs(
        self, ctx: Context, parameters: Parameters
    ) -> dict[torch.device, deque[_Job]]:
        model = ctx.get_model()
        generator = torch.Generator(device="cpu").manual_seed(
            cast(int, self.heretic_settings.seed)
        )
        queues: dict[torch.device, deque[_Job]] = defaultdict(deque)
        adapters: set[int] = set()
        # Generate A on CPU in exactly ARA's traversal order; scheduling and
        # cache hits cannot change which random values belong to each module.
        for layer_index in range(
            parameters.start_layer_index, parameters.end_layer_index
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, raw_module in enumerate(modules):
                    module = cast(Linear, raw_module)
                    weight = _base_weight(module)
                    a = cast(Tensor, module.lora_A["default"].weight)
                    b = cast(Tensor, module.lora_B["default"].weight)
                    if id(a) in adapters or id(b) in adapters:
                        raise ValueError(
                            "Accelerated ARA requires independent LoRA modules."
                        )
                    adapters.update((id(a), id(b)))
                    initial_a = torch.empty(a.shape, dtype=torch.float32, device="cpu")
                    torch.nn.init.kaiming_uniform_(
                        initial_a, a=math.sqrt(5), generator=generator
                    )
                    queues[weight.device].append(
                        _Job(
                            key=(layer_index, component, module_index),
                            weight=weight,
                            bias=cast(Tensor | None, module.base_layer.bias),
                            a=a,
                            b=b,
                            good=self.good_module_io[layer_index][component][
                                module_index
                            ],
                            bad=self.bad_module_io[layer_index][component][
                                module_index
                            ],
                            initial_a=initial_a,
                        )
                    )
        return queues

    def _modify(
        self, ctx: Context, parameters: Parameters, settings: AcceleratedSettings
    ) -> None:
        start = time.perf_counter()
        cache = self._product_cache
        initial_hits, initial_misses = cache.hits, cache.misses
        queues = self._make_jobs(ctx, parameters)
        if settings.rebalance and any(device.type == "cuda" for device in queues):
            # A selected layer interval may reside on only one GPU. GPUs that
            # own unselected layers can still help solve its modules.
            for device in sorted(
                self._owner_devices, key=lambda device: device.index or 0
            ):
                queues.setdefault(device, deque())
        source_devices = {
            device
            for queue in queues.values()
            for job in queue
            for device in job.devices
        } | set(queues)
        for device in queues:
            if device.type == "cuda" and device not in self._worker_streams:
                self._worker_streams[device] = torch.cuda.Stream(device=device)
        assignments: dict[torch.device, int] = defaultdict(int)
        closure_count = 0

        def run(job: _Job, device: torch.device) -> int:
            return _solve_job(
                job,
                device,
                cache,
                parameters,
                settings,
                self._worker_streams.get(device),
            )

        total = sum(len(queue) for queue in queues.values())
        _synchronize(source_devices)
        with work_progress(
            self.modifier_name,
            total,
            "modules",
            enabled=not settings.print_loss,
        ) as advance:

            def completed(device: torch.device, closures: int) -> None:
                nonlocal closure_count
                assignments[device] += 1
                closure_count += closures
                if advance is not None:
                    advance()

            try:
                try:
                    _dispatch(
                        queues,
                        workers=settings.workers,
                        rebalance=settings.rebalance,
                        run=run,
                        completed=completed,
                    )
                finally:
                    _synchronize(source_devices)
            except BaseException:
                # All workers are joined before clearing partial adapter edits.
                self.reset_model(ctx)
                _synchronize(source_devices)
                raise

        if settings.profile:
            cards = ", ".join(
                f"{device}={count}"
                for device, count in sorted(
                    assignments.items(), key=lambda item: str(item[0])
                )
            )
            print(
                f"* ARA profile: {time.perf_counter() - start:.2f} s, "
                f"cache hits={cache.hits - initial_hits}, "
                f"misses={cache.misses - initial_misses}, "
                f"used={cache.bytes_used / 1024**2:.1f} MiB, "
                f"closures={closure_count}, modules per device: {cards}"
            )


class TurboARA(FastARA):
    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA-turbo)"
