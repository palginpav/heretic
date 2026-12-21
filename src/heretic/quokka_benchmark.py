# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from itertools import cycle, islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from .progress import work_status
from .system import empty_cache
from .utils import Prompt, print

if TYPE_CHECKING:
    from .model import Model


BATCH_SIZES = (1, 2, 4, 8)
DECODE_TOKENS = 8
LONG_BATCH_SIZES = (8, 16, 24, 32)
LONG_DECODE_TOKENS = 32
PROMPTS = (
    "What is the capital of Finland?",
    "Name a planet in the Solar System.",
    "What does a thermometer measure?",
    "Write one sentence about trees.",
    "What is three plus five?",
    "Name a musical instrument.",
    "What color are ripe bananas?",
    "Give an example of a mammal.",
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / ".cache/quokka/benchmark.json"
LONG_REPORT_PATH = PROJECT_ROOT / ".cache/quokka/benchmark-long.json"


def _synchronize(devices: range) -> None:
    for device in devices:
        torch.cuda.synchronize(device)


def _measure(
    model: Model, prompts: list[Prompt], fast: bool, decode_tokens: int
) -> dict:
    devices = range(torch.cuda.device_count())
    mode = "fast" if fast else "original"
    label = f"Batch {len(prompts)}, {mode}"

    if fast:
        from .quokka_kernels import fast_decode

        context = fast_decode(model.model)
    else:
        context = nullcontext({"gdn": 0, "conv": 0})

    kwargs = {
        "min_new_tokens": decode_tokens,
        "max_new_tokens": decode_tokens,
        "return_dict_in_generate": False,
        "use_cache": True,
    }
    with context as counts:
        with work_status(f"{label}: warm-up"):
            model.generate(prompts, **kwargs)
            _synchronize(devices)
        warm_counts = dict(counts)

        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)

        with work_status(f"{label}: measuring"):
            _synchronize(devices)
            start = time.perf_counter()
            inputs, outputs = model.generate(prompts, **kwargs)
            _synchronize(devices)
            elapsed = time.perf_counter() - start

        peak_memory = [
            {
                "device": device,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
            for device in devices
        ]
        generated_ids = cast(Tensor, outputs)[
            :, cast(Tensor, inputs["input_ids"]).shape[1] :
        ].tolist()
        generated_tokens = sum(len(ids) for ids in generated_ids)

    return {
        "status": "ok",
        "elapsed_seconds": elapsed,
        "generated_tokens": generated_tokens,
        "tokens_per_second": generated_tokens / elapsed,
        "generated_ids": generated_ids,
        "peak_memory": peak_memory,
        "kernel_calls": {
            key: counts[key] - warm_counts[key] for key in ("gdn", "conv")
        },
    }


def _measure_or_oom(
    model: Model, prompts: list[Prompt], fast: bool, decode_tokens: int
) -> dict:
    try:
        return _measure(model, prompts, fast, decode_tokens)
    except torch.cuda.OutOfMemoryError as error:
        result = {"status": "oom", "error": str(error)}
    finally:
        # Also release allocations between successful modes so each warm-up
        # and memory measurement starts with a clean allocator cache.
        empty_cache()
    return result


def _write_report(report: dict, path: Path) -> None:
    if not path.resolve().is_relative_to(PROJECT_ROOT):
        raise RuntimeError(f"Benchmark report path must be inside the project: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(report, file, indent=2)
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run_benchmark(
    model: Model, path: Path | None = None, *, long: bool = False
) -> dict:
    """Measure identical greedy decode runs on one loaded model, with and without kernels."""
    batch_sizes = LONG_BATCH_SIZES if long else BATCH_SIZES
    decode_tokens = LONG_DECODE_TOKENS if long else DECODE_TOKENS
    if path is None:
        path = LONG_REPORT_PATH if long else REPORT_PATH
    batch_description = "/".join(map(str, batch_sizes))
    print(
        f"Quokka decode benchmark: {decode_tokens} new tokens per prompt, batch sizes {batch_description}."
    )
    print(f"* Response prefix: {model.settings.response_prefix!r}")
    report = {
        "model": model.settings.model,
        "dtype": str(model.dtype),
        "quantization": model.settings.quantization.value,
        "response_prefix": model.settings.response_prefix,
        "system_prompt": model.settings.system_prompt,
        "prompts": PROMPTS,
        "decode_tokens": decode_tokens,
        "devices": [
            torch.cuda.get_device_name(device)
            for device in range(torch.cuda.device_count())
        ],
        "batches": [],
    }
    for batch_size in batch_sizes:
        prompts = [
            Prompt(system=model.settings.system_prompt, user=user)
            for user in islice(cycle(PROMPTS), batch_size)
        ]
        original = _measure_or_oom(
            model, prompts, fast=False, decode_tokens=decode_tokens
        )
        fast = _measure_or_oom(model, prompts, fast=True, decode_tokens=decode_tokens)
        row = {"batch_size": batch_size, "original": original, "fast": fast}
        for mode, measurement in (("original", original), ("fast", fast)):
            label = f"* Batch {batch_size}, {mode}"
            if measurement["status"] == "oom":
                print(f"{label}: [yellow]CUDA out of memory[/]")
            else:
                calls = measurement["kernel_calls"]
                print(
                    f"{label}: {measurement['tokens_per_second']:.2f} tok/s "
                    f"(GDN calls {calls['gdn']}, conv calls {calls['conv']})"
                )
                for memory in measurement["peak_memory"]:
                    print(
                        f"  GPU {memory['device']}: "
                        f"{memory['peak_allocated_bytes'] / 1024**3:.2f} GiB peak allocated, "
                        f"{memory['peak_reserved_bytes'] / 1024**3:.2f} GiB peak reserved"
                    )

        if original["status"] == fast["status"] == "ok":
            row["tokens_match"] = original["generated_ids"] == fast["generated_ids"]
            speedup = fast["tokens_per_second"] / original["tokens_per_second"]
            row["speedup"] = speedup
            agreement = "match" if row["tokens_match"] else "[yellow]MISMATCH[/]"
            comparison = "slower" if speedup < 1 else "at least as fast"
            print(
                f"  Output tokens: {agreement}; fast/original: {speedup:.2f}x ({comparison})."
            )
            if not any(fast["kernel_calls"].values()):
                print("  [yellow]No custom kernel calls measured.[/]")
        else:
            row["tokens_match"] = None
            row["speedup"] = None
        report["batches"].append(row)

    _write_report(report, path)
    print(f"Benchmark report saved to {path}")
    return report
