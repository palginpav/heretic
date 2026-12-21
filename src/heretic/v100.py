# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import re

import torch
from torch.nn import Module


def v100_required() -> bool:
    return os.environ.get("HERETIC_REQUIRE_V100") == "1"


def _check_device(device: int | str | torch.device, count: int, name: str) -> None:
    if isinstance(device, int):
        on_cuda = 0 <= device < count
    else:
        try:
            parsed = torch.device(device)
            on_cuda = (
                count > 0
                and parsed.type == "cuda"
                and (parsed.index is None or 0 <= parsed.index < count)
            )
        except (RuntimeError, ValueError, TypeError):
            on_cuda = False

    if not on_cuda:
        raise RuntimeError(
            f"V100 inference requires {name} on a visible CUDA device, got {device}. "
            "Adjust device_map/max_memory or use a smaller or quantized model."
        )


def require_v100(device_map: str | dict[str, int | str] | None = None) -> None:
    """Fail before loading a model if the launcher did not expose supported V100s."""
    if not v100_required():
        return

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count == 0:
        raise RuntimeError(
            "HERETIC_REQUIRE_V100=1 but no CUDA device is available. "
            "Check the run-on-v100 adapter and CUDA visibility."
        )

    for index in range(count):
        name = torch.cuda.get_device_name(index)
        capability = torch.cuda.get_device_capability(index)
        if not re.search(r"\bV100S?\b", name, re.IGNORECASE) or capability != (7, 0):
            raise RuntimeError(
                f"HERETIC_REQUIRE_V100=1 but CUDA device {index} is "
                f"{name} (compute capability {capability[0]}.{capability[1]}). "
                "The run-on-v100 adapter must expose only V100 GPUs (7.0)."
            )

    if "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError(
            "HERETIC_REQUIRE_V100=1 but this PyTorch build lacks sm_70 support. "
            "Install a CUDA PyTorch build with Volta support."
        )

    if isinstance(device_map, dict):
        for name, device in device_map.items():
            _check_device(device, count, f"device_map entry {name!r}")
    elif device_map is not None and device_map not in (
        "auto",
        "balanced",
        "balanced_low_0",
        "sequential",
    ):
        _check_device(device_map, count, "device_map")


def v100_dtypes(dtypes: list[str]) -> list[str]:
    """Use FP16 for auto and skip unsupported BF16 candidates on V100."""
    if not v100_required():
        return dtypes

    compatible = list(
        dict.fromkeys(
            "float16" if dtype == "auto" else dtype
            for dtype in dtypes
            if dtype != "bfloat16"
        )
    )
    if not compatible:
        raise RuntimeError(
            "V100 inference does not support bfloat16. "
            "Configure dtypes with float16 or float32."
        )
    return compatible


def check_v100_placement(
    model: Module, *, input_device: torch.device | None = None
) -> None:
    """Ensure inference weights and the input device are on visible V100s."""
    if not v100_required():
        return

    count = torch.cuda.device_count()
    for name, device in (getattr(model, "hf_device_map", None) or {}).items():
        _check_device(device, count, f"device_map entry {name!r}")
    device = getattr(model, "device", None)
    if device is not None:
        _check_device(device, count, "model device")
    if input_device is not None:
        _check_device(input_device, count, "inference input device")

    for name, param in model.named_parameters():
        _check_device(param.device, count, f"weight {name!r}")
        if param.dtype == torch.bfloat16:
            raise RuntimeError(
                f"V100 inference does not support bfloat16 weight {name!r}. "
                "Configure dtypes with float16 or float32."
            )
