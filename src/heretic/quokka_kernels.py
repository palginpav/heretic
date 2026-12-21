# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional single-token decode kernels for Quokka on Volta (SM 7.0)."""

import argparse
import ctypes
import hashlib
import os
import signal
import subprocess
import tempfile
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Any

import torch

_PROJECT = Path(__file__).resolve().parents[2]
_LIBRARY = _PROJECT / ".cache/quokka/decode.so"
_SOURCE = Path(__file__).with_name("quokka_sm70.cu")
_PATCH_LOCK = threading.RLock()


def _project_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(_PROJECT):
        raise ValueError(f"Quokka kernel path is outside project: {resolved}")
    return resolved


def build() -> None:
    """Build the optional shared library using the local Volta-capable CUDA toolkit."""
    source = _project_path(_SOURCE)
    destination = _project_path(_LIBRARY)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="heretic-build-") as temporary:
        deadline = datetime.now(timezone.utc) + timedelta(minutes=5)
        Path(temporary, "cleanup-at").write_text(deadline.isoformat() + "\n")
        print(
            f"Temporary build directory {temporary} expires at {deadline.isoformat()}",
            flush=True,
        )
        env = dict(os.environ, TMPDIR=temporary, TMP=temporary, TEMP=temporary)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".decode-", suffix=".so", delete=False
        ) as staged:
            staged_path = Path(staged.name)
        try:
            with subprocess.Popen(
                [
                    "/usr/bin/nvcc",
                    "-ccbin=/usr/bin/g++-14",
                    "--shared",
                    "--cudart",
                    "shared",
                    "-O3",
                    "-Xcompiler",
                    "-fPIC",
                    "-arch=sm_70",
                    str(source),
                    "-o",
                    str(staged_path),
                ],
                cwd=_PROJECT,
                env=env,
                start_new_session=True,
            ) as compiler:
                try:
                    status = compiler.wait(timeout=240)
                except BaseException:
                    # nvcc also starts a host compiler and linker. Stop the
                    # whole build before removing their working files.
                    with suppress(ProcessLookupError):
                        os.killpg(compiler.pid, signal.SIGKILL)
                    raise
                if status:
                    raise subprocess.CalledProcessError(status, compiler.args)
            os.replace(staged_path, destination)
        finally:
            staged_path.unlink(missing_ok=True)
    print(f"Built {destination}")


def _load_library() -> ctypes.CDLL:
    library = ctypes.CDLL(str(_project_path(_LIBRARY)))
    pointer = ctypes.c_void_p
    integer = ctypes.c_int
    library.quokka_gdn.argtypes = [pointer] * 8 + [integer, integer, pointer]
    library.quokka_gdn.restype = integer
    library.quokka_conv.argtypes = [pointer] * 4 + [integer, integer, pointer]
    library.quokka_conv.restype = integer
    return library


def _sm70_devices() -> set[torch.device]:
    if not torch.cuda.is_available():
        return set()
    return {
        torch.device("cuda", index)
        for index in range(torch.cuda.device_count())
        if torch.cuda.get_device_capability(index) == (7, 0)
    }


def _decode_backend(
    model: Any,
) -> tuple[str, set[torch.device], ctypes.CDLL | None]:
    """Resolve the optional backend without modifying any Transformers globals."""
    if os.environ.get("HERETIC_QUOKKA_FAST_DECODE") == "0":
        return "disabled", set(), None
    base_model = getattr(model, "get_base_model", None)
    if callable(base_model):
        model = base_model()
    if getattr(
        getattr(model, "config", None), "model_type", None
    ) != "quokka" or getattr(model, "training", True):
        return "ineligible-model", set(), None
    devices = _sm70_devices()
    if isinstance(model, torch.nn.Module):
        # A CPU model must not load a CUDA library merely because a GPU is
        # visible. Sharded models may have eligible weights on several devices.
        devices &= {parameter.device for parameter in model.parameters()}
    if not devices:
        return "no-sm70-model-device", set(), None
    return "volta", devices, _load_library()


def decode_profile(model: Any) -> dict[str, Any]:
    """Checkpoint identity for a loaded Heretic model's generation backend."""
    profile: dict[str, Any] = {
        "version": 1,
        "dtype": str(model.dtype),
        "fast_quokka": bool(model._fast_quokka()),
        "decode_disabled": os.environ.get("HERETIC_QUOKKA_FAST_DECODE") == "0",
        "backend": "standard",
    }
    if profile["fast_quokka"]:
        try:
            backend, devices, library = _decode_backend(model.model)
        except (OSError, ValueError, AttributeError):
            profile["backend"] = "library-unavailable"
        else:
            profile["backend"] = backend
            if library is not None:
                # Only the small active kernel binary is hashed. Failure to
                # identify a loaded binary must prevent unsafe checkpoint reuse.
                profile["library_sha256"] = hashlib.sha256(
                    _project_path(_LIBRARY).read_bytes()
                ).hexdigest()
                profile["devices"] = sorted(str(device) for device in devices)
    return profile


def _eligible_tensors(devices: set[torch.device], *tensors: torch.Tensor) -> bool:
    return (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.is_autocast_enabled()
        and isinstance(tensors[0], torch.Tensor)
        and tensors[0].device in devices
        and all(
            isinstance(tensor, torch.Tensor)
            and tensor.layout == torch.strided
            and not tensor.is_neg()
            and not tensor.is_conj()
            and tensor.device == tensors[0].device
            for tensor in tensors
        )
    )


def _launch(
    function, name: str, tensors: tuple[torch.Tensor, ...], batch: int, width: int
) -> None:
    device = tensors[0].device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        # The caller and allocator follow ordinary PyTorch current-stream semantics.
        status = function(
            *(tensor.data_ptr() for tensor in tensors), batch, width, stream.cuda_stream
        )
    if status:
        raise RuntimeError(f"Quokka {name} CUDA launch failed with error {status}")


def _wrap_gdn(
    original, library: ctypes.CDLL, devices: set[torch.device], counters: dict[str, int]
):
    owner_thread = threading.get_ident()

    @wraps(original)
    def recurrent(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs: Any,
    ):
        if (
            threading.get_ident() != owner_thread
            or initial_state is None
            or not use_qk_l2norm_in_kernel
            or kwargs.get("cu_seqlens") is not None
            or not _eligible_tensors(devices, query, key, value, g, beta, initial_state)
            or query.ndim != 4
            or query.shape[1] != 1
            or query.shape[-1] != 128
            or query.shape[0] == 0
            or query.shape[2] == 0
            or key.shape != query.shape
            or value.shape != query.shape
            or g.shape != query.shape[:-1]
            or beta.shape != g.shape
            or initial_state.shape != (query.shape[0], query.shape[2], 128, 128)
            or any(t.dtype != torch.float16 for t in (query, key, value, beta))
            or g.dtype != torch.float32
            or initial_state.dtype != torch.float32
        ):
            return original(
                query,
                key,
                value,
                g,
                beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )
        batch, _, heads, _ = query.shape
        inputs = tuple(
            t.contiguous() for t in (query, key, value, g, beta, initial_state)
        )
        out = torch.empty(query.shape, device=query.device, dtype=query.dtype)
        next_state = torch.empty(
            initial_state.shape, device=query.device, dtype=torch.float32
        )
        _launch(library.quokka_gdn, "GDN", (*inputs, out, next_state), batch, heads)
        counters["gdn"] += 1
        return out, next_state if output_final_state else None

    return recurrent


def _wrap_conv(
    original, library: ctypes.CDLL, devices: set[torch.device], counters: dict[str, int]
):
    owner_thread = threading.get_ident()

    @wraps(original)
    def conv(
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
    ):
        if (
            threading.get_ident() != owner_thread
            or bias is not None
            or activation != "silu"
            or not _eligible_tensors(devices, hidden_states, conv_state, weight)
            or hidden_states.ndim != 3
            or hidden_states.shape[-1] != 1
            or hidden_states.shape[0] == 0
            or hidden_states.shape[1] == 0
            or conv_state.shape != (*hidden_states.shape[:2], 4)
            or weight.shape != (hidden_states.shape[1], 4)
            or any(
                t.dtype != torch.float16 for t in (hidden_states, conv_state, weight)
            )
            or not conv_state.is_contiguous()
            or any(
                t.untyped_storage().data_ptr()
                == conv_state.untyped_storage().data_ptr()
                for t in (hidden_states, weight)
            )
        ):
            return original(hidden_states, conv_state, weight, bias, activation)
        batch, channels, _ = hidden_states.shape
        out = torch.empty(
            hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype
        )
        _launch(
            library.quokka_conv,
            "convolution",
            (hidden_states.contiguous(), conv_state, weight.contiguous(), out),
            batch,
            channels,
        )
        # The external CUDA write must invalidate any autograd version records,
        # just like the reference conv_state.copy_().
        torch.autograd.graph.increment_version(conv_state)
        counters["conv"] += 1
        return out

    return conv


@contextmanager
def fast_decode(model: Any) -> Iterator[dict[str, int]]:
    """Use optional Quokka decode kernels during this generation and count launches."""
    counters = {"gdn": 0, "conv": 0}
    try:
        _, devices, library = _decode_backend(model)
    except (OSError, ValueError, AttributeError) as error:
        warnings.warn(
            f"Quokka CUDA decode unavailable ({error}). Using standard decode. "
            "Build with python -m heretic.quokka_kernels --build.",
            RuntimeWarning,
            stacklevel=2,
        )
        yield counters
        return
    if library is None:
        yield counters
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    with _PATCH_LOCK:
        original_gdn = qwen.torch_recurrent_gated_delta_rule
        original_conv = qwen.causal_conv1d_update
        try:
            qwen.torch_recurrent_gated_delta_rule = _wrap_gdn(
                original_gdn, library, devices, counters
            )
            qwen.causal_conv1d_update = _wrap_conv(
                original_conv, library, devices, counters
            )
            yield counters
        finally:
            qwen.torch_recurrent_gated_delta_rule = original_gdn
            qwen.causal_conv1d_update = original_conv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", action="store_true", required=True, help="Build Volta decode kernels"
    )
    parser.parse_args()

    def cancel_build(signum: int, _frame: Any) -> None:
        # Unwind the subprocess and temporary file contexts on termination.
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, cancel_build)
    # Bound the entire CLI build, leaving time for cleanup before the deadline.
    signal.alarm(290)
    try:
        build()
    finally:
        signal.alarm(0)
