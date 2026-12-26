# SPDX-License-Identifier: AGPL-3.0-or-later

"""One resident TP4 LLRunner process with a private stdin/stdout protocol."""

import fcntl
import hashlib
import json
import os
import select
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .nemo_cli import _identity
from .nemo_weights import NemoWeights
from .utils import Prompt, print

_ROOT = Path(__file__).resolve().parents[2]
_CACHE = _ROOT / ".cache/nemo"
_BINARY = _CACHE / "bin/onecat"
_LIBRARY = _CACHE / "lib"
_LOG = _CACHE / "engine.log"
_LOCK = Path.home() / "LLRunner/.data/1cat/v100.lock"
_TP = 4
_VOCAB = 262144


def _pack_path(folder: Path) -> Path:
    identity = json.dumps([str(folder), _identity(folder)], sort_keys=True).encode()
    return _CACHE / ("tp4-" + hashlib.sha256(identity).hexdigest()[:24])


def _check_pack(path: Path, folder: Path) -> None:
    meta = json.loads((path / "pack_meta.json").read_bytes())
    if (
        path.resolve() != path
        or meta["source_model"] != str(folder)
        or meta["model_arch"] != "Mistral5ForConditionalGeneration"
        or meta["tp_size"] != _TP
        or meta["expert_quant"] != "mxfp4"
        or not meta["lm_head_sharded"]
        or sum((path / f"rank{i}.1cw").stat().st_size for i in range(_TP))
        != meta["total_disk_bytes"]
    ):
        raise ValueError(f"Invalid NemoChonk TP4 cache: {path}")


def _pack(folder: Path, env: dict[str, str]) -> Path:
    path = _pack_path(folder)
    if not path.exists():
        print(
            f"Packing NemoChonk for 1CatRT TP4 (once per source, ~59 GiB). Log: {_LOG}"
        )
        with tempfile.TemporaryDirectory(dir=_CACHE) as stage, _LOG.open("ab") as log:
            out = Path(stage) / "model"
            subprocess.run(
                [
                    _BINARY,
                    "pack",
                    "--model",
                    folder,
                    "--out",
                    out,
                    "--tp",
                    "4",
                    "--qpn2",
                ],
                cwd=stage,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
            _check_pack(out, folder)
            if _pack_path(folder) != path:
                raise RuntimeError("NemoChonk source changed while packing.")
            out.rename(path)
    _check_pack(path, folder)
    return path


def _results(directory: Path, widths: dict[str, int]) -> dict[str, torch.Tensor]:
    """Reassemble the last token in TP column order. Reject partial data."""
    pieces: dict[str, list[np.ndarray]] = {name: [] for name in widths}
    for rank in range(_TP):
        path = directory / f"result-{rank}.bin"
        with path.open("rb") as file:
            header = json.loads(file.readline(16384))
            if len(header) != len(widths) or dict(header) != widths:
                raise ValueError(f"Invalid 1CatRT result layout for rank {rank}")
            data = np.fromfile(file, dtype="<f2")
            if data.size != sum(widths.values()) or not np.isfinite(data).all():
                raise ValueError(f"Invalid 1CatRT result payload for rank {rank}")
            start = 0
            for name, size in header:
                pieces[name].append(data[start : start + size])
                start += size
        path.unlink()
    return {
        name: torch.from_numpy(np.concatenate(parts)) for name, parts in pieces.items()
    }


class NemoRuntime:
    """One host client, one engine, no network listener or shared KV state."""

    def __init__(self, folder: Path):
        if not _BINARY.is_file() or not (_LIBRARY / "lib1cat_sm70.so").is_file():
            raise RuntimeError(
                "Build the 1CatRT bridge first with ./tools/nemo/build.sh"
            )
        if (
            _CACHE.resolve() != _CACHE
            or _BINARY.resolve() != _BINARY
            or _LIBRARY.resolve() != _LIBRARY
        ):
            raise ValueError("The 1CatRT cache must live inside this checkout.")
        self.weights = NemoWeights(folder)
        self.widths = {
            name: shape[1] // _TP for name, shape in self.weights.shapes.items()
        }
        if len(self.widths) != 100 or len(self.weights.blocks) != 40:
            raise ValueError("Expected 40 NemoChonk blocks with 100 projections.")
        self.active: set[str] = set()
        self.pending: dict[str, torch.Tensor] | None = None
        self.last_generated_tokens = 0
        self.process: subprocess.Popen[bytes] | None = None
        self.buffer = bytearray()
        self.lock = _LOCK.open("rb")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock.close()
            raise RuntimeError("LLRunner is using the V100 stand.") from exc
        try:
            self.scratch = tempfile.TemporaryDirectory(prefix="ipc-", dir=_CACHE)
            self.directory = Path(self.scratch.name)
            env = dict(
                os.environ,
                LD_LIBRARY_PATH=os.pathsep.join(
                    filter(None, [str(_LIBRARY), os.getenv("LD_LIBRARY_PATH")])
                ),
                ONECAT_SM70_LIB_DIR=str(_LIBRARY),
                RUST_LOG="warn",
            )
            pack = _pack(folder, env)
            print(f"Loading NemoChonk on 1CatRT TP4 (4 V100s). Log: {_LOG}")
            with _LOG.open("ab") as log:
                self.process = subprocess.Popen(
                    [
                        _BINARY,
                        "serve",
                        "--model",
                        pack,
                        "--served-name",
                        "NemoChonk",
                        "--tp",
                        "4",
                        "--max-context",
                        "4096",
                        "--max-concurrency",
                        "1",
                        "--prefill-chunk",
                        "2048",
                        "--gpu-memory-util",
                        "0.80",
                        "--mtp-steps",
                        "0",
                        "--kv-codec",
                        "fp16",
                        "--hicache-gb",
                        "0",
                        "--cache-dir",
                        _CACHE / "packs",
                    ],
                    env=dict(env, HERETIC_NEMO_PIPE="1"),
                    cwd=self.directory,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    pass_fds=(self.lock.fileno(),),
                )
            if self._read(900) != {"ready": 1, "prefill": 2048, "context": 4096}:
                raise RuntimeError(f"Unexpected 1CatRT handshake, see {_LOG}")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout: float) -> dict[str, Any]:
        assert self.process is not None and self.process.stdout is not None
        fd = self.process.stdout.fileno()
        deadline = time.monotonic() + timeout
        while True:
            while b"\n" in self.buffer:
                line, _, self.buffer = self.buffer.partition(b"\n")
                if line.startswith(b"HERETIC "):
                    return json.loads(line[8:])
                with _LOG.open("ab") as log:
                    log.write(line + b"\n")
            if not select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError(f"1CatRT timed out, see {_LOG}")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError(f"1CatRT terminated, see {_LOG}")
            self.buffer.extend(chunk)

    def replace(self, edits: dict[str, torch.Tensor]) -> None:
        # Keep only the most recent complete snapshot until the next prefill.
        for name, weight in edits.items():
            if (
                weight.device.type != "cpu"
                or weight.dtype != torch.float16
                or tuple(weight.shape) != self.weights.shapes.get(name)
            ):
                raise ValueError(f"Invalid 1CatRT edit: {name}")
        self.pending = dict(edits)

    def _stage(self) -> list[str]:
        if self.pending is None:
            return []
        names = sorted(self.active | self.pending.keys())
        if names:
            with ExitStack() as stack:
                files = [
                    stack.enter_context((self.directory / f"edit-{i}.bin").open("wb"))
                    for i in range(_TP)
                ]
                for name in names:
                    # Restore projections from the base if absent in this candidate.
                    weight = self.pending.get(name)
                    if weight is None:
                        weight = self.weights.load(name)
                    for file, part in zip(files, weight.chunk(_TP, dim=1), strict=True):
                        part.contiguous().numpy().tofile(file)
        return names

    def request(
        self, prompt: Prompt, prefix: str, mode: str, max_tokens: int = 1
    ) -> tuple[str, torch.Tensor | None, dict[str, torch.Tensor]]:
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("The 1CatRT engine is closed.")
        try:
            changes = self._stage()
            payload = {
                "mode": mode,
                "system": prompt.system,
                "user": prompt.user,
                "prefix": prefix,
                "changes": changes,
                "max_tokens": max_tokens,
            }
            self.process.stdin.write(json.dumps(payload).encode() + b"\n")
            self.process.stdin.flush()
            reply = self._read(600)
            if changes:
                for i in range(_TP):
                    (self.directory / f"edit-{i}.bin").unlink()
            if self.pending is not None:
                self.active = set(self.pending)
                self.pending = None
            self.last_generated_tokens = reply["tokens"]
            capture = {}
            logits = None
            if mode == "capture":
                capture = _results(self.directory, self.widths)
            elif mode == "logits":
                logits = _results(self.directory, {"logits": _VOCAB // _TP})[
                    "logits"
                ].float()
                if logits[reply["first"]] != logits.max():
                    raise RuntimeError("1CatRT greedy token and logits disagree.")
            return reply["text"], logits, capture
        except BaseException:
            # One rank might already have accepted the changes. Never reuse it.
            self.close()
            raise

    def close(self) -> None:
        proc, self.process = self.process, None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
        if hasattr(self, "scratch"):
            self.scratch.cleanup()
        self.lock.close()
        self.pending = None
