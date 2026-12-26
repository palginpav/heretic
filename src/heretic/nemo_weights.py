"""Native NemoChonk writer matrices and standalone Safetensors export."""

import json
import re
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

from .progress import work_progress

_INDEX = "consolidated.safetensors.index.json"
_ASSETS = ("params.json", "tekken.json", "LICENSE.md", _INDEX)
_BLOCK = 32


def _checked_path(path: Path) -> Path:
    path = path.absolute()
    if ".." in path.parts or path.resolve() != path:
        raise ValueError(f"Unsafe path: {path}")
    return path


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def _layout(
    params: dict,
) -> tuple[list[dict[str, list[str]]], dict[str, tuple[int, int]]]:
    pattern = params["hybrid_layer_pattern"]
    if len(pattern) != params["n_layers"] or not re.fullmatch(
        r"(?:[M*][-E]?)+", pattern
    ):
        raise ValueError("Invalid hybrid layer pattern")
    quant = params["quantization"]
    if (quant["block_size_out"], quant["block_size_in"]) != (1, _BLOCK):
        raise ValueError("Expected 1x32 quantization blocks")

    blocks = []
    shapes = {}
    for match in re.finditer(r"([M*])([-E]?)", pattern):
        index = match.start()
        attention, ffn = match.groups()
        prefix = f"layers.{index}"
        writer = f"{prefix}.attention.wo.weight"
        if attention == "M":
            gdp = params["gdp"]
            width = gdp["n_v_heads"] * gdp["v_head_dim"]
        else:
            width = params["n_heads"] * params["head_dim"]
        shapes[writer] = (params["dim"], width)
        block = {"attn.o_proj": [writer]}
        if ffn == "-":
            dense = f"layers.{index + 1}.ffn.ffn.w2.weight"
            shapes[dense] = (params["dim"], params["hidden_dim"])
            block["mlp.down_proj"] = [dense]
        elif ffn == "E":
            shared = f"{prefix}.shared_experts.w2.weight"
            routed = f"{prefix}.routed_expert_up_proj.weight"
            shapes[shared] = (params["dim"], params["moe"]["expert_hidden_dim"])
            shapes[routed] = (params["dim"], params["moe"]["expert_latent_dim"])
            block["mlp.down_proj"] = [shared, routed]
        blocks.append(block)
    if any(
        rows <= 0 or width <= 0 or width % _BLOCK for rows, width in shapes.values()
    ):
        raise ValueError("Invalid writer dimensions")
    return blocks, shapes


def _scale_name(name: str) -> str:
    return name.removesuffix(".weight") + ".qscale_weight"


def _weight_name(scale: str) -> str:
    return scale.removesuffix(".qscale_weight") + ".weight"


def _qscale(weight: torch.Tensor) -> torch.Tensor:
    amax = weight.float().unflatten(1, (-1, _BLOCK)).abs().amax(dim=-1)
    return (amax / 448).clamp_min(2.0**-127).log2().ceil().exp2()


class NemoWeights:
    def __init__(self, folder: Path):
        self.folder = _checked_path(folder)
        for asset in _ASSETS:
            self._file(asset)
        params = json.loads(
            (self.folder / "params.json").read_bytes(), object_pairs_hook=_unique_keys
        )
        self.blocks, self._shapes = _layout(params)
        index = json.loads(
            (self.folder / _INDEX).read_bytes(), object_pairs_hook=_unique_keys
        )
        self._map = index["weight_map"]
        if not isinstance(self._map, dict) or not self._map:
            raise ValueError("Invalid native weight map")
        self._offsets: dict[str, int] = {}
        self._shards = sorted(set(self._map.values()))
        seen = set()
        total_size = 0
        for shard in self._shards:
            path = self._file(shard)
            if not shard.endswith(".safetensors"):
                raise ValueError(f"Invalid shard: {shard}")
            # safe_open validates all ranges, dtypes and byte counts without
            # materializing any tensors. Retain offsets only for editable keys.
            with (
                safe_open(path, framework="pt", device="cpu"),
                path.open("rb") as stream,
            ):
                size = int.from_bytes(stream.read(8), "little")
                header = json.loads(stream.read(size), object_pairs_hook=_unique_keys)
                total_size += path.stat().st_size - 8 - size
                header.pop("__metadata__", None)
                for name, info in header.items():
                    if name in seen or self._map.get(name) != shard:
                        raise ValueError(f"Shard/index mismatch: {name}")
                    seen.add(name)
                    if name in self._shapes or (
                        name.endswith(".qscale_weight")
                        and _weight_name(name) in self._shapes
                    ):
                        self._offsets[name] = 8 + size + info["data_offsets"][0]
                        self._validate_tensor(name, info)
        if seen != self._map.keys() or total_size != index["metadata"]["total_size"]:
            raise ValueError("Incomplete native index or incorrect total_size")
        if missing := self._shapes.keys() - seen:
            raise ValueError(f"Missing native writer: {min(missing)}")

    @property
    def shapes(self) -> dict[str, tuple[int, int]]:
        return self._shapes

    def _file(self, name: str) -> Path:
        if not isinstance(name, str) or Path(name).name != name or "\\" in name:
            raise ValueError(f"Unsafe native filename: {name}")
        path = _checked_path(self.folder / name)
        if not path.is_file():
            raise ValueError(f"Missing native file: {path}")
        return path

    def _validate_tensor(self, name: str, info: dict) -> None:
        if name in self._shapes:
            dtype, shape = "BF16", self._shapes[name]
        else:
            rows, width = self._shapes[_weight_name(name)]
            dtype, shape = "F32", (rows, width // _BLOCK)
        if info["dtype"] != dtype or tuple(info["shape"]) != shape:
            raise ValueError(
                f"Invalid dtype or shape for {name}, expected {dtype} {shape}"
            )

    def load(self, name: str) -> torch.Tensor:
        if name not in self._shapes:
            raise ValueError(f"Not an editable native writer: {name}")
        with safe_open(
            self._file(self._map[name]), framework="pt", device="cpu"
        ) as source:
            weight = source.get_tensor(name).to(torch.float16)
        if not torch.isfinite(weight).all():
            raise ValueError(f"Non-finite FP16 writer: {name}")
        return weight

    def export(self, destination: Path, edits: dict[str, torch.Tensor]) -> None:
        destination = _checked_path(destination)
        if destination.is_relative_to(self.folder):
            raise ValueError("Destination overlaps source model")
        if destination.exists() and (
            not destination.is_dir() or any(destination.iterdir())
        ):
            raise ValueError(f"Destination must be empty: {destination}")
        by_shard: dict[str, list[str]] = {}
        for name, value in edits.items():
            if (
                name not in self._shapes
                or not isinstance(value, torch.Tensor)
                or value.layout != torch.strided
                or tuple(value.shape) != self._shapes[name]
            ):
                raise ValueError(f"Invalid writer or shape: {name}")
            if (
                not value.is_floating_point()
                or not torch.isfinite(value.bfloat16().half()).all()
            ):
                raise ValueError(f"Invalid FP16 edit: {name}")
            by_shard.setdefault(self._map[name], []).append(name)
            scale = _scale_name(name)
            if scale in self._map:
                by_shard.setdefault(self._map[scale], []).append(scale)

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            staged = Path(temp) / "model"
            staged.mkdir()
            for name in _ASSETS:
                shutil.copyfile(self._file(name), staged / name)
            # Report progress within each ~20 GB shard, including on slow disks.
            chunk = 32 * 1024**2
            total = sum(
                (self._file(name).stat().st_size + chunk - 1) // chunk
                for name in self._shards
            )
            with work_progress("Native export", total, "×32 MiB") as advance:
                for name in self._shards:
                    target = staged / name
                    with self._file(name).open("rb") as src, target.open("xb") as out:
                        while block := src.read(chunk):
                            out.write(block)
                            if advance:
                                advance()
                    if name in by_shard:
                        self._rewrite(target, by_shard[name], edits)
            # POSIX rename also accepts an existing empty directory. A failed
            # copy cannot leave a partial model at the requested destination.
            staged.rename(destination)

    def _rewrite(
        self, path: Path, names: list[str], edits: dict[str, torch.Tensor]
    ) -> None:
        with path.open("r+b") as output:
            for name in sorted(names, key=self._offsets.__getitem__):
                scale = name.endswith(".qscale_weight")
                weight = _weight_name(name) if scale else name
                tensor = edits[weight].detach().to(device="cpu", dtype=torch.bfloat16)
                if scale:
                    tensor = _qscale(tensor)
                output.seek(self._offsets[name])
                output.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
