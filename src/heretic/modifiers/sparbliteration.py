# SPDX-License-Identifier: AGPL-3.0-or-later

"""Heretic modifier for the sparse column edit from Microsoft Research's
Sparbliteration (https://arxiv.org/abs/2612.10050).
"""

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.progress import work_progress
from heretic.utils import print

from ._spar_capture import anchor_directions, capture, describe_layout
from ._sparse import RECIPES, Recipe, Stats, column_stats, layer_range, make_plans


@dataclass(frozen=True)
class Parameters(Serializable):
    recipe_id: str
    selected_columns: int
    support_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            "recipe_id": self.recipe_id,
            "selected_columns": str(self.selected_columns),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return cls(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca", split="train[:96]", column="text"
        ),
        description="Control prompts used to estimate benign directional contributions.",
    )
    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors", split="train[:96]", column="text"
        ),
        description="Target prompts used to estimate contrastive directions.",
    )
    min_contrast: float = Field(default=0.002, ge=0, allow_inf_nan=False)
    control_bound: float = Field(default=4.0, ge=0, allow_inf_nan=False)
    chunk_size: PositiveInt = 2048
    relay_aware: bool = True


def _header_count(file: Path, expected_keys: set[str] | None = None) -> int:
    # Safetensors starts with an unsigned 64-bit little-endian header length,
    # followed by JSON metadata. Count shapes without opening any tensor data.
    with file.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 100_000_000:
            raise ValueError(f"Invalid safetensors header length in {file.name}")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    if expected_keys is not None and set(header) != expected_keys:
        raise ValueError(f"Safetensors index does not match header keys in {file.name}")
    total = 0
    for name, metadata in header.items():
        shape = metadata["shape"]
        if not isinstance(shape, list) or any(
            type(dim) is not int or dim < 0 for dim in shape
        ):
            raise ValueError(f"Invalid safetensors shape for {name} in {file.name}")
        total += math.prod(shape)
    return total


def _stored_values(model_path: str, loaded_values: int) -> int:
    """Use local safetensors header shapes to count stored values when available."""
    path = Path(model_path).resolve()
    index = path / "model.safetensors.index.json"
    single_file = path / "model.safetensors"
    if index.is_file():
        if index.resolve().parent != path:
            raise ValueError(
                "Sparbliteration requires a safetensors index within the checkpoint directory."
            )
        weight_map = json.loads(index.read_text())["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(
                "Sparbliteration requires a nonempty safetensors weight map."
            )
        files: dict[str, set[str]] = {}
        for name, filename in weight_map.items():
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or not filename.endswith(".safetensors")
                or (path / filename).resolve().parent != path
            ):
                raise ValueError(
                    "Sparbliteration found an invalid safetensors shard path in the index."
                )
            files.setdefault(filename, set()).add(name)
        return sum(
            _header_count(path / filename, names) for filename, names in files.items()
        )
    if single_file.is_file():
        if single_file.resolve().parent != path:
            raise ValueError(
                "Sparbliteration requires a safetensors file within the checkpoint directory."
            )
        return _header_count(single_file)
    return loaded_values


def _support_digest(
    support: dict[str, Tensor],
    q: dict[str, Tensor],
    directions: dict[str, Tensor],
    alpha: float,
) -> str:
    # Hash the CPU factors actually used to build the rank-one edit, including
    # the full input width for the implicit zeros. Use little-endian bytes and
    # length prefixes to make the encoding stable and unambiguous.
    digest = hashlib.sha256(b"sparbliteration-factors-v2\x00")
    for name in sorted(support):
        indices = support[name]
        digest.update(struct.pack("<Q", q[name].numel()))
        for field in (
            name.encode("utf-8"),
            indices.numpy().astype("<i8", copy=False).tobytes(),
            q[name][indices].numpy().astype("<f4", copy=False).tobytes(),
            (-alpha * directions[name]).numpy().astype("<f4", copy=False).tobytes(),
        ):
            digest.update(struct.pack("<Q", len(field)))
            digest.update(field)
    return "v2:" + digest.hexdigest()


def _active_plans(plans: dict[str, dict[str, Tensor]]) -> list[Recipe]:
    active: list[Recipe] = []
    for recipe in RECIPES:
        support = plans[recipe.id]
        if not any(indices.numel() for indices in support.values()):
            continue
        # All published strengths are distinct. If a future candidate shares
        # strength and exact selected columns, its edit is identical.
        duplicate = any(
            prior.alpha == recipe.alpha
            and plans[prior.id].keys() == support.keys()
            and all(
                torch.equal(plans[prior.id][name], indices)
                for name, indices in support.items()
            )
            for prior in active
        )
        if not duplicate:
            active.append(recipe)
    return active


class Sparbliteration(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def max_trials(self) -> int:
        return len(self._parameters)

    @property
    def fixed_schedule_parameters(self) -> list[dict[str, Any]]:
        return [parameters.to_dict() for parameters in self._parameters]

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        layout = describe_layout(model, self.settings.relay_aware)
        n_weights = _stored_values(model.settings.model, layout.n_weights)
        controls = ctx.load_prompts(self.settings.good_prompts)
        targets = ctx.load_prompts(self.settings.bad_prompts)
        if len(controls) != len(targets) or len(targets) < 3 or len(targets) % 3:
            raise ValueError(
                "Sparbliteration requires equal good and bad prompt counts, at least 3 and divisible by 3."
            )
        selected_layers = set().union(
            *(layer_range(recipe, layout.n_layers) for recipe in RECIPES)
        )
        writers = [
            writer for writer in layout.writers if writer.layer in selected_layers
        ]
        print(
            f"* Sparbliteration: capturing {len(controls)} control and {len(targets)} target prompts"
        )
        control_rows, control_anchors = capture(
            model,
            controls,
            writers,
            layout.anchors,
            layout.width,
            "Sparbliteration controls",
        )
        target_rows, target_anchors = capture(
            model,
            targets,
            writers,
            layout.anchors,
            layout.width,
            "Sparbliteration targets",
        )
        directions = anchor_directions(target_anchors, control_anchors)
        del control_anchors, target_anchors

        stats: dict[str, Stats] = {}
        writer_directions = {}
        with work_progress(
            "Sparbliteration attribution", len(writers), "writers"
        ) as advance:
            for writer in writers:
                anchor = next(
                    i
                    for i, anchor in enumerate(layout.anchors)
                    if anchor.depth >= writer.layer + 1
                )
                direction = directions[anchor]
                writer_directions[writer.name] = direction
                stats[writer.name] = column_stats(
                    writer.module.weight,
                    direction,
                    target_rows.pop(writer.name),
                    control_rows.pop(writer.name),
                    min_contrast=self.settings.min_contrast,
                    chunk_size=self.settings.chunk_size,
                )
                if advance is not None:
                    advance()

        with work_progress("Sparbliteration support selection", 1, "plans") as advance:
            plans = make_plans(
                stats,
                {writer.name: writer.layer for writer in writers},
                layout.n_layers,
                n_weights,
                layout.width,
                bound=self.settings.control_bound,
            )
            if advance is not None:
                advance()
        active = _active_plans(plans)
        if not active:
            raise ValueError(
                "Sparbliteration found no eligible columns. Check the capture prompts, min_contrast and control_bound. "
                "Use a fresh study_checkpoint_dir after changing captures or support settings."
            )

        # Keep only sparse supports, per-writer 1D q, shared residual directions,
        # and stable module coordinates. Do not retain references to old model
        # modules since exporting a merged model can require a clean reload.
        self._plans = {recipe.id: plans[recipe.id] for recipe in active}
        self._recipes = {recipe.id: recipe for recipe in active}
        active_names = set().union(
            *(support.keys() for support in self._plans.values())
        )
        self._q = {name: stats[name].q for name in active_names}
        del stats
        self._directions = {name: writer_directions[name] for name in active_names}
        self._locations = {
            writer.name: (writer.layer, writer.component)
            for writer in writers
            if writer.name in active_names
        }
        self._parameters = [
            Parameters(
                recipe.id,
                sum(indices.numel() for indices in self._plans[recipe.id].values()),
                _support_digest(
                    self._plans[recipe.id], self._q, self._directions, recipe.alpha
                ),
            )
            for recipe in active
        ]
        print(
            f"* Sparbliteration: {len(self._parameters)} distinct candidate edits, budget denominator {n_weights:,} values"
        )
        model.apply_lora(1)
        self._adapter_clean = True

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        slot = trial.user_attrs.get("fixed_schedule_index", trial.number)
        if type(slot) is not int or not 0 <= slot < self.max_trials:
            raise ValueError(
                "Sparbliteration fixed trial schedule is exhausted or invalid."
            )
        return self._parameters[slot]

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        expected = next(
            (p for p in self._parameters if p.recipe_id == parameters.recipe_id), None
        )
        if expected is None or expected != parameters:
            raise ValueError(
                "Sparbliteration recipe, selected column count or support digest does not match the initialized capture plans. "
                "Use a fresh study_checkpoint_dir if the captures have changed."
            )
        # Always clear prior adapters even if called directly or interrupted
        # before evaluation. Reset reattaches PEFT when a merged model was exported.
        model = ctx.get_model()
        if not self._adapter_clean or model.needs_reload:
            self.reset_model(ctx)
        self._adapter_clean = False
        recipe = self._recipes[parameters.recipe_id]
        support = self._plans[recipe.id]
        with work_progress("Sparbliteration edit", len(support), "writers") as advance:
            for name, indices in support.items():
                layer, component = self._locations[name]
                modules = model.get_layer_modules(layer)[component]
                if len(modules) != 1 or not isinstance(modules[0], Linear):
                    raise ValueError(
                        f"Sparbliteration could not locate rank-one LoRA writer {name}."
                    )
                module = modules[0]
                lora_a = cast(Tensor, module.lora_A["default"].weight)
                lora_b = cast(Tensor, module.lora_B["default"].weight)
                q = self._q[name]
                direction = self._directions[name]
                if (
                    lora_a.shape != (1, q.numel())
                    or lora_b.shape != (direction.numel(), 1)
                    or module.scaling["default"] != 1
                ):
                    raise ValueError(
                        f"Sparbliteration adapter shape or scaling changed for {name}."
                    )
                lora_a[0, indices.to(lora_a.device)] = q[indices].to(
                    device=lora_a.device, dtype=lora_a.dtype
                )
                lora_b[:, 0].copy_(
                    (-recipe.alpha * direction).to(
                        device=lora_b.device, dtype=lora_b.dtype
                    )
                )
                if advance is not None:
                    advance()

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        self._adapter_clean = False
        if not model.reset_model():
            model.apply_lora(1)
        self._adapter_clean = True
