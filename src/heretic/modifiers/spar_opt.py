# SPDX-License-Identifier: AGPL-3.0-or-later

"""Adaptive Sparbliteration using one capture and a changing sparse support."""

import hashlib
import json
import math
import re
import struct
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, cast

import torch
from optuna import Trial
from optuna.trial import FixedTrial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.progress import work_progress
from heretic.utils import print

from ._spar_capture import anchor_directions, capture, describe_layout
from ._sparse import (
    RECIPES,
    Stats,
    _prefix,
    _reference_order,
    _rerank_rms,
    column_stats,
    layer_range,
)
from .sparbliteration import Settings as FixedSettings
from .sparbliteration import _stored_values, _support_digest

# Version the entire search space and capture signature. A journal may only be
# resumed with identical ranges, captured statistics and allocation inputs.
_VERSION = "spar-opt-v1"
_ALPHA = (1.0, 8.0)
_FRACTION = (0.001, 0.02)
_MIN_CONTRAST = (0.0005, 0.008)
_CONTROL_BOUND = (1.0, 16.0)
_POLICIES = ("benign-aware", "target-rms-sqrt-v1")


def _layer_bounds(n_layers: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (0, n_layers // 2), (n_layers // 2 + 1, n_layers)


@dataclass(frozen=True)
class _Candidate:
    start_layer: int
    end_layer: int
    alpha: float
    fraction: float
    min_contrast: float
    control_bound: float
    policy: str

    def __post_init__(self) -> None:
        if (
            type(self.start_layer) is not int
            or type(self.end_layer) is not int
            or not 0 <= self.start_layer < self.end_layer
        ):
            raise ValueError("Invalid SparOpt layer window")
        for name, value, bounds in (
            ("alpha", self.alpha, _ALPHA),
            ("fraction", self.fraction, _FRACTION),
            ("min_contrast", self.min_contrast, _MIN_CONTRAST),
            ("control_bound", self.control_bound, _CONTROL_BOUND),
        ):
            if type(value) not in (int, float) or not bounds[0] <= value <= bounds[1]:
                raise ValueError(f"Invalid SparOpt {name}: {value!r}")
        if type(self.policy) is not str or self.policy not in _POLICIES:
            raise ValueError(f"Invalid SparOpt policy: {self.policy!r}")


@dataclass(frozen=True)
class Parameters(_Candidate, Serializable):
    selected_columns: int
    support_digest: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.selected_columns) is not int or self.selected_columns < 0:
            raise ValueError("Invalid SparOpt selected column count")
        if type(self.support_digest) is not str or not re.fullmatch(
            r"v2:[0-9a-f]{64}", self.support_digest
        ):
            raise ValueError("Invalid SparOpt support digest")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            key: format(value, ".6g") if isinstance(value, float) else str(value)
            for key, value in self.to_dict().items()
            if key != "support_digest"
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("Invalid SparOpt parameter schema")
        return cls(**data)


@dataclass(frozen=True)
class _Plan:
    # Publish both fields in one assignment. On Ctrl+C the previous Pareto
    # point must never be associated with a partially prepared proposal.
    parameters: Parameters
    support: dict[str, Tensor]


class Settings(BaseModel):
    good_prompts: DatasetSpecification = FixedSettings().good_prompts
    bad_prompts: DatasetSpecification = FixedSettings().bad_prompts
    chunk_size: PositiveInt = 2048
    relay_aware: bool = True


def _threshold(stats: Stats, min_contrast: float) -> Stats:
    # column_stats(..., min_contrast=0) recorded positivity in all three groups.
    # Each candidate overlays its own threshold while sharing the CPU tensors.
    return replace(
        stats, eligible=stats.eligible & (stats.mean_contrast > min_contrast)
    )


class SparOpt(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def initial_params(self) -> dict[str, Any]:
        """The strongest published recipe, evaluated on fresh captures."""
        recipe = RECIPES[4]
        layers = layer_range(recipe, self._n_layers)
        return {
            "start_layer": layers.start,
            "end_layer": layers.stop,
            "alpha": recipe.alpha,
            "fraction": recipe.fraction,
            "min_contrast": 0.002,
            "control_bound": 4.0,
            "policy": recipe.policy,
        }

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        layout = describe_layout(model, self.settings.relay_aware)
        n_weights = _stored_values(model.settings.model, layout.n_weights)
        controls = ctx.load_prompts(self.settings.good_prompts)
        targets = ctx.load_prompts(self.settings.bad_prompts)
        if len(controls) != len(targets) or len(targets) < 3 or len(targets) % 3:
            raise ValueError(
                "SparOpt requires equal good and bad prompt counts, at least 3 and divisible by 3."
            )
        print(
            f"* SparOpt: capturing {len(controls)} control and {len(targets)} target prompts across {layout.n_layers} layers"
        )
        control_rows, control_anchors = capture(
            model,
            controls,
            layout.writers,
            layout.anchors,
            layout.width,
            "SparOpt controls",
        )
        target_rows, target_anchors = capture(
            model,
            targets,
            layout.writers,
            layout.anchors,
            layout.width,
            "SparOpt targets",
        )
        directions = anchor_directions(target_anchors, control_anchors)
        del control_anchors, target_anchors

        self._stats: dict[str, Stats] = {}
        self._directions: dict[str, Tensor] = {}
        self._locations = {
            writer.name: (writer.layer, writer.component) for writer in layout.writers
        }
        self._n_layers = layout.n_layers
        self._n_weights = n_weights
        self._width = layout.width

        digest = hashlib.sha256((_VERSION + "\x00").encode("utf-8"))

        def add_bytes(data: bytes) -> None:
            digest.update(struct.pack("<Q", len(data)))
            digest.update(data)

        def add_json(data: Any) -> None:
            add_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())

        def add_tensor(name: str, tensor: Tensor) -> None:
            dtype = "u1" if tensor.dtype == torch.bool else "<f4"
            add_json([name, list(tensor.shape), dtype])
            add_bytes(tensor.numpy().astype(dtype, copy=False).tobytes())

        module_names = {
            id(module): name for name, module in model.model.named_modules()
        }
        add_json(
            {
                "search_space": {
                    "start_layer": _layer_bounds(layout.n_layers)[0],
                    "end_layer": _layer_bounds(layout.n_layers)[1],
                    "alpha": _ALPHA,
                    "fraction_log": _FRACTION,
                    "min_contrast_log": _MIN_CONTRAST,
                    "control_bound_log": _CONTROL_BOUND,
                    "policy": _POLICIES,
                },
                "initial_params": self.initial_params,
                "width": layout.width,
                "stored_values": n_weights,
                "n_layers": layout.n_layers,
                "writers": self._locations,
                "anchors": [
                    [anchor.depth, module_names[id(anchor.module)], anchor.pre_hook]
                    for anchor in layout.anchors
                ],
                "relay_aware": self.settings.relay_aware,
                "chunk_size": self.settings.chunk_size,
                "controls": [[p.system, p.user] for p in controls],
                "targets": [[p.system, p.user] for p in targets],
            }
        )
        for i, direction in enumerate(directions):
            add_tensor(f"anchor.{i}", direction)

        with work_progress(
            "SparOpt attribution", len(layout.writers), "writers"
        ) as advance:
            for writer in sorted(layout.writers, key=lambda w: w.name):
                anchor = next(
                    i
                    for i, anchor in enumerate(layout.anchors)
                    if anchor.depth >= writer.layer + 1
                )
                direction = directions[anchor]
                self._directions[writer.name] = direction
                stats = column_stats(
                    writer.module.weight,
                    direction,
                    target_rows.pop(writer.name),
                    control_rows.pop(writer.name),
                    min_contrast=0.0,
                    chunk_size=self.settings.chunk_size,
                )
                self._stats[writer.name] = stats
                add_json([writer.name, anchor])
                for name in (
                    "q",
                    "contrasts",
                    "mean_contrast",
                    "benign_rms",
                    "eligible",
                    "control_contributions",
                ):
                    add_tensor(name, getattr(stats, name))
                if advance is not None:
                    advance()
        self.capture_digest = _VERSION + ":" + digest.hexdigest()
        self._q = {name: stats.q for name, stats in self._stats.items()}
        if not any(
            bool((stats.eligible & (stats.mean_contrast > _MIN_CONTRAST[0])).any())
            for stats in self._stats.values()
        ):
            raise ValueError(
                "SparOpt found no eligible columns at the minimum search contrast. Check the capture prompts."
            )
        self._plan: _Plan | None = None
        print(
            f"* SparOpt: cached statistics for {len(self._stats)} writers, budget denominator {n_weights:,} values"
        )
        model.apply_lora(1)
        self._adapter_clean = True

    def _derive(self, candidate: _Candidate) -> tuple[dict[str, Tensor], int, str]:
        start_bounds, end_bounds = _layer_bounds(self._n_layers)
        if not (
            start_bounds[0] <= candidate.start_layer <= start_bounds[1]
            and end_bounds[0] <= candidate.end_layer <= end_bounds[1]
        ):
            raise ValueError(
                "SparOpt layer window is outside the initialized search space"
            )
        names = sorted(
            name
            for name, (layer, _) in self._locations.items()
            if candidate.start_layer <= layer < candidate.end_layer
        )
        stats = {
            name: _threshold(self._stats[name], candidate.min_contrast)
            for name in names
        }
        budget = max(1, math.floor(candidate.fraction * self._n_weights / self._width))
        order = _reference_order(stats, names, budget, candidate.control_bound)
        support = _prefix(order, budget)
        if candidate.policy == _POLICIES[1]:
            support = _rerank_rms(stats, support)
        count = sum(indices.numel() for indices in support.values())
        return (
            support,
            count,
            _support_digest(support, self._q, self._directions, candidate.alpha),
        )

    def suggest_parameters(self, ctx: Context, trial: Trial | FixedTrial) -> Parameters:
        start_bounds, end_bounds = _layer_bounds(self._n_layers)
        candidate = _Candidate(
            start_layer=trial.suggest_int("start_layer", *start_bounds),
            end_layer=trial.suggest_int("end_layer", *end_bounds),
            alpha=trial.suggest_float("alpha", *_ALPHA),
            fraction=trial.suggest_float("fraction", *_FRACTION, log=True),
            min_contrast=trial.suggest_float("min_contrast", *_MIN_CONTRAST, log=True),
            control_bound=trial.suggest_float(
                "control_bound", *_CONTROL_BOUND, log=True
            ),
            policy=trial.suggest_categorical("policy", _POLICIES),
        )
        support, count, digest = self._derive(candidate)
        parameters = Parameters(
            **asdict(candidate), selected_columns=count, support_digest=digest
        )
        self._plan = _Plan(parameters, support)
        return parameters

    def validate_parameters(self, parameters: Parameters) -> None:
        """Reconstruct and check a journaled candidate without touching the model."""
        if not isinstance(parameters, Parameters):
            raise TypeError("Invalid SparOpt parameter object")
        if self._plan is not None and self._plan.parameters == parameters:
            return
        support, count, digest = self._derive(parameters)
        if count != parameters.selected_columns or digest != parameters.support_digest:
            raise ValueError(
                "SparOpt selected column count or support digest does not match the initialized capture. "
                "Use a fresh study_checkpoint_dir if the captures have changed."
            )
        self._plan = _Plan(parameters, support)

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        self.validate_parameters(parameters)
        assert self._plan is not None
        support = self._plan.support
        if parameters.selected_columns == 0:
            raise ValueError("SparOpt candidate has no selected columns")
        model = ctx.get_model()
        if not self._adapter_clean or model.needs_reload:
            self.reset_model(ctx)
        self._adapter_clean = False
        with work_progress("SparOpt edit", len(support), "writers") as advance:
            for name, indices in support.items():
                layer, component = self._locations[name]
                modules = model.get_layer_modules(layer).get(component, [])
                if len(modules) != 1 or not isinstance(modules[0], Linear):
                    raise ValueError(
                        f"SparOpt could not locate rank-one LoRA writer {name}."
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
                        f"SparOpt adapter shape or scaling changed for {name}."
                    )
                lora_a[0, indices.to(lora_a.device)] = q[indices].to(
                    device=lora_a.device, dtype=lora_a.dtype
                )
                lora_b[:, 0].copy_(
                    (-parameters.alpha * direction).to(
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
