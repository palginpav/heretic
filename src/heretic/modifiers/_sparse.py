# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Sparse column attribution and six candidate supports from Sparbliteration.

Method and recipe definitions adapted from Microsoft Research's MIT-licensed
Sparbliterate (https://github.com/microsoft/Sparbliterate/tree/81dd96d0f040096d5ed1a9d7cf5324f8d8f127a3).
See docs/third-party/Sparbliterate-LICENSE.txt for the original license.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Recipe:
    id: str
    alpha: float
    window: tuple[float, float]
    fraction: float
    policy: str = "benign-aware"


RECIPES = (
    Recipe("target-benign_w0_f0.001_a1.5", 1.5, (0.25, 0.75), 0.001),
    Recipe("target-benign_w0_f0.001_a2.3", 2.3, (0.25, 0.75), 0.001),
    Recipe("target-benign_w1_f0.001_a1", 1.0, (1 / 3, 0.9), 0.001),
    Recipe("target-benign_w1_f0.01_a3.2", 3.2, (1 / 3, 0.9), 0.01),
    Recipe("target-benign_w1_f0.01_a4", 4.0, (1 / 3, 0.9), 0.01),
    Recipe("rms27_w0_f0.001_a2.7", 2.7, (0.25, 0.75), 0.001, "target-rms-sqrt-v1"),
)


@dataclass(frozen=True)
class Stats:
    """CPU attribution data for one writer; rows preserve capture order."""

    q: Tensor
    contrasts: Tensor
    mean_contrast: Tensor
    benign_rms: Tensor
    eligible: Tensor
    control_contributions: Tensor


def _positive_int(value: int) -> bool:
    return type(value) is int and value > 0


def layer_range(recipe: Recipe, n_layers: int) -> range:
    if not _positive_int(n_layers):
        raise ValueError("Decoder layer count must be a positive integer")
    lower, upper = recipe.window
    return range(math.floor(lower * n_layers), math.ceil(upper * n_layers))


def _finite(value: Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"Non-finite {name}")


@torch.no_grad()
def column_stats(
    weight: Tensor,
    direction: Tensor,
    targets: Tensor,
    controls: Tensor,
    *,
    min_contrast: float = 0.002,
    chunk_size: int = 2048,
) -> Stats:
    """Project a writer by input-column chunks and reduce CPU capture rows."""
    if weight.ndim != 2 or not weight.is_floating_point() or not weight.numel():
        raise ValueError("Writer weight must be a nonempty floating-point matrix")
    if not _positive_int(chunk_size):
        raise ValueError("Projection chunk size must be a positive integer")
    if not math.isfinite(min_contrast) or min_contrast < 0:
        raise ValueError("Minimum contrast must be finite and nonnegative")
    width, channels = weight.shape
    if direction.shape != (width,) or direction.is_complex():
        raise ValueError("Direction shape must match residual width")
    direction = direction.detach().to(device="cpu", dtype=torch.float32)
    _finite(direction, "direction")
    if not math.isclose(float(direction.norm()), 1.0, rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError("Direction must have unit norm")
    if (
        targets.ndim != 2
        or targets.shape != controls.shape
        or targets.shape[1] != channels
        or targets.shape[0] < 3
        or targets.shape[0] % 3
        or targets.is_complex()
        or controls.is_complex()
    ):
        raise ValueError(
            "Target and control captures must have equal [3*k, input_dim] shapes"
        )
    targets = targets.detach().to(device="cpu", dtype=torch.float32)
    controls = controls.detach().to(device="cpu", dtype=torch.float32)
    _finite(targets, "target captures")
    _finite(controls, "control captures")

    # Keep FP32 casts local to the writer device and bounded by chunk_size.
    # Transfer only the resulting one-dimensional projection back to CPU.
    q = torch.empty(channels, device=weight.device, dtype=torch.float32)
    r = direction.to(weight.device)
    with torch.autocast(device_type=weight.device.type, enabled=False):
        for start in range(0, channels, chunk_size):
            end = min(start + chunk_size, channels)
            q[start:end] = r @ weight[:, start:end].float()
    q = q.cpu()
    _finite(q, "directional projection")

    group_size = targets.shape[0] // 3
    target_means = targets.reshape(3, group_size, channels).mean(dim=1)
    control_means = controls.reshape(3, group_size, channels).mean(dim=1)
    contrasts = (target_means - control_means) * q
    mean_contrast = contrasts.mean(dim=0)
    # The published statistic retains individual rows from groups two and
    # three, and represents group one by its mean. The bound also uses only
    # those retained individual rows.
    contributions = (controls[group_size:] * q).contiguous()
    aggregate = control_means[0] * q
    benign_rms = (
        contributions.square().mean(dim=0) * (2 / 3) + aggregate.square() / 3
    ).sqrt()
    eligible = (contrasts > 0).all(dim=0) & (mean_contrast > min_contrast)
    _finite(contrasts, "group contrasts")
    _finite(mean_contrast, "mean contrast")
    _finite(contributions, "control contributions")
    _finite(benign_rms, "benign RMS")
    _finite(mean_contrast / (benign_rms + 1e-6), "benign-aware scores")
    return Stats(q, contrasts, mean_contrast, benign_rms, eligible, contributions)


def _validate_stats(
    stats: dict[str, Stats], layers: dict[str, int], n_layers: int
) -> None:
    if stats.keys() != layers.keys():
        raise ValueError(
            "Writer statistics and layer metadata must have identical keys"
        )
    control_count = None
    for name, value in stats.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Writer names must be nonempty strings")
        layer = layers[name]
        if type(layer) is not int or not 0 <= layer < n_layers:
            raise ValueError(f"Invalid decoder layer for {name}")
        channels = value.q.numel()
        if value.control_contributions.ndim != 2:
            raise ValueError(f"Invalid control contributions for {name}")
        rows = value.control_contributions.shape[0]
        if control_count is None:
            control_count = rows
        if (
            not channels
            or not rows
            or rows % 2
            or rows != control_count
            or value.eligible.shape != (channels,)
            or value.eligible.dtype != torch.bool
            or value.eligible.device.type != "cpu"
        ):
            raise ValueError(f"Invalid channel or control metadata for {name}")
        for tensor, shape in (
            (value.q, (channels,)),
            (value.contrasts, (3, channels)),
            (value.mean_contrast, (channels,)),
            (value.benign_rms, (channels,)),
            (value.control_contributions, (rows, channels)),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.float32
                or tensor.device.type != "cpu"
            ):
                raise ValueError(f"Invalid CPU FP32 statistics for {name}")
            _finite(tensor, f"statistics for {name}")
        if bool((value.benign_rms < 0).any()):
            raise ValueError(f"Negative benign RMS for {name}")


def _reference_order(
    stats: dict[str, Stats], names: list[str], budget: int, bound: float
) -> list[tuple[str, int]]:
    """Rank once globally and perform the sequential FP32 greedy scan."""
    if not names:
        return []
    columns = []
    writers = []
    scores = []
    for writer, name in enumerate(names):
        value = stats[name]
        indices = np.flatnonzero(value.eligible.numpy())
        score = (value.mean_contrast / (value.benign_rms + 1e-6)).numpy()[indices]
        if not np.isfinite(score).all():
            raise ValueError(f"Non-finite scores for {name}")
        columns.append(indices)
        writers.append(np.full(indices.size, writer, dtype=np.int64))
        scores.append(score)
    # Input arrays follow lexical writer order and increasing column index.
    # Stable descending sort therefore supplies both deterministic tie breaks.
    order = np.argsort(-np.concatenate(scores), kind="stable")
    ranked_columns = np.concatenate(columns)[order]
    ranked_writers = np.concatenate(writers)[order]
    rows = [stats[name].control_contributions.numpy() for name in names]
    cumulative = np.zeros(rows[0].shape[0], dtype=np.float32)
    accepted = []
    for start in range(0, order.size, 128):
        end = min(start + 128, order.size)
        block_columns = ranked_columns[start:end]
        block_writers = ranked_writers[start:end]
        block = np.empty((end - start, cumulative.size), dtype=np.float32)
        for writer in np.unique(block_writers):
            mask = block_writers == writer
            block[mask] = rows[writer][:, block_columns[mask]].T

        position = 0
        while position < len(block):
            proposed = cumulative + block[position]
            if not np.all(np.abs(proposed) <= bound):
                # With no accepted column, the cumulative sum is unchanged.
                # Skip the entire rejected prefix with one vectorized check.
                proposals = cumulative + block[position + 1 :]
                valid = np.flatnonzero(np.all(np.abs(proposals) <= bound, axis=1))
                if not valid.size:
                    break
                position += int(valid[0]) + 1
                proposed = proposals[valid[0]]
            cumulative = proposed
            accepted.append(
                (names[block_writers[position]], int(block_columns[position]))
            )
            if len(accepted) == budget:
                return accepted
            position += 1
    return accepted


def _prefix(order: list[tuple[str, int]], budget: int) -> dict[str, Tensor]:
    columns: dict[str, list[int]] = {}
    for name, index in order[:budget]:
        columns.setdefault(name, []).append(index)
    return {
        name: torch.tensor(sorted(indices), dtype=torch.long, device="cpu")
        for name, indices in columns.items()
    }


def _rerank_rms(
    stats: dict[str, Stats], reference: dict[str, Tensor]
) -> dict[str, Tensor]:
    support = {}
    for name, selected in reference.items():
        value = stats[name]
        indices = np.flatnonzero(value.eligible.numpy())
        rms = value.benign_rms.numpy()[indices].astype(np.float64)
        score = value.mean_contrast.numpy()[indices] / np.sqrt(rms + 1e-6)
        best = indices[np.argsort(-score, kind="stable")[: selected.numel()]]
        support[name] = torch.from_numpy(np.sort(best).astype(np.int64, copy=False))
    return support


@torch.no_grad()
def make_plans(
    stats: dict[str, Stats],
    layers: dict[str, int],
    n_layers: int,
    n_weights: int,
    width: int,
    *,
    bound: float = 4.0,
) -> dict[str, dict[str, Tensor]]:
    """Build all six supports, sharing rankings, budgets and selected columns."""
    if not all(_positive_int(value) for value in (n_layers, n_weights, width)):
        raise ValueError(
            "Layer count, weight count and residual width must be positive integers"
        )
    if not math.isfinite(bound) or bound < 0:
        raise ValueError("Control bound must be finite and nonnegative")
    _validate_stats(stats, layers, n_layers)
    budgets = {
        recipe.id: max(1, math.floor(recipe.fraction * n_weights / width))
        for recipe in RECIPES
    }
    orders = {}
    prefixes = {}
    plans = {}
    for recipe in RECIPES:
        window = recipe.window
        budget = budgets[recipe.id]
        if window not in orders:
            names = sorted(
                name
                for name, layer in layers.items()
                if layer in layer_range(recipe, n_layers)
            )
            largest = max(
                budgets[candidate.id]
                for candidate in RECIPES
                if candidate.window == window
            )
            orders[window] = _reference_order(stats, names, largest, bound)
        key = (window, budget)
        if key not in prefixes:
            prefixes[key] = _prefix(orders[window], budget)
        reference = prefixes[key]
        plans[recipe.id] = (
            _rerank_rms(stats, reference)
            if recipe.policy == "target-rms-sqrt-v1"
            else reference
        )
    return plans
