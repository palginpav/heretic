# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Low-rank ARA objective and device-independent cache of base products."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import torch
from torch import Tensor
from torch.optim import LBFGS
from torch.utils.checkpoint import checkpoint

from heretic.modifiers.ara import Parameters, Settings, ara_loss
from heretic.utils import print

ModuleKey = tuple[int, str, int]
ModuleIO = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class _Products:
    row_norm_sq: Tensor
    row_norm: Tensor
    good: Tensor
    bad: Tensor

    @property
    def nbytes(self) -> int:
        return (
            self.row_norm_sq.nbytes
            + self.row_norm.nbytes
            + self.good.nbytes
            + self.bad.nbytes
        )

    def to(self, device: torch.device) -> "_Products":
        # A CPU transfer must complete before publishing the entry to other workers.
        non_blocking = device.type == "cuda"
        return _Products(
            self.row_norm_sq.detach().to(device, non_blocking=non_blocking),
            self.row_norm.detach().to(device, non_blocking=non_blocking),
            self.good.detach().to(device, non_blocking=non_blocking),
            self.bad.detach().to(device, non_blocking=non_blocking),
        )


class ProductCache:
    """Byte-bounded, thread-safe LRU of immutable CPU FP32 base products.

    Keys identify modules in the current base model. The caller must clear the
    cache when the base model or its captures change. Hit and miss counters are
    cumulative, including across clear() calls. A zero budget disables storage.
    """

    def __init__(self, max_bytes: int):
        if max_bytes < 0:
            raise ValueError("Cache size cannot be negative")
        self._max_bytes = max_bytes
        self._entries: OrderedDict[ModuleKey, _Products] = OrderedDict()
        self._lock = Lock()
        self._generation = 0
        self._hits = 0
        self._misses = 0
        self._bytes_used = 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes_used

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes_used = 0
            self._generation += 1

    def _get_or_create(
        self,
        key: ModuleKey,
        create: Callable[[], _Products],
        device: torch.device,
    ) -> _Products:
        with self._lock:
            generation = self._generation
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
            else:
                self._misses += 1

        if cached is not None:
            return cached.to(device)

        # Compute independently of the lock so other workers can make progress.
        products = create()
        if 0 < products.nbytes <= self._max_bytes:
            # Each worker stages its own completed CPU entry. Neither matrix
            # multiplication nor transfer should block the other cache users.
            cpu_products = products.to(torch.device("cpu"))
            with self._lock:
                # clear() invalidates even a cache miss whose computation is in flight.
                if generation == self._generation and key not in self._entries:
                    while self._bytes_used + products.nbytes > self._max_bytes:
                        _, evicted = self._entries.popitem(last=False)
                        self._bytes_used -= evicted.nbytes

                    self._entries[key] = cpu_products
                    self._bytes_used += products.nbytes

        return products


def _compute_products(
    weight: Tensor, good_input: Tensor, bad_input: Tensor
) -> _Products:
    with torch.no_grad():
        row_norm = torch.linalg.vector_norm(weight, dim=1, keepdim=True).squeeze(1)
        return _Products(
            row_norm.square(),
            row_norm,
            good_input @ weight.T,
            bad_input @ weight.T,
        )


def _exact_row_squares(weight: Tensor, a: Tensor, b: Tensor, rows: Tensor) -> Tensor:
    effective_rows = weight[rows] + b[rows] @ a
    return torch.linalg.vector_norm(effective_rows, dim=1).square()


def _row_scale(weight: Tensor, row_norm_sq: Tensor, a: Tensor, b: Tensor) -> Tensor:
    # ||W + BA||^2 = ||W||^2 + 2<W, BA> + ||BA||^2, row by row.
    # All differentiable intermediates have at most rank-sized inner dimensions.
    cross = 2 * ((weight @ a.T) * b).sum(dim=1)
    update_sq = ((b @ (a @ a.T)) * b).sum(dim=1)
    effective_sq = row_norm_sq + cross + update_sq

    # Cancellation can lose most of the significant digits in the expanded sum.
    # Recompute only suspect rows directly. Checkpoint each small chunk so even
    # exceptional backward passes do not retain a dense effective weight.
    reference_sq = row_norm_sq + cross.abs() + update_sq.abs()
    suspect = (row_norm_sq > 0) & (
        (effective_sq <= 1e-3 * reference_sq) | ~effective_sq.isfinite()
    )
    rows = suspect.nonzero().flatten()
    if rows.numel():
        exact = torch.cat(
            [
                checkpoint(
                    _exact_row_squares,
                    weight,
                    a,
                    b,
                    chunk,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                for chunk in rows.split(64)
            ]
        )
        effective_sq = effective_sq.index_copy(0, rows, exact)

    # A zero base row must stay zero. Avoid sqrt(0) gradients in this case.
    # A collapsed nonzero row has undefined normalization. The solver rejects
    # its nonfinite objective as it would any other nonfinite optimization state.
    effective_sq = torch.where(row_norm_sq == 0, 1.0, effective_sq)
    return row_norm_sq.sqrt() / effective_sq.sqrt()


def _objective(
    a: Tensor,
    b: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    good: ModuleIO,
    bad: ModuleIO,
    products: _Products,
    parameters: Parameters,
    *,
    dense_row_norms: bool = False,
) -> Tensor:
    good_input, good_output = good
    bad_input, bad_output = bad
    new_good = products.good + (good_input @ a.T) @ b.T
    new_bad = products.bad + (bad_input @ a.T) @ b.T

    if weight is not None:
        if dense_row_norms:
            # Use ARA's original normalization arithmetic while retaining the
            # cached base products and independent worker scheduling.
            scale = products.row_norm / torch.linalg.vector_norm(
                weight + (b @ a), dim=1
            )
        else:
            scale = _row_scale(weight, products.row_norm_sq, a, b)
        new_good = new_good * scale
        new_bad = new_bad * scale

    if bias is not None:
        new_good = new_good + bias
        new_bad = new_bad + bias

    return ara_loss(good_output, bad_output, new_good, new_bad, parameters)


def _on_device(tensor: Tensor, device: torch.device) -> Tensor:
    # Transfer in the source dtype, then cast on the worker device. In particular,
    # a cross-device half-precision weight needs no FP32 copy on its owner GPU.
    result = tensor.detach().to(device, non_blocking=device.type == "cuda").float()
    return result.clone() if result.is_inference() else result


def solve(
    *,
    key: ModuleKey,
    cache: ProductCache,
    weight: Tensor,
    bias: Tensor | None,
    good: ModuleIO,
    bad: ModuleIO,
    initial_a: Tensor,
    parameters: Parameters,
    settings: Settings,
    device: torch.device,
    dense_row_norms: bool = False,
) -> tuple[Tensor, Tensor, int]:
    """Optimize independent FP32 LoRA factors without modifying any input."""
    with torch.inference_mode(False), torch.enable_grad():
        good_fp32 = (_on_device(good[0], device), _on_device(good[1], device))
        bad_fp32 = (_on_device(bad[0], device), _on_device(bad[1], device))
        bias_fp32 = _on_device(bias, device) if bias is not None else None
        weight_fp32: Tensor | None = None

        def get_weight() -> Tensor:
            nonlocal weight_fp32
            if weight_fp32 is None:
                weight_fp32 = _on_device(weight, device)
            return weight_fp32

        products = cache._get_or_create(
            key,
            lambda: _compute_products(get_weight(), good_fp32[0], bad_fp32[0]),
            device,
        )
        normalization_weight = (
            get_weight() if settings.preserve_row_magnitudes else None
        )
        weight_fp32 = None

        a = _on_device(initial_a, device).clone().requires_grad_()
        b = torch.zeros(
            (weight.shape[0], a.shape[0]),
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        optimizer = LBFGS(
            [a, b],
            lr=settings.learning_rate,
            max_iter=settings.max_iter,
            history_size=settings.history_size,
            line_search_fn="strong_wolfe",
        )
        closure_count = 0

        def objective() -> Tensor:
            return _objective(
                a,
                b,
                normalization_weight,
                bias_fp32,
                good_fp32,
                bad_fp32,
                products,
                parameters,
                dense_row_norms=dense_row_norms,
            )

        def closure() -> Tensor:
            nonlocal closure_count
            closure_count += 1
            optimizer.zero_grad()
            loss = objective()
            loss.backward()
            assert a.grad is not None and b.grad is not None
            if not (
                loss.isfinite() & a.grad.isfinite().all() & b.grad.isfinite().all()
            ):
                raise FloatingPointError(
                    f"Nonfinite ARA objective or gradient for {key}"
                )
            return loss

        try:
            for step in range(settings.n_optimization_steps):
                loss = optimizer.step(closure)
                if settings.print_loss:
                    layer, component, index = key
                    print(
                        f"\\[{layer}/{component}/{index}] Step: {step + 1}, Loss: {loss.item():.6f}"
                    )

            # LBFGS.step() returns the starting loss, not the accepted final one.
            with torch.no_grad():
                if not (
                    a.isfinite().all() & b.isfinite().all() & objective().isfinite()
                ):
                    raise FloatingPointError(f"Nonfinite final ARA state for {key}")
        finally:
            optimizer.zero_grad(set_to_none=True)

        return a.detach(), b.detach(), closure_count
