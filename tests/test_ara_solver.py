# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import patch

import torch
from torch import Tensor
from torch.optim import LBFGS

from heretic.modifiers._ara_solver import (
    ProductCache,
    _compute_products,
    _objective,
    _row_scale,
    solve,
)
from heretic.modifiers.ara import Parameters, Settings, ara_loss

DEVICE = torch.device("cpu")
KEY = (0, "projection", 0)
PARAMETERS = Parameters(0, 1, 0.6, 0.3, 0.4, 3)


def _dense_objective(
    weight: Tensor,
    a: Tensor,
    b: Tensor,
    good: tuple[Tensor, Tensor],
    bad: tuple[Tensor, Tensor],
    bias: Tensor | None,
    preserve: bool,
) -> Tensor:
    effective = weight + b @ a
    if preserve:
        effective = effective * (
            torch.linalg.vector_norm(weight, dim=1, keepdim=True)
            / torch.linalg.vector_norm(effective, dim=1, keepdim=True)
        )
    good_new = good[0] @ effective.T
    bad_new = bad[0] @ effective.T
    if bias is not None:
        good_new = good_new + bias
        bad_new = bad_new + bias
    return ara_loss(good[1], bad[1], good_new, bad_new, PARAMETERS)


class SolverTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.Generator().manual_seed(941)
        self.weight = torch.randn(11, 17, generator=rng) * 0.3
        self.a = torch.randn(3, 17, generator=rng) * 0.15
        self.b = torch.randn(11, 3, generator=rng) * 0.15
        self.bias = torch.randn(11, generator=rng) * 0.2
        self.good_input = torch.randn(8, 17, generator=rng)
        self.bad_input = torch.randn(7, 17, generator=rng)

    def _captures(
        self, weight: Tensor, bias: Tensor | None
    ) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
        good = self.good_input @ weight.T
        bad = self.bad_input @ weight.T
        if bias is not None:
            good = good + bias
            bad = bad + bias
        # Captured outputs in the model's original dtype may differ from the
        # FP32 base products, even for an unmodified weight.
        return (self.good_input, good.half()), (self.bad_input, bad.half())

    def test_objective_and_both_gradients_match_dense(self) -> None:
        for preserve in (False, True):
            for bias in (None, self.bias):
                with self.subTest(preserve=preserve, bias=bias is not None):
                    good, bad = self._captures(self.weight, bias)
                    good = (good[0], good[1].float())
                    bad = (bad[0], bad[1].float())
                    products = _compute_products(self.weight, good[0], bad[0])
                    a = self.a.clone().requires_grad_()
                    b = self.b.clone().requires_grad_()
                    reference = _dense_objective(
                        self.weight, a, b, good, bad, bias, preserve
                    )
                    expected = torch.autograd.grad(reference, (a, b))
                    actual = _objective(
                        a,
                        b,
                        self.weight if preserve else None,
                        bias,
                        good,
                        bad,
                        products,
                        PARAMETERS,
                    )
                    gradients = torch.autograd.grad(actual, (a, b))
                    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=1e-6)
                    for actual_grad, expected_grad in zip(gradients, expected):
                        torch.testing.assert_close(
                            actual_grad, expected_grad, rtol=2e-4, atol=2e-6
                        )

    def test_cancellation_recomputes_selected_rows_and_gradients(self) -> None:
        a = self.a.clone().requires_grad_()
        b = self.b.clone().requires_grad_()
        weight = self.weight.clone()
        # A near-cancelled row would lose the norm in the expanded FP32 sum.
        weight[1:4] = -(self.b @ self.a)[1:4] + 5e-4
        original_norm = torch.linalg.vector_norm(weight, dim=1)
        reference = original_norm / torch.linalg.vector_norm(weight + b @ a, dim=1)
        actual = _row_scale(weight, original_norm.square(), a, b)
        torch.testing.assert_close(actual, reference, rtol=1e-3, atol=1e-6)
        weights = torch.linspace(0.1, 0.2, weight.shape[0])
        expected = torch.autograd.grad((reference * weights).sum(), (a, b))
        gradients = torch.autograd.grad((actual * weights).sum(), (a, b))
        for value, target in zip(gradients, expected):
            torch.testing.assert_close(value, target, rtol=2e-3, atol=1e-5)

    def test_zero_base_row_stays_zero_with_finite_gradients(self) -> None:
        weight = self.weight.clone()
        weight[0].zero_()
        a = self.a.clone().requires_grad_()
        b = torch.zeros_like(self.b).requires_grad_()
        scale = _row_scale(
            weight, torch.linalg.vector_norm(weight, dim=1).square(), a, b
        )
        self.assertEqual(scale[0].item(), 0)
        self.assertTrue(torch.isfinite(scale).all())
        for grad in torch.autograd.grad(scale.sum(), (a, b)):
            self.assertTrue(torch.isfinite(grad).all())

    def _dense_solve(
        self,
        weight: Tensor,
        good: tuple[Tensor, Tensor],
        bad: tuple[Tensor, Tensor],
        bias: Tensor | None,
        settings: Settings,
    ) -> tuple[Tensor, Tensor]:
        a = self.a.clone().requires_grad_()
        b = torch.zeros_like(self.b).requires_grad_()
        optimizer = LBFGS(
            [a, b],
            lr=settings.learning_rate,
            history_size=settings.history_size,
            max_iter=settings.max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            loss = _dense_objective(
                weight, a, b, good, bad, bias, settings.preserve_row_magnitudes
            )
            loss.backward()
            return loss

        for _ in range(settings.n_optimization_steps):
            optimizer.step(closure)
        return a.detach(), b.detach()

    def test_small_solve_matches_dense_and_does_not_modify_inputs(self) -> None:
        for preserve in (False, True):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(preserve=preserve, dtype=dtype):
                    weight = self.weight.to(dtype).clone().requires_grad_()
                    good, bad = self._captures(weight.detach().float(), self.bias)
                    good = (good[0].to(dtype), good[1])
                    bad = (bad[0].to(dtype), bad[1])
                    initial_a = self.a.clone().requires_grad_()
                    inputs = (weight, self.bias, *good, *bad, initial_a)
                    snapshots = [item.detach().clone() for item in inputs]

                    settings = Settings(
                        preserve_row_magnitudes=preserve,
                        n_optimization_steps=2,
                        max_iter=5,
                        history_size=3,
                        learning_rate=0.7,
                    )
                    with torch.no_grad():
                        a, b, count = solve(
                            key=KEY,
                            cache=ProductCache(0),
                            weight=weight,
                            bias=self.bias,
                            good=good,
                            bad=bad,
                            initial_a=initial_a,
                            parameters=PARAMETERS,
                            settings=settings,
                            device=DEVICE,
                        )
                    self.assertGreaterEqual(count, settings.n_optimization_steps)
                    self.assertFalse(a.requires_grad or b.requires_grad)
                    self.assertEqual(a.dtype, torch.float32)
                    self.assertEqual(b.dtype, torch.float32)
                    self.assertEqual(a.device, DEVICE)
                    self.assertEqual(b.device, DEVICE)
                    self.assertIsNone(weight.grad)
                    self.assertIsNone(initial_a.grad)
                    for item, snapshot in zip(inputs, snapshots):
                        torch.testing.assert_close(item, snapshot, rtol=0, atol=0)

                    w = weight.detach().float()
                    good_fp32 = (good[0].float(), good[1].float())
                    bad_fp32 = (bad[0].float(), bad[1].float())
                    if dtype == torch.float32:
                        expected_a, expected_b = self._dense_solve(
                            w, good_fp32, bad_fp32, self.bias, settings
                        )
                        torch.testing.assert_close(a, expected_a, rtol=2e-3, atol=2e-4)
                        torch.testing.assert_close(b, expected_b, rtol=2e-3, atol=2e-4)
                    else:
                        # Reduced-precision input and captured output must be
                        # promoted before computing the base products or objective.
                        expected_a, expected_b, expected_count = solve(
                            key=KEY,
                            cache=ProductCache(0),
                            weight=w,
                            bias=self.bias,
                            good=good_fp32,
                            bad=bad_fp32,
                            initial_a=self.a,
                            parameters=PARAMETERS,
                            settings=settings,
                            device=DEVICE,
                        )
                        torch.testing.assert_close(a, expected_a, rtol=0, atol=0)
                        torch.testing.assert_close(b, expected_b, rtol=0, atol=0)
                        self.assertEqual(count, expected_count)

    def test_dense_row_norm_option_matches_original_full_lbfgs_trajectory(self) -> None:
        weight = self.weight.half().float()
        good, bad = self._captures(weight, self.bias)
        good = (good[0].half().float(), good[1].float())
        bad = (bad[0].half().float(), bad[1].float())
        settings = Settings()
        original_norm = torch.linalg.vector_norm(weight, dim=1, keepdim=True)
        good_product = good[0] @ weight.T
        bad_product = bad[0] @ weight.T

        a = self.a.clone().requires_grad_()
        b = torch.zeros_like(self.b).requires_grad_()
        optimizer = LBFGS(
            [a, b],
            lr=settings.learning_rate,
            history_size=settings.history_size,
            max_iter=settings.max_iter,
            line_search_fn="strong_wolfe",
        )
        closures = 0

        def closure() -> Tensor:
            nonlocal closures
            closures += 1
            optimizer.zero_grad()
            # Match ARA's original placement of the row scale and bias.
            new_good = good_product + (good[0] @ a.T) @ b.T
            new_bad = bad_product + (bad[0] @ a.T) @ b.T
            scale = original_norm.squeeze(1) / torch.linalg.vector_norm(
                weight + (b @ a), dim=1
            )
            new_good = new_good * scale + self.bias
            new_bad = new_bad * scale + self.bias
            loss = ara_loss(good[1], bad[1], new_good, new_bad, PARAMETERS)
            loss.backward()
            return loss

        for _ in range(settings.n_optimization_steps):
            optimizer.step(closure)

        cache = ProductCache(1 << 20)
        for _ in range(2):
            actual_a, actual_b, count = solve(
                key=KEY,
                cache=cache,
                weight=weight.half(),
                bias=self.bias,
                good=good,
                bad=bad,
                initial_a=self.a,
                parameters=PARAMETERS,
                settings=settings,
                device=DEVICE,
                dense_row_norms=True,
            )
            self.assertEqual(count, closures)
            torch.testing.assert_close(actual_a, a.detach(), rtol=0, atol=0)
            torch.testing.assert_close(actual_b, b.detach(), rtol=0, atol=0)
        self.assertEqual(cache.hits, 1)

    def test_nonfinite_input_fails_without_modifying_initial_factors(self) -> None:
        good, bad = self._captures(self.weight, self.bias)
        invalid = good[1].clone()
        invalid[0, 0] = float("nan")
        initial = self.a.clone()
        with self.assertRaises(FloatingPointError):
            solve(
                key=KEY,
                cache=ProductCache(0),
                weight=self.weight,
                bias=self.bias,
                good=(good[0], invalid),
                bad=bad,
                initial_a=initial,
                parameters=PARAMETERS,
                settings=Settings(n_optimization_steps=1, max_iter=1),
                device=DEVICE,
            )
        torch.testing.assert_close(initial, self.a, rtol=0, atol=0)

    def test_nonfinite_final_state_is_rejected(self) -> None:
        good, bad = self._captures(self.weight, self.bias)

        def corrupt_final(optimizer, closure):
            loss = closure()
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(float("nan"))
            return loss

        with patch.object(LBFGS, "step", corrupt_final):
            with self.assertRaisesRegex(
                FloatingPointError, "Nonfinite final ARA state"
            ):
                solve(
                    key=KEY,
                    cache=ProductCache(0),
                    weight=self.weight,
                    bias=self.bias,
                    good=good,
                    bad=bad,
                    initial_a=self.a,
                    parameters=PARAMETERS,
                    settings=Settings(n_optimization_steps=1, max_iter=1),
                    device=DEVICE,
                )

    def test_cache_hit_skips_base_products_and_clear_recomputes(self) -> None:
        good, bad = self._captures(self.weight, self.bias)
        cache = ProductCache(1 << 20)

        def run(weight: Tensor) -> tuple[Tensor, Tensor, int]:
            return solve(
                key=KEY,
                cache=cache,
                weight=weight,
                bias=self.bias,
                good=good,
                bad=bad,
                initial_a=self.a,
                parameters=PARAMETERS,
                settings=Settings(n_optimization_steps=1, max_iter=3),
                device=DEVICE,
            )

        with patch(
            "heretic.modifiers._ara_solver._compute_products", wraps=_compute_products
        ) as compute:
            first = run(self.weight)
            second = run(self.weight)
            self.assertEqual(compute.call_count, 1)
            self.assertEqual(cache.hits, 1)
            self.assertEqual(cache.misses, 1)
            self.assertGreater(cache.bytes_used, 0)
            for a, b in zip(first[:2], second[:2]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(first[2], second[2])

            cache.clear()
            self.assertEqual(cache.bytes_used, 0)
            changed = run(self.weight + 0.1)
            self.assertEqual(compute.call_count, 2)
            self.assertEqual(cache.misses, 2)
            self.assertFalse(torch.allclose(first[1], changed[1]))


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.weight = torch.ones(3, 4, requires_grad=True)
        self.good_input = torch.ones(5, 4)
        self.bad_input = torch.ones(6, 4)
        self.products = _compute_products(self.weight, self.good_input, self.bad_input)

    def test_lru_byte_budget_and_detached_cpu_entries(self) -> None:
        size = self.products.nbytes
        cache = ProductCache(2 * size)
        key_a = (0, "projection", 0)
        key_b = (0, "projection", 1)
        key_c = (0, "projection", 2)

        for key in (key_a, key_b, key_a, key_c, key_a):
            entry = cache._get_or_create(key, lambda: self.products, DEVICE)
            self.assertLessEqual(cache.bytes_used, 2 * size)
            for tensor in (entry.row_norm_sq, entry.row_norm, entry.good, entry.bad):
                self.assertEqual(tensor.device, DEVICE)
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertFalse(tensor.requires_grad)
        self.assertEqual(cache.bytes_used, 2 * size)
        self.assertEqual(cache.hits, 2)
        self.assertEqual(cache.misses, 3)
        cache._get_or_create(key_b, lambda: self.products, DEVICE)
        self.assertEqual(cache.misses, 4)

    def test_disabled_or_oversized_entries_are_not_retained(self) -> None:
        for budget in (0, self.products.nbytes - 1):
            cache = ProductCache(budget)
            for _ in range(2):
                cache._get_or_create(KEY, lambda: self.products, DEVICE)
            self.assertEqual(cache.hits, 0)
            self.assertEqual(cache.misses, 2)
            self.assertEqual(cache.bytes_used, 0)

    def test_concurrent_misses_do_not_double_count_storage(self) -> None:
        cache = ProductCache(self.products.nbytes)
        barrier = Barrier(2)

        def create():
            barrier.wait(timeout=5)
            return self.products

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(cache._get_or_create, KEY, create, DEVICE) for _ in range(2)
            ]
            for future in futures:
                future.result(timeout=5)
        self.assertEqual(cache.misses, 2)
        self.assertEqual(cache.bytes_used, self.products.nbytes)
        cache._get_or_create(KEY, lambda: self.products, DEVICE)
        self.assertEqual(cache.hits, 1)

    def test_clear_invalidates_in_flight_miss(self) -> None:
        cache = ProductCache(self.products.nbytes)
        started = Event()
        resume = Event()

        def create():
            started.set()
            if not resume.wait(5):
                raise TimeoutError("Cache test worker timed out")
            return self.products

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(cache._get_or_create, KEY, create, DEVICE)
            try:
                self.assertTrue(started.wait(5))
                cache.clear()
            finally:
                resume.set()
            future.result(timeout=5)
        self.assertEqual(cache.bytes_used, 0)
        cache._get_or_create(KEY, lambda: self.products, DEVICE)
        self.assertEqual(cache.misses, 2)
        self.assertEqual(cache.bytes_used, self.products.nbytes)


if __name__ == "__main__":
    unittest.main()
