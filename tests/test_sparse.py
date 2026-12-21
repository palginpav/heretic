# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from dataclasses import replace

import torch

from heretic.modifiers._sparse import RECIPES, column_stats, layer_range, make_plans


class SparseAttributionTests(unittest.TestCase):
    def test_group_contrast_and_retained_rms(self):
        # q includes a negative component, and the final two columns fail the
        # contrast thresholds despite positive mean contrast in one of them.
        weight = torch.tensor([[2.0, -3.0, 1.0, 1.0, 0.0], [1.0, 2.0, 4.0, 8.0, 0.0]])
        direction = torch.tensor([1.0, 0.0])
        controls = torch.tensor(
            [
                [3.0, 2.0, 0.0, 0.0, 0.0],
                [-1.0, -2.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [3.0, 2.0, 0.0, 0.0, 0.0],
                [-4.0, -1.0, 0.0, 0.0, 0.0],
                [2.0, 3.0, 0.0, 0.0, 0.0],
            ]
        )
        differences = torch.tensor(
            [
                [1.0, -1.0, 0.002, 2.0, 1.0],
                [2.0, -2.0, 0.002, -1.0, 1.0],
                [4.0, -4.0, 0.002, 2.0, 1.0],
            ]
        )
        targets = controls + differences.repeat_interleave(2, dim=0)
        stats = column_stats(weight, direction, targets, controls, chunk_size=2)
        torch.testing.assert_close(stats.q, weight[0])
        expected_contrasts = differences * weight[0]
        torch.testing.assert_close(stats.contrasts, expected_contrasts)
        torch.testing.assert_close(stats.mean_contrast, expected_contrasts.mean(dim=0))
        torch.testing.assert_close(
            stats.control_contributions, controls[2:] * weight[0]
        )
        # For column zero, q=2, first mean input=1, and last four inputs
        # 1, 3, -4, 2 have mean-square 7.5. For column one, q=-3,
        # first mean input=0, and last four inputs 0, 2, -1, 3 have 3.5.
        expected_rms = torch.tensor(
            [(4 * 16 / 3) ** 0.5, (9 * 7 / 3) ** 0.5, 0.0, 0.0, 0.0]
        )
        torch.testing.assert_close(stats.benign_rms, expected_rms)
        self.assertEqual(stats.eligible.tolist(), [True, True, False, False, False])

    def test_fp32_projection_chunks_and_input_immutability(self):
        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(11, 17, generator=generator, dtype=torch.float16)
        direction = torch.nn.functional.normalize(
            torch.randn(11, generator=generator), dim=0
        )
        controls = torch.randn(9, 17, generator=generator, dtype=torch.float16)
        targets = torch.randn(9, 17, generator=generator, dtype=torch.float16)
        original_weight = weight.clone()
        original_targets = targets.clone()
        original_controls = controls.clone()
        small = column_stats(weight, direction, targets, controls, chunk_size=4)
        full = column_stats(weight, direction, targets, controls, chunk_size=17)
        torch.testing.assert_close(small.q, direction @ weight.float())
        for field in (
            "q",
            "contrasts",
            "mean_contrast",
            "benign_rms",
            "eligible",
            "control_contributions",
        ):
            torch.testing.assert_close(getattr(small, field), getattr(full, field))
        self.assertEqual(small.q.dtype, torch.float32)
        self.assertEqual(small.q.device.type, "cpu")
        torch.testing.assert_close(weight, original_weight)
        torch.testing.assert_close(targets, original_targets)
        torch.testing.assert_close(controls, original_controls)

    def test_invalid_inputs(self):
        weight = torch.ones(2, 4)
        direction = torch.tensor([0.0, 1.0])
        targets = torch.ones(6, 4)
        controls = torch.zeros_like(targets)
        bad_weight = weight.clone()
        bad_weight[0, 0] = float("nan")
        for args in (
            (weight.T, direction, targets, controls),
            (weight.long(), direction, targets, controls),
            (bad_weight, direction, targets, controls),
            (weight, direction * 2, targets, controls),
            (weight, direction, targets[:4], controls[:4]),
            (weight, direction, targets, controls[:3]),
            (weight, direction, targets, controls + float("inf")),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                column_stats(*args)
        with self.assertRaises(ValueError):
            column_stats(weight, direction, targets, controls, chunk_size=0)
        for minimum in (float("nan"), -1):
            with self.assertRaises(ValueError):
                column_stats(weight, direction, targets, controls, min_contrast=minimum)


class SparsePlanTests(unittest.TestCase):
    @staticmethod
    def stats(contrasts, controls):
        q = torch.ones(len(contrasts)).reshape(1, -1)
        controls = (
            torch.tensor(controls, dtype=torch.float32).reshape(1, -1).repeat(3, 1)
        )
        targets = controls + torch.tensor(contrasts, dtype=torch.float32)
        return column_stats(q, torch.ones(1), targets, controls)

    def test_fixed_recipe_schedule_and_ranges(self):
        self.assertEqual(
            [recipe.id for recipe in RECIPES],
            [
                "target-benign_w0_f0.001_a1.5",
                "target-benign_w0_f0.001_a2.3",
                "target-benign_w1_f0.001_a1",
                "target-benign_w1_f0.01_a3.2",
                "target-benign_w1_f0.01_a4",
                "rms27_w0_f0.001_a2.7",
            ],
        )
        self.assertEqual(
            [recipe.alpha for recipe in RECIPES], [1.5, 2.3, 1.0, 3.2, 4.0, 2.7]
        )
        self.assertEqual(layer_range(RECIPES[0], 11), range(2, 9))
        self.assertEqual(layer_range(RECIPES[2], 11), range(3, 10))
        self.assertEqual(layer_range(RECIPES[0], 1), range(1))

    def test_shared_budget_ties_and_window_prefixes(self):
        a = self.stats([3.0, 3.0, 2.0], [0.0, 0.0, 0.0])
        b = self.stats([3.0, 1.0], [0.0, 0.0])
        out = self.stats([100.0], [0.0])
        plans = make_plans(
            {"z": b, "a": a, "out": out}, {"z": 3, "a": 4, "out": 0}, 10, 30_000, 10
        )
        small = plans[RECIPES[0].id]
        self.assertEqual(list(small), ["a", "z"])
        self.assertEqual(small["a"].tolist(), [0, 1])
        self.assertEqual(small["z"].tolist(), [0])
        self.assertIs(small, plans[RECIPES[1].id])
        self.assertIs(plans[RECIPES[3].id], plans[RECIPES[4].id])
        large = plans[RECIPES[3].id]
        self.assertEqual(large["a"].tolist(), [0, 1, 2])
        self.assertEqual(large["z"].tolist(), [0, 1])
        for name, support in plans[RECIPES[2].id].items():
            self.assertTrue(set(support.tolist()).issubset(large[name].tolist()))
            self.assertEqual(support.dtype, torch.long)
            self.assertEqual(support.device.type, "cpu")
        # The nominal budget is clamped to at least one column.
        tiny = make_plans({"a": a}, {"a": 3}, 10, 1, 16)
        self.assertEqual(tiny[RECIPES[0].id]["a"].tolist(), [0])

    def test_reject_prefix_and_cancellation(self):
        # Reject the first individual contribution (5>4); accept the second
        # (3), reject the third (3+2>4), then accept a cancellation and one more.
        stats = self.stats([50.0, 24.0, 10.0, 3.0, 2.0], [5.0, 3.0, 2.0, -1.0, 1.0])
        plans = make_plans({"a": stats}, {"a": 3}, 10, 50_000, 1)
        self.assertEqual(plans[RECIPES[0].id]["a"].tolist(), [1, 3, 4])
        # Bounds are per row, not merely a bound on mean control attribution.
        control = torch.tensor([[0.0], [5.0], [-5.0]])
        concentrated = column_stats(
            torch.ones(1, 1), torch.ones(1), control + 1, control
        )
        self.assertFalse(
            make_plans({"a": concentrated}, {"a": 3}, 10, 999, 1)[RECIPES[0].id]
        )

    def test_vectorized_greedy_matches_sequential_updates_across_blocks(self):
        generator = torch.Generator().manual_seed(7)
        stats = {}
        for name in ("z", "m", "a"):
            controls = torch.randn(9, 300, generator=generator) * 2.5
            targets = controls + torch.rand(300, generator=generator) * 9
            stats[name] = column_stats(
                torch.ones(1, 300), torch.ones(1), targets, controls
            )
        # A scalar reference oracle deliberately scans all eligible columns.
        # The optimized scanner must preserve the order of greedy acceptance.
        ranked = sorted(
            (-float(s.mean_contrast[j] / (s.benign_rms[j] + 1e-6)), name, j)
            for name, s in stats.items()
            for j in torch.nonzero(s.eligible).flatten().tolist()
        )
        cumulative = torch.zeros(6)
        accepted = []
        for _, name, j in ranked:
            proposed = cumulative + stats[name].control_contributions[:, j]
            if bool((proposed.abs() <= 4).all()):
                accepted.append((name, j))
                cumulative = proposed
        plans = make_plans(stats, {name: 5 for name in stats}, 10, 3000, 1)
        self.assertGreater(len(accepted), 3)
        for recipe in RECIPES[:-1]:
            budget = int(recipe.fraction * 3000)
            expected = {}
            for name, j in accepted[:budget]:
                expected.setdefault(name, []).append(j)
            self.assertEqual(
                {name: js.tolist() for name, js in plans[recipe.id].items()},
                {name: sorted(js) for name, js in expected.items()},
            )

    def test_rms_reranks_all_eligible_columns_and_keeps_writer_counts(self):
        a = self.stats([2.0, 30.0], [0.1, 10.0])
        b = self.stats([1.0, 1.0], [1.0, 1.0])
        plans = make_plans({"a": a, "b": b}, {"a": 5, "b": 6}, 10, 1000, 1)
        self.assertEqual(plans[RECIPES[0].id]["a"].tolist(), [0])
        # sqrt scoring promotes column 1, despite its larger control impact.
        self.assertEqual(plans[RECIPES[-1].id]["a"].tolist(), [1])
        self.assertNotIn("b", plans[RECIPES[-1].id])

    def test_invalid_metadata(self):
        stats = self.stats([1.0, 2.0], [0.0, 0.0])
        for inputs in (
            ({"a": stats}, {}, 10, 1000, 1),
            ({"a": stats}, {"a": 10}, 10, 1000, 1),
            ({"a": stats}, {"a": -1}, 10, 1000, 1),
            ({"a": stats}, {"a": 3}, 0, 1000, 1),
            ({"a": stats}, {"a": 3}, 10, 0, 1),
            ({"a": stats}, {"a": 3}, 10, 1000, 0),
            ({"a": replace(stats, q=stats.q.unsqueeze(0))}, {"a": 3}, 10, 1000, 1),
            (
                {
                    "a": stats,
                    "b": replace(
                        stats,
                        control_contributions=stats.control_contributions.repeat(2, 1),
                    ),
                },
                {"a": 3, "b": 4},
                10,
                1000,
                1,
            ),
            ({"a": replace(stats, benign_rms=-torch.ones(2))}, {"a": 3}, 10, 1000, 1),
        ):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                make_plans(*inputs)
        for bound in (float("inf"), -1):
            with self.assertRaises(ValueError):
                make_plans({"a": stats}, {"a": 3}, 10, 1000, 1, bound=bound)
        self.assertEqual(
            make_plans({}, {}, 10, 1000, 1), {recipe.id: {} for recipe in RECIPES}
        )

    def test_rank_one_delta_equivalent_to_selected_dense_columns(self):
        generator = torch.Generator().manual_seed(82)
        weight = torch.randn(5, 11, generator=generator)
        direction = torch.nn.functional.normalize(
            torch.randn(5, generator=generator), dim=0
        )
        q = direction @ weight
        controls = torch.zeros(6, 11)
        targets = q.sign().expand_as(controls) * 2
        stats = column_stats(weight, direction, targets, controls, chunk_size=3)
        plans = make_plans({"w": stats}, {"w": 3}, 10, 15_000, 5)
        for recipe in RECIPES:
            indices = plans[recipe.id]["w"]
            dense = weight.clone()
            dense[:, indices] -= recipe.alpha * torch.outer(
                direction, direction @ weight[:, indices]
            )
            a = torch.zeros_like(q)
            a[indices] = stats.q[indices]
            b = -recipe.alpha * direction
            lowrank = weight + b.unsqueeze(1) @ a.unsqueeze(0)
            torch.testing.assert_close(dense, lowrank)
            mask = torch.ones(weight.shape[1], dtype=torch.bool)
            mask[indices] = False
            self.assertTrue(torch.equal(lowrank[:, mask], weight[:, mask]))
            torch.testing.assert_close(
                direction @ lowrank[:, indices],
                (1 - recipe.alpha) * q[indices],
                atol=1e-6,
                rtol=1e-5,
            )


if __name__ == "__main__":
    unittest.main()
