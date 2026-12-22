# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import optuna
from optuna.trial import TrialState
from test_spar_opt_cli import REFERENCE, ROOT, SparOptCliFixture

from heretic import main
from heretic.config import Settings


class SparBalancedCliTests(SparOptCliFixture):
    config_name = "config.spar-opt.toml"

    def test_preset_and_checkpoint_isolation(self) -> None:
        with (
            patch.dict(
                os.environ, {"HERETIC_CONFIG_FILE": str(ROOT / self.config_name)}
            ),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
        ):
            preset = Settings()
        self.assertEqual(preset.spar_opt_kl_limit, 0.1)
        self.assertEqual(preset.study_checkpoint_dir, "checkpoints/spar-opt-balanced")
        self.assertEqual((preset.n_trials, preset.n_startup_trials), (100, 10))
        self.assertEqual(self.journal().name, "example--model--spar-opt-balanced.jsonl")

        self.config_name = "config.spar-opt-legacy.toml"
        legacy = self.settings("--n-trials", "1")
        self.run_study(legacy, [""])
        legacy_path = self.journal()
        original = legacy_path.read_bytes()
        self.config_name = "config.spar-opt.toml"
        balanced = self.settings("--n-trials", "2")
        self.run_study(balanced, [""])
        self.assertEqual(len(self.study().trials), 2)
        self.assertNotEqual(legacy_path, self.journal())
        self.assertEqual(legacy_path.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "search or KL limit changed"):
            main._validate_checkpoint_identity(legacy.model_dump_json(), balanced)
        with self.assertRaisesRegex(ValueError, "search or KL limit changed"):
            main._validate_checkpoint_identity(balanced.model_dump_json(), legacy)

    def test_default_budget_and_independent_reference_trials(self) -> None:
        self.run_study(
            self.settings(),
            [""],
            score_for_trial=lambda _, p: (p.alpha / 8, p.fraction * 10),
        )
        trials = self.study().trials
        self.assertEqual(len(trials), 100)
        self.assertTrue(all(t.state == TrialState.COMPLETE for t in trials))
        self.assertEqual(trials[0].params, REFERENCE)
        self.assertEqual(trials[1].params, REFERENCE | {"policy": "target-rms-sqrt-v1"})
        for policy in ("benign-aware", "target-rms-sqrt-v1"):
            arm = [t for t in trials if t.user_attrs["spar_opt_policy"] == policy]
            self.assertEqual(len(arm), 50)
            self.assertTrue(all(t.params["policy"] == policy for t in arm))
            self.assertGreater(len({t.params["alpha"] for t in arm}), 1)
        self.assertTrue(self.study().user_attrs["finished"])
        self.sampler.assert_not_called()

    def test_resume_replaces_pruned_attempt_and_preserves_ledger(self) -> None:
        settings = self.settings("--n-trials", "6", "--seed", "42")
        self.run_study(settings, [""], interrupt_at=1)
        before = self.study().trials
        self.assertEqual(before[1].state, TrialState.PRUNED)
        stale = self.study().ask()
        self.run_study(self.settings("--seed", "99"), [""])
        resumed = self.study()
        self.assertEqual(resumed.trials[stale.number].state, TrialState.RUNNING)
        self.assertEqual(resumed.trials[:2], before)
        terminal = resumed.get_trials(states=(TrialState.COMPLETE, TrialState.FAIL))
        self.assertEqual(
            [t.params["policy"] for t in terminal],
            ["benign-aware", "target-rms-sqrt-v1"] * 3,
        )
        self.assertEqual(
            terminal[1].params, REFERENCE | {"policy": "target-rms-sqrt-v1"}
        )
        self.assertEqual(self.set_seed.call_args.args, (42,))
        original = self.journal().read_bytes()
        self.run_study(settings, [""])
        self.assertEqual(self.journal().read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "search or KL limit changed"):
            self.run_study(self.settings("--spar-opt-kl-limit", "0.2"), [])
        self.assertEqual(self.journal().read_bytes(), original)

    def test_eligible_pareto_selection_and_exact_kl_limit(self) -> None:
        scores = [
            (0.0, math.nextafter(0.1, math.inf)),
            (0.2, 0.1),
            (0.3, 0.05),
            (0.8, 0.08),
        ]
        self.run_study(
            self.settings("--n-trials", "4"),
            [""],
            score_for_trial=lambda i, _: scores[i],
        )
        trials = self.study().trials
        self.assertEqual([t.values for t in trials], [list(s) for s in scores])
        self.assertEqual(
            [t.user_attrs["spar_opt_feasible"] for t in trials],
            [False, True, True, True],
        )
        self.assertEqual({t.number for t in self.study().best_trials}, {1, 2})
        self.assertEqual(
            [t.constraints for t in trials], [{"kl": s[1] - 0.1} for s in scores]
        )
        candidates = [m for m in self.menus[0] if m.startswith("[Trial")]
        self.assertEqual(len(candidates), 2)
        self.assertTrue(candidates[0].startswith("[Trial   2]"))
        self.assertTrue(candidates[1].startswith("[Trial   3]"))
        target = Path(self.checkpoint_dir) / "export-adapter"
        settings = self.settings(
            "--trial-index",
            "0",
            "--model-action",
            "save",
            "--export-strategy",
            "adapter",
            "--save-directory",
            str(target),
        )
        self.run_study(settings, [])
        self.assertEqual(self.edited[-1].to_dict(), trials[1].user_attrs["parameters"])
        self.model_instance.model.save_pretrained.assert_called_once_with(
            str(target), max_shard_size=settings.max_shard_size
        )
        with self.assertRaisesRegex(ValueError, "outside the KL-eligible Pareto front"):
            self.run_study(self.settings("--trial-index", "2"), [])

        # A caller can also select a trial outside the Pareto menu using the
        # in-context shell. Validate both the saved scores and objective values.
        over_limit = trials[0]
        forged = optuna.trial.create_trial(
            values=over_limit.values,
            params=over_limit.params,
            distributions=over_limit.distributions,
            user_attrs=over_limit.user_attrs
            | {"scores": trials[1].user_attrs["scores"]},
        )
        edit_count = len(self.edited)
        for selected in (over_limit, forged):
            with self.assertRaisesRegex(ValueError, "SparOpt requires KL"):
                self.run_study(self.settings(), [selected])
        self.assertEqual(len(self.edited), edit_count)

    def test_failed_slots_and_no_eligible_exports(self) -> None:
        self.run_study(
            self.settings("--n-trials", "4"),
            [""],
            zero_at=(0,),
            nonfinite_at=(1,),
            score_for_trial=lambda *_: (0.0, 0.2),
        )
        trials = self.study().trials
        self.assertEqual(
            [t.state for t in trials], [TrialState.FAIL] * 2 + [TrialState.COMPLETE] * 2
        )
        self.assertEqual(
            [t.user_attrs["spar_opt_policy"] for t in trials],
            ["benign-aware", "target-rms-sqrt-v1"] * 2,
        )
        self.assertFalse(any(m.startswith("[Trial") for m in self.menus[0]))
        with self.assertRaisesRegex(RuntimeError, "No SparOpt trial meets KL"):
            self.run_study(
                self.settings("--trial-index", "0", "--model-action", "save"), []
            )
        self.model_instance.model.save_pretrained.assert_not_called()
        self.model_instance.get_merged_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
