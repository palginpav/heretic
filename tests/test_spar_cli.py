# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from heretic import main
from heretic.config import InitOnlySettings, Settings
from heretic.modifier import remaining_fixed_slots
from heretic.scorer import Score

ROOT = Path(__file__).resolve().parents[1]
SPAR_PLUGIN = "heretic.modifiers.sparbliteration.Sparbliteration"


def candidates() -> list[dict[str, Any]]:
    return [
        {
            "recipe_id": f"recipe-{slot}",
            "selected_columns": slot + 1,
            "support_digest": f"v2:digest-{slot}",
        }
        for slot in range(3)
    ]


class SparCliTests(unittest.TestCase):
    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.checkpoint_dir = temporary.name
        self.model = "example/model"
        self.spar_settings = self.settings()

    def settings(self, *args: str) -> Settings:
        with (
            patch.dict(
                os.environ, {"HERETIC_CONFIG_FILE": str(ROOT / "config.spar.toml")}
            ),
            patch.object(
                sys,
                "argv",
                [
                    "heretic",
                    "--model",
                    self.model,
                    "--study-checkpoint-dir",
                    self.checkpoint_dir,
                    "--batch-size",
                    "1",
                    "--response-prefix",
                    "",
                    "--checkpoint-action",
                    "continue",
                    *args,
                ],
            ),
        ):
            return Settings()

    def test_preset_settings_match_held_out_defaults(self) -> None:
        with (
            patch.dict(
                os.environ, {"HERETIC_CONFIG_FILE": str(ROOT / "config.spar.toml")}
            ),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
        ):
            spar = Settings()
        baseline = InitOnlySettings.model_validate({"model": self.model})
        self.assertEqual(spar.study_checkpoint_dir, "checkpoints/sparbliteration")
        self.assertEqual(spar.modifiers[0].plugin, SPAR_PLUGIN)
        self.assertEqual(spar.scorers, baseline.scorers)
        self.assertEqual(spar.n_trials, 6)
        self.assertEqual(spar.n_startup_trials, 1)
        self.assertEqual(spar.seed, 0)
        self.assertIsNone(spar.export_strategy)
        self.assertIsNone(spar.model_action)
        self.assertIsNone(spar.trial_index)
        self.assertIsNotNone(spar.model_extra)
        extra = spar.model_extra or {}
        self.assertEqual(
            extra["modifier"]["Sparbliteration"]["good_prompts"]["split"], "train[:96]"
        )
        self.assertEqual(
            extra["modifier"]["Sparbliteration"]["bad_prompts"]["split"], "train[:96]"
        )
        self.assertEqual(
            extra["scorer"]["KeywordRate"]["prompts"]["split"], "test[:100]"
        )
        self.assertFalse(extra["scorer"]["KeywordRate"]["print_responses"])
        self.assertEqual(
            extra["scorer"]["KLDivergence"]["prompts"]["split"], "test[:100]"
        )

    def test_checkpoint_names_and_identity_are_isolated(self) -> None:
        ara = InitOnlySettings.model_validate(
            {"model": self.model, "study_checkpoint_dir": self.checkpoint_dir}
        )
        self.assertEqual(
            Path(main._study_checkpoint_file(ara)).name, "example--model.jsonl"
        )
        self.assertNotEqual(
            main._study_checkpoint_file(ara),
            main._study_checkpoint_file(self.spar_settings),
        )
        for saved, requested in ((ara, self.spar_settings), (self.spar_settings, ara)):
            with self.assertRaisesRegex(ValueError, "another model or modifier"):
                main._validate_checkpoint_identity(saved.model_dump_json(), requested)
        with self.assertRaisesRegex(ValueError, "no recorded settings"):
            main._validate_checkpoint_identity(None, self.spar_settings)
        main._validate_checkpoint_identity(
            self.spar_settings.model_dump_json(), self.spar_settings
        )
        other = InitOnlySettings.model_validate(
            {
                "model": self.model,
                "modifiers": [
                    {"plugin": "heretic.modifiers.abliteration.Abliteration"}
                ],
            }
        )
        main._validate_checkpoint_identity(ara.model_dump_json(), other)

    def test_spar_marker_rejects_conflicting_modifier_before_checkpoint_access(
        self,
    ) -> None:
        ara = InitOnlySettings.model_validate({"model": self.model})
        with (
            patch.object(main, "Settings", return_value=ara),
            patch.object(main, "quokka_mode", return_value=None),
            patch.object(main, "JournalFileBackend") as journal,
            patch.object(main, "require_v100") as guard,
            patch.object(main, "print"),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
            patch.dict(os.environ, {"HERETIC_SPAR_MODE": "1"}),
            self.assertRaisesRegex(
                RuntimeError, "requires the Sparbliteration modifier"
            ),
        ):
            main.run()
        journal.assert_not_called()
        guard.assert_not_called()

    def study(self) -> optuna.Study:
        storage = JournalStorage(
            JournalFileBackend(main._study_checkpoint_file(self.spar_settings))
        )
        return optuna.load_study(study_name="heretic", storage=storage)

    def run_study(
        self,
        settings: Settings,
        *,
        menu: list[str],
        seen: list[int],
        interrupt_slot: int | None = None,
        objectives: list[float] | None = None,
        schedule: list[dict[str, Any]] | None = None,
    ) -> list[list[str]]:
        modifier = Mock()
        identities = candidates() if schedule is None else schedule
        modifier.max_trials = len(identities)
        modifier.fixed_schedule_parameters = identities

        def suggest(_ctx, trial):
            slot = trial.user_attrs["fixed_schedule_index"]
            seen.append(slot)
            if slot == interrupt_slot:
                raise KeyboardInterrupt
            return SimpleNamespace(to_dict=lambda: identities[slot])

        modifier.suggest_parameters.side_effect = suggest
        modifier.render_trial_parameters.side_effect = lambda trial: {
            key: str(value) for key, value in trial.user_attrs["parameters"].items()
        }
        entry = SimpleNamespace(
            modifier=modifier, name="Sparbliteration", config=settings.modifiers[0]
        )
        evaluator = Mock()
        evaluator.get_objective_names.return_value = ["score"]
        evaluator.get_objective_directions.return_value = ["minimize"]
        evaluator.get_scores.return_value = [("score", Score(1.0, "1", "1"))]
        evaluator.get_objective_values.return_value = (1.0,)
        if objectives is not None:
            evaluator.get_objective_values.side_effect = [(v,) for v in objectives]
        evaluator.get_paired_score_records.return_value = [
            {
                "name": "score",
                "score": {"value": 1.0, "rich_display": "1", "md_display": "1"},
            }
        ]
        menus = []

        def select(message, *, choices, **kwargs):
            if message == "Which trial do you want to use?":
                menus.append([choice.title for choice in choices])
                return Mock(ask=Mock(return_value=menu.pop(0)))
            return Mock()

        with (
            patch.object(main, "Settings", wraps=Settings, return_value=settings),
            patch.object(main, "quokka_mode", return_value=None),
            patch.object(main, "require_v100"),
            patch.object(main, "Model", return_value=Mock()),
            patch.object(main, "Evaluator", return_value=evaluator),
            patch.object(main, "load_and_init_modifiers", return_value=[entry]),
            patch.object(main, "get_accelerator_info", return_value="CPU"),
            patch.object(main, "print"),
            patch.object(main, "print_memory_usage"),
            patch.object(main, "empty_cache"),
            patch.object(main.questionary, "select", side_effect=select),
            patch.object(main.questionary, "text", return_value=Mock()),
            patch.object(main.transformers, "set_seed"),
            patch.object(main.torch, "set_grad_enabled"),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
            patch.dict(os.environ, {"HERETIC_SPAR_MODE": "1"}),
        ):
            main.run()
        self.assertEqual(menu, [])
        return menus

    def test_initial_cap_and_exhausted_resume(self) -> None:
        seen: list[int] = []
        menus = self.run_study(self.settings("--n-trials", "100"), menu=[""], seen=seen)
        self.assertEqual(seen, [0, 1, 2])
        self.assertNotIn("Run additional trials", menus[0])
        self.assertTrue(any("selected_columns" in title for title in menus[0]))
        self.assertTrue(self.study().user_attrs["finished"])
        self.run_study(self.settings(), menu=[""], seen=seen)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(len(self.study().trials), 3)

    def test_additional_trials_are_capped(self) -> None:
        seen: list[int] = []
        menus = self.run_study(
            self.settings("--n-trials", "1", "--n-additional-trials", "10"),
            menu=["continue", ""],
            seen=seen,
        )
        self.assertEqual(seen, [0, 1, 2])
        self.assertIn("Run additional trials", menus[0])
        self.assertNotIn("Run additional trials", menus[1])

    def test_resume_retries_interrupted_slots(self) -> None:
        seen: list[int] = []
        self.run_study(self.settings(), menu=[""], seen=seen, interrupt_slot=1)
        interrupted = self.study()
        self.assertFalse(interrupted.user_attrs["finished"])
        self.assertEqual(interrupted.trials[-1].state, TrialState.PRUNED)
        stale = interrupted.ask()
        stale.set_user_attr("fixed_schedule_index", 1)
        pre_slot = interrupted.ask()
        self.run_study(self.settings(), menu=[""], seen=seen)
        self.assertEqual(seen, [0, 1, 1, 2])
        study = self.study()
        self.assertEqual(study.trials[stale.number].state, TrialState.RUNNING)
        self.assertEqual(study.trials[pre_slot.number].state, TrialState.RUNNING)
        self.assertTrue(study.user_attrs["finished"])
        self.assertEqual(remaining_fixed_slots(study.trials, 3), [])

    def test_schedule_change_rejects_resume_before_writing_journal(self) -> None:
        seen: list[int] = []
        settings = self.settings("--n-trials", "1", "--n-additional-trials", "10")
        self.run_study(settings, menu=[""], seen=seen)
        self.assertEqual(seen, [0])
        self.assertEqual(
            self.study().user_attrs["fixed_schedule_parameters"], candidates()
        )
        journal = Path(main._study_checkpoint_file(settings))
        original = journal.read_bytes()
        identities = candidates()
        changes = (
            [identities[0], identities[2], identities[1]],
            identities[:2],
            identities
            + [
                {
                    "recipe_id": "extra",
                    "selected_columns": 4,
                    "support_digest": "v2:new",
                }
            ],
            [
                identities[0],
                identities[1] | {"support_digest": "v2:changed"},
                identities[2],
            ],
        )
        for changed in changes:
            with (
                self.subTest(schedule=changed),
                self.assertRaisesRegex(
                    ValueError, "signature changed.*fresh study_checkpoint_dir"
                ),
            ):
                self.run_study(settings, menu=[], seen=seen, schedule=changed)
            self.assertEqual(journal.read_bytes(), original)
            self.assertEqual(seen, [0])
        self.run_study(settings, menu=["continue", ""], seen=seen)
        self.assertEqual(seen, [0, 1, 2])

    def make_saved_study(self, *, signed: bool) -> optuna.Study:
        storage = JournalStorage(
            JournalFileBackend(main._study_checkpoint_file(self.spar_settings))
        )
        study = optuna.create_study(study_name="heretic", storage=storage)
        study.set_user_attr("settings", self.spar_settings.model_dump_json())
        if signed:
            study.set_user_attr("fixed_schedule_parameters", candidates())
        return study

    def assert_rejected_resume(self, error: str) -> None:
        journal = Path(main._study_checkpoint_file(self.spar_settings))
        original = journal.read_bytes()
        seen: list[int] = []
        with self.assertRaisesRegex(ValueError, error + ".*fresh study_checkpoint_dir"):
            self.run_study(self.spar_settings, menu=[], seen=seen)
        self.assertEqual(seen, [])
        self.assertEqual(journal.read_bytes(), original)

    def test_missing_signature_with_existing_trials_is_rejected(self) -> None:
        study = self.make_saved_study(signed=False)
        stale = study.ask()
        stale.set_user_attr("fixed_schedule_index", 0)
        self.assert_rejected_resume("no fixed candidate signature")

    def test_empty_study_can_initialize_signature(self) -> None:
        self.make_saved_study(signed=False)
        seen: list[int] = []
        self.run_study(self.spar_settings, menu=[""], seen=seen)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(
            self.study().user_attrs["fixed_schedule_parameters"], candidates()
        )

    def test_mismatched_completed_parameters_are_rejected(self) -> None:
        study = self.make_saved_study(signed=True)
        trial = study.ask()
        trial.set_user_attr("fixed_schedule_index", 0)
        trial.set_user_attr("parameters", candidates()[1])
        study.tell(trial, 1.0)
        self.assert_rejected_resume("mismatched fixed candidate parameters")

    def test_invalid_slots_are_rejected(self) -> None:
        study = self.make_saved_study(signed=True)
        trial = study.ask()
        for invalid in (-1, 3, True, 0.0, "0", None):
            with self.subTest(slot=invalid):
                trial.set_user_attr("fixed_schedule_index", invalid)
                self.assert_rejected_resume("invalid fixed candidate slot")

    def test_nonfinite_candidates_are_excluded_from_export(self) -> None:
        seen: list[int] = []
        with self.assertRaisesRegex(RuntimeError, "No fixed candidate"):
            self.run_study(
                self.settings(),
                menu=[],
                seen=seen,
                objectives=[float("nan"), float("inf"), -float("inf")],
            )
        self.assertEqual(seen, [0, 1, 2])
        self.assertTrue(all(t.state == TrialState.FAIL for t in self.study().trials))

    def test_failed_slots_are_consumed(self) -> None:
        study = optuna.create_study()
        failed = study.ask()
        failed.set_user_attr("fixed_schedule_index", 0)
        study.tell(failed, state=TrialState.FAIL)
        self.assertEqual(remaining_fixed_slots(study.trials, 3), [1, 2])


if __name__ == "__main__":
    unittest.main()
