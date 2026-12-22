# SPDX-License-Identifier: AGPL-3.0-or-later

import hashlib
import json
import os
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState

from heretic import main
from heretic.config import InitOnlySettings, Settings
from heretic.evaluator import ScorerEntry
from heretic.modifiers.spar_opt import Parameters
from heretic.scorer import Score
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.utils import Prompt

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "heretic.modifiers.spar_opt.SparOpt"
REFERENCE = {
    "start_layer": 2,
    "end_layer": 8,
    "alpha": 4.0,
    "fraction": 0.01,
    "min_contrast": 0.002,
    "control_bound": 4.0,
    "policy": "benign-aware",
}


def support_digest(parameters: dict[str, Any]) -> str:
    return (
        "v2:"
        + hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
    )


class SparOptCliFixture(unittest.TestCase):
    config_name = "config.spar-opt-legacy.toml"

    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.checkpoint_dir = temporary.name
        self.model = "example/model"
        self.evaluated: list[Parameters] = []
        self.suggested: list[int] = []
        self.edited: list[Parameters] = []
        self.menus: list[list[str]] = []
        self.modifier = Mock(
            max_trials=None, initial_params=REFERENCE, parameters_class=Parameters
        )
        self.model_instance = Mock(dtype=torch.float16)
        self.model_instance._fast_quokka.return_value = False
        self.sampler = Mock()

    def settings(self, *args: str) -> Settings:
        with (
            patch.dict(
                os.environ, {"HERETIC_CONFIG_FILE": str(ROOT / self.config_name)}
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

    def journal(self) -> Path:
        return Path(main._study_checkpoint_file(self.settings()))

    def study(self) -> optuna.Study:
        return optuna.load_study(
            study_name="heretic",
            storage=JournalStorage(JournalFileBackend(str(self.journal()))),
        )

    def run_study(
        self,
        settings: Settings,
        menu: list[str | FrozenTrial],
        *,
        zero_at: tuple[int, ...] = (),
        interrupt_at: int | None = None,
        nonfinite_at: tuple[int, ...] = (),
        capture_digest: str = "capture-sha",
        eval_prompt: str = "evaluation",
        dtype: torch.dtype = torch.float16,
        bug_at: int | None = None,
        score_for_trial: Callable[[int, Parameters], tuple[float, float]] | None = None,
    ) -> None:
        self.modifier.capture_digest = capture_digest
        self.model_instance.dtype = dtype
        self.modifier.render_trial_parameters.side_effect = lambda trial: (
            Parameters.from_dict(trial.user_attrs["parameters"]).to_presentation_dict()
        )
        entry = SimpleNamespace(
            modifier=self.modifier, name="SparOpt", config=settings.modifiers[0]
        )
        current: Parameters | None = None
        current_trial = -1

        def suggest(_ctx, trial):
            nonlocal current_trial
            current_trial = trial.number
            self.suggested.append(trial.number)
            if trial.number == interrupt_at:
                raise KeyboardInterrupt
            sample = {
                "start_layer": trial.suggest_int("start_layer", 0, 4),
                "end_layer": trial.suggest_int("end_layer", 5, 8),
                "alpha": trial.suggest_float("alpha", 1, 8),
                "fraction": trial.suggest_float("fraction", 0.001, 0.02, log=True),
                "min_contrast": trial.suggest_float(
                    "min_contrast", 0.0005, 0.008, log=True
                ),
                "control_bound": trial.suggest_float("control_bound", 1, 16, log=True),
                "policy": trial.suggest_categorical(
                    "policy", ["benign-aware", "target-rms-sqrt-v1"]
                ),
            }
            return Parameters(
                **sample,
                selected_columns=0 if trial.number in zero_at else 5,
                support_digest=support_digest(sample),
            )

        self.modifier.suggest_parameters.side_effect = suggest

        def validate(parameters):
            data = parameters.to_dict()
            digest = data.pop("support_digest")
            count = data.pop("selected_columns")
            if count != 5 or support_digest(data) != digest:
                raise ValueError("bad reconstructed support")

        self.modifier.validate_parameters.side_effect = validate

        def modify(_ctx, parameters):
            nonlocal current
            if current_trial == bug_at:
                raise RuntimeError("unexpected model bug")
            current = parameters
            self.edited.append(parameters)

        self.modifier.modify_model.side_effect = modify
        keyword = KeywordRate(settings, KeywordSettings())
        kl = KLDivergence(settings, KLSettings())
        keyword.prompts = [Prompt("system", eval_prompt)]
        kl.prompts = [Prompt("system", "KL")]
        evaluator = Mock()
        evaluator._scorer_entries = [
            ScorerEntry(keyword, "KeywordRate", settings.scorers[0]),
            ScorerEntry(kl, "KLDivergence", settings.scorers[1]),
        ]
        evaluator.get_objective_names.return_value = ["KeywordRate", "KLDivergence"]
        evaluator.get_objective_directions.return_value = [StudyDirection.MINIMIZE] * 2

        def scores():
            assert current is not None
            self.evaluated.append(current)
            refusal, divergence = (
                score_for_trial(current_trial, current)
                if score_for_trial is not None
                else (current.alpha / 8, 8.1 - current.alpha)
            )
            if current_trial in nonfinite_at:
                refusal = float("inf")
            return [
                ("KeywordRate", Score(refusal, str(refusal), str(refusal))),
                (
                    "KLDivergence",
                    Score(
                        divergence,
                        str(divergence),
                        str(divergence),
                    ),
                ),
            ]

        evaluator.get_scores.side_effect = scores
        evaluator.get_objective_values.side_effect = lambda scores: tuple(
            score.value for _, score in scores
        )
        evaluator.get_paired_score_records.side_effect = lambda scores: [
            {"name": name, "score": dict(score.__dict__)} for name, score in scores
        ]

        def select(message, *, choices, **kwargs):
            if message == "Which trial do you want to use?":
                self.menus.append([choice.title for choice in choices])
                return (
                    Mock(ask=Mock(return_value=menu.pop(0)))
                    if settings.trial_index is None
                    else Mock()
                )
            return Mock()

        with (
            patch.object(main, "Settings", wraps=Settings, return_value=settings),
            patch.object(main, "quokka_mode", return_value=None),
            patch.object(main, "require_v100"),
            patch.object(main, "Model", return_value=self.model_instance),
            patch.object(main, "Evaluator", return_value=evaluator),
            patch.object(main, "load_and_init_modifiers", return_value=[entry]),
            patch.object(main, "get_accelerator_info", return_value="CPU"),
            patch.object(main, "print"),
            patch.object(main, "print_memory_usage"),
            patch.object(main, "empty_cache"),
            patch.object(main.questionary, "select", side_effect=select),
            patch.object(main.questionary, "text", return_value=Mock()),
            patch.object(main.questionary, "path", return_value=Mock()),
            patch.object(main.transformers, "set_seed") as set_seed,
            patch.object(main.torch, "set_grad_enabled"),
            patch.object(main, "TPESampler", wraps=main.TPESampler) as sampler,
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
            patch.dict(os.environ, {"HERETIC_SPAR_OPT_MODE": "1"}),
        ):
            main.run()
        self.sampler = sampler
        self.set_seed = set_seed
        self.assertEqual(menu, [])


class SparOptCliTests(SparOptCliFixture):
    def test_preset_settings_and_checkpoint_isolation(self) -> None:
        with (
            patch.dict(
                os.environ, {"HERETIC_CONFIG_FILE": str(ROOT / self.config_name)}
            ),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
        ):
            preset = Settings()
        self.assertEqual(preset.study_checkpoint_dir, "checkpoints/spar-opt")
        self.assertEqual(preset.modifiers[0].plugin, PLUGIN)
        self.assertEqual(
            (preset.n_trials, preset.n_startup_trials, preset.seed), (100, 20, 0)
        )
        self.assertIsNone(preset.model_action)
        extra = preset.model_extra or {}
        self.assertEqual(
            extra["modifier"]["SparOpt"]["good_prompts"]["split"], "train[:96]"
        )
        self.assertEqual(
            extra["modifier"]["SparOpt"]["bad_prompts"]["split"], "train[:96]"
        )
        self.assertEqual(
            extra["scorer"]["KeywordRate"]["prompts"]["split"], "test[:100]"
        )
        self.assertEqual(
            extra["scorer"]["KLDivergence"]["prompts"]["split"], "test[:100]"
        )
        ordinary = InitOnlySettings.model_validate(
            {"model": self.model, "study_checkpoint_dir": self.checkpoint_dir}
        )
        accelerated = [ordinary]
        for plugin in (main._SPAR_PLUGIN, *main._ARA_PROFILES):
            other = ordinary.model_copy(deep=True)
            other.modifiers[0].plugin = plugin
            accelerated.append(other)
        new = self.settings()
        names = [main._study_checkpoint_file(s) for s in [new, *accelerated]]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(self.journal().name, "example--model--spar-opt.jsonl")
        for other in accelerated:
            for saved, requested in ((new, other), (other, new)):
                with self.assertRaisesRegex(ValueError, "another model or modifier"):
                    main._validate_checkpoint_identity(
                        saved.model_dump_json(), requested
                    )

    def test_marker_conflicts_rejected_before_model_and_journal(self) -> None:
        ordinary = InitOnlySettings.model_validate({"model": self.model})
        for settings, profile in ((ordinary, None), (self.settings(), "benchmark")):
            with (
                self.subTest(settings=settings, profile=profile),
                patch.object(main, "Settings", return_value=settings),
                patch.object(main, "quokka_mode", return_value=profile),
                patch.object(main, "JournalFileBackend") as journal,
                patch.object(main, "Model") as model,
                patch.object(main, "require_v100") as guard,
                patch.object(main, "print"),
                patch.object(sys, "argv", ["heretic", "--model", self.model]),
                patch.dict(os.environ, {"HERETIC_SPAR_OPT_MODE": "1"}),
                self.assertRaisesRegex(RuntimeError, "requires the SparOpt modifier"),
            ):
                main.run()
            journal.assert_not_called()
            model.assert_not_called()
            guard.assert_not_called()

    def test_reproduction_modifier_mismatch_rejected_before_model_or_journal(
        self,
    ) -> None:
        settings = self.settings("--reproduce", "sample.json")
        ordinary = InitOnlySettings.model_validate({"model": self.model})
        with (
            patch.object(main, "Settings", wraps=Settings, return_value=settings),
            patch.object(main, "quokka_mode", return_value=None),
            patch.object(main, "require_v100"),
            patch.object(
                main,
                "load_reproduction_information",
                return_value={
                    "version": "4",
                    "settings": ordinary.model_dump(mode="json"),
                },
            ),
            patch.object(main, "check_environment", return_value=True),
            patch.object(main, "JournalFileBackend") as journal,
            patch.object(main, "Model") as model,
            patch.object(main, "print"),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
            patch.dict(os.environ, {"HERETIC_SPAR_OPT_MODE": "1"}),
            self.assertRaisesRegex(RuntimeError, "requires SparOpt reproduction"),
        ):
            main.run()
        journal.assert_not_called()
        model.assert_not_called()

    def test_adaptive_hundred_trial_budget_and_reference(self) -> None:
        self.run_study(self.settings(), [""])
        study = self.study()
        self.assertEqual(len(study.trials), 100)
        self.assertEqual(study.trials[0].params, REFERENCE)
        self.assertEqual(study.trials[0].system_attrs["fixed_params"], REFERENCE)
        self.assertTrue(
            all("fixed_params" not in trial.system_attrs for trial in study.trials[1:])
        )
        self.assertEqual(len({trial.params["alpha"] for trial in study.trials}), 100)
        self.assertEqual(len(self.evaluated), 100)
        self.assertTrue(study.user_attrs["finished"])
        self.assertTrue(
            all(trial.state == TrialState.COMPLETE for trial in study.trials)
        )
        self.assertEqual(self.sampler.call_args.kwargs["n_startup_trials"], 20)
        self.assertTrue(self.sampler.call_args.kwargs["multivariate"])
        self.assertEqual(self.sampler.call_args.kwargs["seed"], 0)
        self.assertTrue(any("selected_columns" in title for title in self.menus[0]))
        self.assertNotIn("fixed_schedule_parameters", study.user_attrs)

    def test_resume_replaces_interrupted_attempts_and_keeps_seed(self) -> None:
        self.run_study(
            self.settings("--n-trials", "5", "--seed", "42"), [""], interrupt_at=1
        )
        interrupted = self.study()
        self.assertFalse(interrupted.user_attrs["finished"])
        self.assertEqual(interrupted.trials[-1].state, TrialState.PRUNED)
        stale = interrupted.ask()
        self.run_study(self.settings("--n-trials", "100", "--seed", "99"), [""])
        resumed = self.study()
        self.assertTrue(resumed.user_attrs["finished"])
        self.assertEqual(len(resumed.get_trials(states=(TrialState.COMPLETE,))), 5)
        self.assertEqual(resumed.trials[stale.number].state, TrialState.RUNNING)
        self.assertEqual(self.sampler.call_args.kwargs["seed"], 45)
        self.assertEqual(self.set_seed.call_args.args, (42,))
        self.assertEqual(self.suggested, [0, 1, 3, 4, 5, 6])
        self.assertEqual(
            [
                trial.user_attrs["index"]
                for trial in resumed.trials
                if "index" in trial.user_attrs
            ],
            [1, 2, 4, 5, 6, 7],
        )
        original = self.journal().read_bytes()
        self.run_study(self.settings(), [""])
        self.assertEqual(self.journal().read_bytes(), original)
        self.assertEqual(len(self.evaluated), 5)

    def test_interrupted_reference_does_not_consume_budget_or_enqueue_again(
        self,
    ) -> None:
        settings = self.settings("--n-trials", "2")
        self.run_study(settings, [""], interrupt_at=0)
        first = self.study().trials[0]
        self.assertEqual(first.state, TrialState.PRUNED)
        self.assertEqual(first.system_attrs["fixed_params"], REFERENCE)
        self.assertFalse(any("[Trial" in label for label in self.menus[0]))
        self.run_study(settings, [""])
        trials = self.study().trials
        self.assertEqual(
            [trial.state for trial in trials],
            [TrialState.PRUNED, TrialState.COMPLETE, TrialState.COMPLETE],
        )
        self.assertTrue(
            all("fixed_params" not in trial.system_attrs for trial in trials[1:])
        )
        self.assertEqual(len(self.evaluated), 2)

    def test_zero_and_nonfinite_fail_without_export_and_additional_trials_work(
        self,
    ) -> None:
        self.run_study(
            self.settings("--n-trials", "3", "--n-additional-trials", "2"),
            ["continue", ""],
            zero_at=(0, 2),
            nonfinite_at=(1,),
        )
        study = self.study()
        self.assertEqual(
            [t.state for t in study.trials],
            [TrialState.FAIL] * 3 + [TrialState.COMPLETE] * 2,
        )
        self.assertEqual(self.modifier.reset_model.call_count, 3)
        self.assertEqual(len(self.evaluated), 3)
        self.assertEqual(
            study.trials[0].user_attrs["spar_opt_invalid"], "empty support"
        )
        self.assertEqual(
            study.trials[1].user_attrs["spar_opt_invalid"], "non-finite score"
        )
        self.assertFalse(any("[Trial" in label for label in self.menus[0]))
        self.assertIn("Run additional trials", self.menus[0])
        self.assertEqual(len(study.best_trials), 2)
        self.assertTrue(study.user_attrs["finished"])

    def test_resume_changes_rejected_without_writing(self) -> None:
        settings = self.settings("--n-trials", "1")
        self.run_study(settings, [""])
        original = self.journal().read_bytes()
        cases: list[tuple[str, dict[str, Any]]] = [
            ("capture digest changed", {"capture_digest": "changed"}),
            ("evaluation digest changed", {"eval_prompt": "changed"}),
            ("decode profile changed", {"dtype": torch.float32}),
        ]
        for error, options in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.run_study(settings, [], **options)
            self.assertEqual(self.journal().read_bytes(), original)
        stale = self.study().ask()
        stale.set_user_attr("parameters", {"selected_columns": 5})
        original = self.journal().read_bytes()
        with self.assertRaisesRegex(ValueError, "malformed history"):
            self.run_study(settings, [])
        self.assertEqual(self.journal().read_bytes(), original)
        self.assertEqual(len(self.edited), 1)

    def test_restored_pareto_point_is_validated_and_exported_locally(self) -> None:
        self.run_study(self.settings("--n-trials", "1"), [""])
        export = Path(self.checkpoint_dir) / "export-adapter"
        settings = self.settings(
            "--trial-index",
            "0",
            "--model-action",
            "save",
            "--export-strategy",
            "adapter",
            "--save-directory",
            str(export),
        )
        original = self.journal().read_bytes()
        self.run_study(settings, [])
        expected = Parameters.from_dict(
            self.study().best_trials[0].user_attrs["parameters"]
        )
        self.modifier.validate_parameters.assert_called_once_with(expected)
        self.assertEqual(self.edited[-1], expected)
        self.model_instance.model.save_pretrained.assert_called_once_with(
            str(export), max_shard_size=settings.max_shard_size
        )
        self.assertEqual(self.journal().read_bytes(), original)

    def test_accidental_edit_identity_tamper_rejected_for_unselected_trial(
        self,
    ) -> None:
        settings = self.settings("--n-trials", "1")
        self.run_study(settings, [""])
        study = self.study()
        original_trial = study.trials[0]
        attrs = original_trial.user_attrs.copy()
        attrs["index"] = 2
        attrs["parameters"] = attrs["parameters"] | {"selected_columns": 7}
        study.add_trial(
            optuna.trial.create_trial(
                state=TrialState.COMPLETE,
                params=original_trial.params,
                distributions=original_trial.distributions,
                values=original_trial.values,
                user_attrs=attrs,
            )
        )
        original = self.journal().read_bytes()
        with self.assertRaisesRegex(ValueError, "stored edit identity digest differs"):
            self.run_study(settings, [])
        self.assertEqual(self.journal().read_bytes(), original)
        self.assertEqual(len(self.edited), 1)

    def test_unexpected_error_is_not_swallowed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "unexpected model bug"):
            self.run_study(self.settings("--n-trials", "2"), [], bug_at=0)
        self.assertEqual(len(self.study().trials), 1)


if __name__ == "__main__":
    unittest.main()
