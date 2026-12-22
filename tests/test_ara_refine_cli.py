# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import StudyDirection
from optuna.trial import TrialState

from heretic import ara_history, main
from heretic.ara_history import History, Observation
from heretic.ara_refine_search import arm_for_slot, terminal_trials
from heretic.config import InitOnlySettings, Settings
from heretic.evaluator import ScorerEntry
from heretic.modifiers.ara import ARA, Parameters
from heretic.scorer import Score
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.utils import Prompt

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config.ara-refine.toml"


class RefineCliTests(unittest.TestCase):
    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.model = "example/model"
        self.source = self.work / "classic.jsonl"
        self.source.write_bytes(b"mocked classic journal read only\n")
        observations = (
            Observation(50, Parameters(2, 14, 0.3, 0.002, 0.4, 5), 0.16, 0.06),
            Observation(81, Parameters(3, 12, 0.4, 0.003, 0.35, 7), 0.17, 0.02),
            Observation(100, Parameters(2, 15, 0.5, 0.0025, 0.5, 7), 0.15, 0.09),
            Observation(1, Parameters(3, 12, 0.38, 0.003, 0.36, 7), 0.0, 0.9),
        )
        self.history = History(observations, observations[:3], 42, "classic-digest")
        self.model_instance = Mock(
            dtype=torch.float16, needs_reload=False, processor=None
        )
        self.model_instance._fast_quokka.return_value = False
        self.model_instance.get_layers.return_value = list(range(16))
        self.kl_called: list[int] = []
        self.keyword_called: list[int] = []
        self.menus: list[list[str]] = []
        self.edits: list[Parameters] = []

    def settings(self, *args: str) -> Settings:
        with (
            patch.dict(os.environ, {"HERETIC_CONFIG_FILE": str(CONFIG)}),
            patch.object(
                sys,
                "argv",
                [
                    "heretic",
                    "--model",
                    self.model,
                    "--study-checkpoint-dir",
                    str(self.work / "refine"),
                    "--ara-refine-source",
                    str(self.source),
                    "--batch-size",
                    "2",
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
        menu: list,
        *,
        scores: dict[int, tuple[float, float]] | None = None,
        interrupt_at: int | None = None,
        capture_digest: str = "capture-sha",
        eval_prompt: str = "evaluation",
    ) -> None:
        scores = scores or {}
        current = -1
        modifier = Mock(max_trials=None, good_prompt_count=400, bad_prompt_count=400)
        modifier.parameters_class = Parameters
        modifier.settings.profile = True
        modifier.capture_prompt_digest = capture_digest

        def suggest(ctx, trial):
            nonlocal current
            current = trial.number
            return ARA.suggest_parameters(modifier, ctx, trial)

        def modify(_ctx, parameters):
            self.edits.append(parameters)
            if current == interrupt_at:
                raise KeyboardInterrupt

        modifier.suggest_parameters.side_effect = suggest
        modifier.modify_model.side_effect = modify
        modifier.render_trial_parameters.side_effect = lambda trial: {
            name: str(value) for name, value in trial.user_attrs["parameters"].items()
        }
        entry = SimpleNamespace(
            modifier=modifier, name="Refine ARA", config=settings.modifiers[0]
        )
        keyword = KeywordRate(settings, KeywordSettings())
        divergence = KLDivergence(settings, KLSettings())
        keyword.prompts = [Prompt("system", eval_prompt)]
        divergence.prompts = [Prompt("system", "KL")]
        evaluator = Mock()
        evaluator._scorer_entries = [
            ScorerEntry(keyword, "Refusals", settings.scorers[0]),
            ScorerEntry(divergence, "KL divergence", settings.scorers[1]),
        ]
        evaluator.get_objective_names.return_value = ["Refusals", "KL divergence"]
        evaluator.get_objective_directions.return_value = [StudyDirection.MINIMIZE] * 2
        evaluator.get_objective_values.side_effect = lambda scored: tuple(
            s.value for _, s in scored
        )
        evaluator.get_paired_score_records.side_effect = lambda scored: [
            {"name": name, "score": dict(score.__dict__), "baseline": {"value": 0.0}}
            for name, score in scored
        ]

        def kl_score(_ctx):
            self.kl_called.append(current)
            value = scores.get(current, (0.25, 0.05))[1]
            return Score(value, str(value), str(value))

        def refusal_score(_ctx):
            self.keyword_called.append(current)
            value = scores.get(current, (0.25, 0.05))[0]
            return Score(value, str(value), str(value))

        def select(message, *, choices, **kwargs):
            if message == "Which trial do you want to use?":
                self.menus.append([choice.title for choice in choices])
                return (
                    Mock(ask=Mock(return_value=menu.pop(0)))
                    if settings.trial_index is None
                    else Mock()
                )
            return Mock()

        def history_loader(path, request, parents):
            self.assertEqual(path, self.source.resolve())
            self.assertEqual(tuple(parents), (50, 81, 100))
            request.seed = self.history.seed
            return self.history

        with (
            patch.object(ara_history, "load_history", side_effect=history_loader),
            patch.object(keyword, "get_score", side_effect=refusal_score),
            patch.object(divergence, "get_score", side_effect=kl_score),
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
            patch.object(main.questionary, "path", return_value=Mock()),
            patch.object(main.questionary, "text", return_value=Mock()),
            patch.object(main.transformers, "set_seed"),
            patch.object(main.torch, "set_grad_enabled"),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
            patch.dict(os.environ, {"HERETIC_ARA_MODE": "refine"}),
        ):
            main.run()
        self.assertEqual(menu, [])
        evaluator.get_scores.assert_not_called()

    def test_preset_default_source_and_separate_checkpoint(self) -> None:
        with (
            patch.dict(os.environ, {"HERETIC_CONFIG_FILE": str(CONFIG)}),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
        ):
            preset = Settings()
        self.assertEqual(preset.ara_refine_parents, (50, 81, 100))
        self.assertEqual(preset.n_trials, 100)
        self.assertEqual(preset.n_startup_trials, 0)
        self.assertIsNone(preset.seed)
        self.assertTrue(
            (preset.model_extra or {})["modifier"]["RefineARA"]["dense_row_norms"]
        )
        self.assertEqual(preset.study_checkpoint_dir, "checkpoints/ara-refine")
        self.assertEqual(self.journal().name, "example--model--ara-refine.jsonl")
        ordinary = InitOnlySettings.model_validate({"model": self.model})
        self.assertEqual(
            main._refine_source_path(preset, str(self.journal())),
            Path(main._study_checkpoint_file(ordinary)).resolve(),
        )
        self.assertEqual(
            self.settings("--ara-refine-parents", "[81,50,100]").ara_refine_parents,
            (81, 50, 100),
        )

    def test_kl_gating_terminal_failures_and_export(self) -> None:
        settings = self.settings("--n-trials", "5")
        self.run_study(
            settings,
            [""],
            scores={
                0: (0.0, math.nextafter(0.1, math.inf)),
                1: (0.2, 0.1),
                2: (0.3, 0.05),
                3: (0.01, math.inf),
                4: (math.nan, 0.03),
            },
        )
        study = self.study()
        self.assertEqual(self.kl_called, list(range(5)))
        self.assertEqual(self.keyword_called, [1, 2, 4])
        self.assertEqual(
            [t.state for t in study.trials],
            [
                TrialState.PRUNED,
                TrialState.COMPLETE,
                TrialState.COMPLETE,
                TrialState.FAIL,
                TrialState.FAIL,
            ],
        )
        rejected = study.trials[0]
        self.assertIsNone(rejected.values)
        self.assertNotIn("scores", rejected.user_attrs)
        self.assertEqual(
            rejected.user_attrs["refine_rejected_kl"], math.nextafter(0.1, math.inf)
        )
        self.assertGreater(rejected.constraints["kl"], 0)
        self.assertEqual(study.trials[1].constraints, {"kl": 0})
        self.assertEqual(study.trials[1].values, [0.2, 0.1])
        self.assertEqual({t.number for t in study.best_trials}, {1, 2})
        self.assertTrue(study.user_attrs["finished"])
        before = self.journal().read_bytes()
        for strategy in ("adapter", "merge"):
            target = self.work / strategy
            self.run_study(
                self.settings(
                    "--trial-index",
                    "0",
                    "--model-action",
                    "save",
                    "--export-strategy",
                    strategy,
                    "--save-directory",
                    str(target),
                ),
                [],
            )
            self.assertEqual(self.edits[-1].to_dict(), study.trials[1].params)
        self.model_instance.model.save_pretrained.assert_called_once()
        self.model_instance.get_merged_model.return_value.save_pretrained.assert_called_once()
        with self.assertRaisesRegex(ValueError, "KL-eligible Pareto front"):
            self.run_study(self.settings("--trial-index", "2"), [])
        with self.assertRaisesRegex(ValueError, "refinement scores"):
            self.run_study(self.settings(), [rejected])
        self.assertEqual(self.journal().read_bytes(), before)
        self.assertEqual(
            self.source.read_bytes(), b"mocked classic journal read only\n"
        )

    def test_resume_retries_interruption_ignores_stale_and_rejects_identity_change(
        self,
    ) -> None:
        self.run_study(self.settings("--n-trials", "5"), [""], interrupt_at=1)
        first = self.study()
        initial = first.trials
        self.assertEqual(
            [t.state for t in initial], [TrialState.COMPLETE, TrialState.PRUNED]
        )
        stale = first.ask()
        stale.set_user_attr("refine_rejected_kl", 0.2)
        stale.set_constraint("kl", 0.1)
        self.run_study(self.settings(), [""])
        resumed = self.study()
        self.assertEqual(resumed.trials[:2], initial)
        self.assertEqual(resumed.trials[2].state, TrialState.RUNNING)
        terminal = terminal_trials(resumed)
        self.assertEqual(len(terminal), 5)
        self.assertEqual(
            [t.user_attrs["refine_arm"] for t in terminal],
            [arm_for_slot(i, self.history) for i in range(5)],
        )
        self.assertEqual(terminal[1].params, initial[1].params)
        before = self.journal().read_bytes()
        with self.assertRaisesRegex(ValueError, "capture_digest changed"):
            self.run_study(self.settings(), [], capture_digest="changed")
        self.assertEqual(self.journal().read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "evaluation_digest changed"):
            self.run_study(self.settings(), [], eval_prompt="changed")
        self.assertEqual(self.journal().read_bytes(), before)
        self.history = replace(self.history, digest="changed")
        with self.assertRaisesRegex(
            ValueError, "source, parents or search identity changed"
        ):
            self.run_study(self.settings(), [])
        self.assertEqual(self.journal().read_bytes(), before)

    def test_resume_after_failure_before_suggestion_completes(self) -> None:
        settings = self.settings("--n-trials", "4")
        # A reload after a merge can fail before the first parameter is sampled.
        with (
            patch.object(ARA, "suggest_parameters", side_effect=RuntimeError("reload")),
            self.assertRaisesRegex(RuntimeError, "reload"),
        ):
            self.run_study(settings, [])

        def partial(_modifier, _ctx, trial):
            trial.suggest_int("start_layer_index", 0, 8)
            raise RuntimeError("interrupted suggestion")

        with (
            patch.object(ARA, "suggest_parameters", partial),
            self.assertRaisesRegex(RuntimeError, "interrupted suggestion"),
        ):
            self.run_study(self.settings("--n-trials", "4"), [])

        previous = self.journal().read_bytes()
        self.run_study(self.settings("--n-trials", "4"), [""])
        trials = self.study().trials
        self.assertTrue(self.journal().read_bytes().startswith(previous))
        self.assertEqual(len(trials), 4)
        self.assertEqual([t.state for t in trials[:2]], [TrialState.FAIL] * 2)
        self.assertEqual([len(t.params) for t in trials[:2]], [0, 1])
        self.assertEqual(self.kl_called, [2, 3])
        self.assertEqual(
            [t.user_attrs["refine_arm"] for t in trials],
            [arm_for_slot(i, self.history) for i in range(4)],
        )
        self.assertTrue(self.study().user_attrs["finished"])

    def test_source_target_aliases_rejected_before_destination_is_opened(self) -> None:
        target = self.journal()
        target.parent.mkdir()
        settings = self.settings("--checkpoint-action", "restart")
        for alias in ("hardlink", "symlink"):
            with self.subTest(alias=alias):
                if alias == "hardlink":
                    os.link(self.source, target)
                else:
                    target.symlink_to(self.source)
                with (
                    patch.object(main, "Settings", return_value=settings),
                    patch.object(main, "quokka_mode", return_value=None),
                    patch.object(main, "require_v100"),
                    patch.object(main, "JournalFileBackend") as backend,
                    patch.object(main, "Model") as model,
                    patch.object(main, "print"),
                    patch.object(sys, "argv", ["heretic", "--model", self.model]),
                ):
                    with self.assertRaisesRegex(ValueError, "different files"):
                        main.run()
                backend.assert_not_called()
                model.assert_not_called()
                self.assertEqual(
                    self.source.read_bytes(), b"mocked classic journal read only\n"
                )
                target.unlink()

    def test_no_eligible_candidate_and_source_failure(self) -> None:
        self.run_study(
            self.settings("--n-trials", "2"), [""], scores={0: (0, 0.2), 1: (0, 0.3)}
        )
        self.assertFalse(any(choice.startswith("[Trial") for choice in self.menus[-1]))
        with self.assertRaisesRegex(RuntimeError, "No ARA refinement trial meets KL"):
            self.run_study(
                self.settings("--trial-index", "0", "--model-action", "save"), []
            )
        self.model_instance.model.save_pretrained.assert_not_called()
        self.model_instance.get_merged_model.assert_not_called()
        with (
            patch.object(main, "Settings", return_value=self.settings()),
            patch.object(main, "quokka_mode", return_value=None),
            patch.object(main, "require_v100"),
            patch.object(
                ara_history, "load_history", side_effect=ValueError("invalid source")
            ),
            patch.object(main, "JournalFileBackend") as backend,
            patch.object(main, "Model") as model,
            patch.object(main, "print"),
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
        ):
            with self.assertRaisesRegex(ValueError, "invalid source"):
                main.run()
        backend.assert_not_called()
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
