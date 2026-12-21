# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import StudyDirection
from optuna.trial import TrialState

from heretic import ara_search, main, quokka_kernels
from heretic.config import InitOnlySettings, Settings, SingleDatasetSpecification
from heretic.evaluator import ScorerEntry
from heretic.modifier import remaining_fixed_slots
from heretic.modifiers.ara import Parameters
from heretic.scorer import Score
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.utils import Prompt

ROOT = Path(__file__).resolve().parents[1]
MODIFIERS = {
    "fast": "heretic.modifiers.ara_accel.FastARA",
    "turbo": "heretic.modifiers.ara_accel.TurboARA",
}


def candidate(index: int) -> Parameters:
    return Parameters(0, 1, index + 1.0, 0.1, 0.5, 1)


class AraCliTests(unittest.TestCase):
    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.checkpoint_dir = temporary.name
        self.model = "example/model"

    def settings(self, mode: str, *args: str) -> Settings:
        with (
            patch.dict(
                os.environ,
                {"HERETIC_CONFIG_FILE": str(ROOT / f"config.ara-{mode}.toml")},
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

    def study(self, mode: str) -> optuna.Study:
        storage = JournalStorage(
            JournalFileBackend(main._study_checkpoint_file(self.settings(mode)))
        )
        return optuna.load_study(study_name="heretic", storage=storage)

    def test_preset_settings_match_full_ara_defaults(self) -> None:
        baseline = InitOnlySettings.model_validate({"model": self.model})
        for mode, plugin in MODIFIERS.items():
            with (
                self.subTest(mode=mode),
                patch.dict(
                    os.environ,
                    {"HERETIC_CONFIG_FILE": str(ROOT / f"config.ara-{mode}.toml")},
                ),
                patch.object(sys, "argv", ["heretic", "--model", self.model]),
            ):
                settings = Settings()
                self.assertEqual(settings.modifiers[0].plugin, plugin)
                self.assertEqual(
                    settings.study_checkpoint_dir, f"checkpoints/ara-{mode}"
                )
                self.assertEqual(settings.scorers, baseline.scorers)
                self.assertEqual(settings.n_trials, baseline.n_trials)
                self.assertEqual(settings.n_startup_trials, baseline.n_startup_trials)
                self.assertEqual(
                    settings.max_response_length, baseline.max_response_length
                )
                self.assertEqual(settings.seed, 0)
                self.assertIsNone(settings.export_strategy)
                self.assertIsNone(settings.model_action)
                raw = (settings.model_extra or {})["modifier"][
                    plugin.rsplit(".", 1)[-1]
                ]
                self.assertEqual(raw["lora_rank"], 50)
                self.assertEqual(raw["n_optimization_steps"], 5)
                self.assertEqual(raw["max_iter"], 20)
                self.assertTrue(raw["preserve_row_magnitudes"])
                self.assertFalse(raw["dense_row_norms"])

    def test_checkpoints_are_isolated_even_in_a_shared_directory(self) -> None:
        ordinary = InitOnlySettings.model_validate(
            {"model": self.model, "study_checkpoint_dir": self.checkpoint_dir}
        )
        spar = ordinary.model_copy(
            update={
                "modifiers": self.settings("fast").modifiers,
            }
        )
        spar.modifiers[0].plugin = main._SPAR_PLUGIN
        profiles = {
            "": ordinary,
            "--sparbliteration": spar,
            "--ara-fast": self.settings("fast"),
            "--ara-turbo": self.settings("turbo"),
        }
        for suffix, profile in profiles.items():
            path = Path(main._study_checkpoint_file(profile))
            self.assertEqual(path.parent, Path(self.checkpoint_dir))
            self.assertEqual(path.name, f"example--model{suffix}.jsonl")
            main._validate_checkpoint_identity(profile.model_dump_json(), profile)
            if suffix:
                with self.assertRaisesRegex(ValueError, "no recorded settings"):
                    main._validate_checkpoint_identity(None, profile)
            for other in profiles.values():
                if other is not profile:
                    with self.assertRaisesRegex(
                        ValueError, "another model or modifier"
                    ):
                        main._validate_checkpoint_identity(
                            other.model_dump_json(), profile
                        )
        wrong_model = profiles["--ara-fast"].model_copy(update={"model": "other/model"})
        with self.assertRaisesRegex(ValueError, "another model or modifier"):
            main._validate_checkpoint_identity(
                wrong_model.model_dump_json(), profiles["--ara-fast"]
            )

    def test_marker_conflicts_rejected_before_checkpoint_or_model(self) -> None:
        for mode, requested, profile, spar in (
            ("fast", "turbo", None, ""),
            ("turbo", "fast", None, ""),
            ("fast", "fast", "benchmark", ""),
            ("turbo", "turbo", "benchmark-long", ""),
            ("fast", "fast", None, "1"),
        ):
            with (
                self.subTest(
                    mode=mode, requested=requested, profile=profile, spar=spar
                ),
                patch.object(main, "Settings", return_value=self.settings(mode)),
                patch.object(main, "quokka_mode", return_value=profile),
                patch.object(main, "JournalFileBackend") as journal,
                patch.object(main, "Model") as model,
                patch.object(main, "require_v100") as guard,
                patch.object(main, "print"),
                patch.object(sys, "argv", ["heretic", "--model", self.model]),
                patch.dict(
                    os.environ,
                    {"HERETIC_ARA_MODE": requested, "HERETIC_SPAR_MODE": spar},
                ),
                self.assertRaisesRegex(RuntimeError, "requires"),
            ):
                main.run()
            journal.assert_not_called()
            model.assert_not_called()
            guard.assert_not_called()

    def test_batch_probes_and_tail_cost(self) -> None:
        self.assertEqual(main._batch_probes(63, False), [1, 2, 4, 8, 16, 32])
        self.assertEqual(main._batch_probes(34, True), [1, 2, 4, 8, 16, 32, 34])
        self.assertEqual(
            main._batch_probes(50, True), [1, 2, 4, 8, 16, 20, 32, 34, 40, 50]
        )
        self.assertEqual(
            main._batch_probes(128, True),
            [1, 2, 4, 8, 16, 20, 32, 34, 36, 40, 50, 64, 100],
        )
        self.assertEqual(main._best_ara_batch({1: 1.0, 4: 2.0, 32: 7.0, 34: 8.0}), 32)
        self.assertEqual(main._best_ara_batch({1: 1.0, 4: 4.0, 32: 10.0, 50: 16.0}), 50)
        self.assertEqual(main._best_ara_batch({1: 1.0, 32: 0.1, 50: 16.0}), 50)

    def test_batch_auto_uses_accelerated_probes_only_for_accelerated_modes(
        self,
    ) -> None:
        for mode in ("ordinary", "fast", "turbo"):
            settings = InitOnlySettings.model_validate(
                {
                    "model": self.model,
                    "study_checkpoint_dir": self.checkpoint_dir,
                    "response_prefix": "",
                    "batch_size": 0,
                    "max_batch_size": 50,
                    "evaluate_model": "example/evaluation",
                }
            )
            accelerated = mode != "ordinary"
            if accelerated:
                settings.modifiers = self.settings(mode).modifiers
            model = Mock()
            model.get_responses.side_effect = lambda prompts: (
                ["response"] * len(prompts)
            )
            model.tokenizer.encode.return_value = [1]
            evaluator = Mock()
            evaluator.get_scores.return_value = []
            with (
                self.subTest(mode=mode),
                patch.object(main, "Settings", return_value=settings),
                patch.object(main, "quokka_mode", return_value=None),
                patch.object(main, "require_v100"),
                patch.object(main, "Model", return_value=model),
                patch.object(main, "Evaluator", return_value=evaluator),
                patch.object(main, "load_prompts", return_value=[Mock()]),
                patch.object(main, "get_accelerator_info", return_value="CPU"),
                patch.object(main, "print"),
                patch.object(main, "print_memory_usage"),
                patch.object(main.transformers, "set_seed"),
                patch.object(main.torch, "set_grad_enabled"),
                patch.object(
                    main, "_best_ara_batch", wraps=main._best_ara_batch
                ) as best,
                patch.object(sys, "argv", ["heretic", "--model", self.model]),
                patch.dict(
                    os.environ, {"HERETIC_ARA_MODE": mode if accelerated else ""}
                ),
            ):
                main.run()
            actual = [len(call.args[0]) for call in model.get_responses.call_args_list]
            probes = main._batch_probes(50, accelerated)
            self.assertEqual(actual, [size for size in probes for _ in range(2)])
            self.assertIn(settings.batch_size, probes)
            if accelerated:
                best.assert_called_once()
            else:
                best.assert_not_called()

    def run_study(
        self,
        settings: Settings,
        *,
        menu: list[str],
        seen: list[Parameters],
        interrupt_at: int | None = None,
        fail_at: int | None = None,
        evaluations: list[float | FloatingPointError] | None = None,
        digest: str = "capture-sha",
        finalists: list[Parameters] | None = None,
        score_paths: tuple[Path, Path] | None = None,
        model: Mock | None = None,
    ) -> tuple[list[list[str]], Mock, Mock, Mock]:
        mode = main._ara_mode(settings)
        assert mode is not None
        modifier = Mock()
        modifier.max_trials = None
        modifier.capture_prompt_digest = digest
        modifier.settings.profile = True
        modifier.suggest_parameters.side_effect = lambda _ctx, trial: Parameters(
            0,
            1,
            trial.suggest_float("preserve_good_behavior_weight", 0.1, 10.0),
            0.1,
            0.5,
            1,
        )
        modifier.render_trial_parameters.side_effect = lambda trial: {
            key: str(value) for key, value in trial.user_attrs["parameters"].items()
        }

        def modify(_ctx, parameters):
            current = len(seen)
            seen.append(parameters)
            if current == interrupt_at:
                raise KeyboardInterrupt
            if current == fail_at:
                raise FloatingPointError("nonfinite edit")

        modifier.modify_model.side_effect = modify
        entry = SimpleNamespace(
            modifier=modifier, name=f"ARA-{mode}", config=settings.modifiers[0]
        )
        evaluator = Mock()
        if score_paths is None:
            keyword = KeywordRate(settings, KeywordSettings())
            kl = KLDivergence(settings, KLSettings())
            keyword.prompts = [Prompt("system", "keyword")]
            kl.prompts = [Prompt("system", "KL")]
        else:
            keyword_spec = SingleDatasetSpecification(dataset=str(score_paths[0]))
            kl_spec = SingleDatasetSpecification(dataset=str(score_paths[1]))
            keyword = KeywordRate(settings, KeywordSettings(prompts=keyword_spec))
            kl = KLDivergence(settings, KLSettings(prompts=kl_spec))
            keyword.prompts = main.load_prompts(settings, keyword_spec)
            kl.prompts = main.load_prompts(settings, kl_spec)
        evaluator._scorer_entries = [
            ScorerEntry(keyword, "KeywordRate", settings.scorers[0]),
            ScorerEntry(kl, "KLDivergence", settings.scorers[1]),
        ]
        evaluator.get_objective_names.return_value = ["KeywordRate", "KLDivergence"]
        evaluator.get_objective_directions.return_value = [StudyDirection.MINIMIZE] * 2
        values = iter(evaluations) if evaluations is not None else None

        def scores():
            value = next(values) if values is not None else 0.5
            if isinstance(value, FloatingPointError):
                raise value
            return [
                ("KeywordRate", Score(value, str(value), str(value))),
                ("KLDivergence", Score(1.0, "1.0", "1.0")),
            ]

        evaluator.get_scores.side_effect = scores
        evaluator.get_objective_values.side_effect = lambda scores: tuple(
            score.value for _, score in scores
        )
        evaluator.get_paired_score_records.side_effect = lambda scores: [
            {
                "name": name,
                "score": {
                    "value": score.value,
                    "rich_display": score.rich_display,
                    "md_display": score.md_display,
                },
            }
            for name, score in scores
        ]
        menus: list[list[str]] = []
        if model is None:
            model = Mock(dtype=torch.float32)
            model._fast_quokka.return_value = False

        def select(message, *, choices, **kwargs):
            if message == "Which trial do you want to use?":
                menus.append([choice.title for choice in choices])
                return Mock(ask=Mock(return_value=menu.pop(0)))
            return Mock()

        with (
            patch.object(main, "Settings", wraps=Settings, return_value=settings),
            patch.object(main, "quokka_mode", return_value=None),
            patch.object(main, "require_v100"),
            patch.object(main, "Model", return_value=model),
            patch.object(main, "Evaluator", return_value=evaluator),
            patch.object(main, "load_and_init_modifiers", return_value=[entry]),
            patch.object(main, "get_accelerator_info", return_value="CPU"),
            patch.object(main, "print"),
            patch.object(main, "print_memory_usage"),
            patch.object(main, "empty_cache"),
            patch.object(main.questionary, "select", side_effect=select),
            patch.object(main.questionary, "text", return_value=Mock()),
            patch.object(main.transformers, "set_seed") as set_seed,
            patch.object(main.torch, "set_grad_enabled"),
            patch.object(main, "TPESampler", wraps=main.TPESampler) as sampler,
            patch.object(
                ara_search, "select_finalists", return_value=finalists
            ) as screen,
            patch.object(sys, "argv", ["heretic", "--model", self.model]),
            patch.dict(os.environ, {"HERETIC_ARA_MODE": mode}),
        ):
            main.run()
        self.assertEqual(menu, [])
        if mode == "fast":
            screen.assert_not_called()
        return menus, sampler, set_seed, screen

    def test_fast_resume_counts_terminal_trials_and_advances_sampler(self) -> None:
        seen: list[Parameters] = []
        settings = self.settings(
            "fast", "--n-trials", "4", "--seed", "42", "--n-startup-trials", "3"
        )
        _, sampler, _, _ = self.run_study(
            settings, menu=[""], seen=seen, interrupt_at=1
        )
        self.assertEqual(sampler.call_args.kwargs["seed"], 42)
        self.assertEqual(sampler.call_args.kwargs["n_startup_trials"], 3)
        interrupted = self.study("fast")
        self.assertFalse(interrupted.user_attrs["finished"])
        self.assertEqual(
            [trial.state for trial in interrupted.trials],
            [TrialState.COMPLETE, TrialState.PRUNED],
        )
        interrupted.ask()  # stale RUNNING attempt must not consume budget
        _, sampler, set_seed, _ = self.run_study(
            self.settings("fast", "--seed", "99"), menu=[""], seen=seen
        )
        self.assertEqual(sampler.call_args.kwargs["seed"], 45)
        self.assertEqual(sampler.call_args.kwargs["n_startup_trials"], 3)
        self.assertEqual(set_seed.call_args.args, (42,))
        resumed = self.study("fast")
        self.assertEqual(len(seen), 5)
        self.assertEqual(len({p.preserve_good_behavior_weight for p in seen}), 5)
        self.assertTrue(resumed.user_attrs["finished"])
        self.assertEqual(len(resumed.get_trials(states=(TrialState.COMPLETE,))), 4)
        self.assertEqual(
            [t.user_attrs["index"] for t in resumed.trials if "index" in t.user_attrs],
            [1, 2, 4, 5, 6],
        )
        self.assertEqual(json.loads(resumed.user_attrs["settings"])["n_trials"], 4)
        self.run_study(self.settings("fast"), menu=[""], seen=seen)
        self.assertEqual(len(seen), 5)

    def test_fast_capture_change_rejects_resume_without_writing(self) -> None:
        settings = self.settings("fast", "--n-trials", "1")
        seen: list[Parameters] = []
        self.run_study(settings, menu=[""], seen=seen)
        journal = Path(main._study_checkpoint_file(settings))
        original = journal.read_bytes()
        with self.assertRaisesRegex(ValueError, "capture prompts changed"):
            self.run_study(settings, menu=[], seen=seen, digest="changed")
        self.assertEqual(journal.read_bytes(), original)
        self.assertEqual(len(seen), 1)

    def test_fast_evaluation_file_changes_reject_resume_before_export(self) -> None:
        settings = self.settings("fast", "--n-trials", "1")
        keyword = Path(self.checkpoint_dir) / "keyword.txt"
        kl = Path(self.checkpoint_dir) / "kl.txt"
        files = (keyword, kl)
        keyword_text = "private prompt A\nprivate prompt B\n"
        kl_text = "private prompt C\n"
        keyword.write_text(keyword_text)
        kl.write_text(kl_text)
        seen: list[Parameters] = []
        self.run_study(settings, menu=[""], seen=seen, score_paths=files)
        journal = Path(main._study_checkpoint_file(settings))
        original = journal.read_bytes()
        self.assertNotIn(b"private prompt", original)
        for keyword_changed, kl_changed in (
            ("changed\nprivate prompt B\n", kl_text),
            (keyword_text, "changed\n"),
            ("private prompt B\nprivate prompt A\n", kl_text),
            ("private prompt A\n", "private prompt B\nprivate prompt C\n"),
        ):
            keyword.write_text(keyword_changed)
            kl.write_text(kl_changed)
            with self.assertRaisesRegex(ValueError, "evaluation prompts"):
                self.run_study(
                    self.settings(
                        "fast", "--trial-index", "0", "--model-action", "save"
                    ),
                    menu=[],
                    seen=seen,
                    score_paths=files,
                )
            self.assertEqual(journal.read_bytes(), original)
            self.assertEqual(len(seen), 1)
        keyword.write_text(keyword_text)
        kl.write_text(kl_text)
        self.run_study(settings, menu=[""], seen=seen, score_paths=files)
        self.assertEqual(len(seen), 1)

    def test_decode_profile_changes_reject_both_completed_studies_before_export(
        self,
    ) -> None:
        model = Mock(dtype=torch.float16)
        model._fast_quokka.return_value = True
        model.model = SimpleNamespace(
            config=SimpleNamespace(model_type="quokka"), training=False
        )
        binary = Path(self.checkpoint_dir) / "fake-decode.so"
        for mode in MODIFIERS:
            with (
                self.subTest(mode=mode),
                patch.dict(os.environ, HERETIC_QUOKKA_FAST_DECODE="1"),
                patch.object(quokka_kernels, "_LIBRARY", binary),
                patch.object(
                    quokka_kernels,
                    "_sm70_devices",
                    return_value={torch.device("cuda:0")},
                ),
                patch.object(
                    quokka_kernels, "_load_library", return_value=Mock()
                ) as load,
            ):
                model.dtype = torch.float16
                binary.write_bytes(b"version 1")
                settings = self.settings(mode, "--n-trials", "1")
                seen: list[Parameters] = []
                finalists = [candidate(0)] if mode == "turbo" else None
                self.run_study(
                    settings, menu=[""], seen=seen, finalists=finalists, model=model
                )
                journal = Path(main._study_checkpoint_file(settings))
                original = journal.read_bytes()
                self.assertIn(b"library_sha256", original)

                def reject() -> None:
                    with self.assertRaisesRegex(ValueError, "decode profile changed"):
                        self.run_study(
                            settings,
                            menu=[],
                            seen=seen,
                            finalists=finalists,
                            model=model,
                        )
                    self.assertEqual(journal.read_bytes(), original)
                    self.assertEqual(len(seen), 1)

                with patch.dict(os.environ, HERETIC_QUOKKA_FAST_DECODE="0"):
                    load.reset_mock()
                    reject()
                    load.assert_not_called()
                load.side_effect = OSError("missing")
                reject()
                load.side_effect = None
                binary.write_bytes(b"version 2")
                reject()
                binary.write_bytes(b"version 1")
                model.dtype = torch.float32
                reject()
                model.dtype = torch.float16
                self.run_study(
                    settings, menu=[""], seen=seen, finalists=finalists, model=model
                )
                self.assertEqual(len(seen), 1)

    def test_fast_failures_count_but_are_excluded_from_export(self) -> None:
        seen: list[Parameters] = []
        menus, _, _, _ = self.run_study(
            self.settings("fast", "--n-trials", "6"),
            menu=[""],
            seen=seen,
            fail_at=0,
            evaluations=[
                FloatingPointError("bad evaluation"),
                float("inf"),
                -float("inf"),
                float("nan"),
                0.3,
            ],
        )
        study = self.study("fast")
        self.assertTrue(study.user_attrs["finished"])
        self.assertEqual(len(seen), 6)
        self.assertEqual(
            [t.state for t in study.trials],
            [TrialState.FAIL] * 5 + [TrialState.COMPLETE],
        )
        self.assertIn("ara_invalid", study.trials[0].user_attrs)
        self.assertIn("ara_invalid", study.trials[1].user_attrs)
        self.assertTrue(
            all("scores" not in trial.user_attrs for trial in study.trials[:5])
        )
        self.assertEqual(study.best_trials[0].values, [0.3, 1.0])
        self.assertEqual(sum("[Trial" in label for label in menus[0]), 1)

    def test_turbo_full_finalists_resume_without_extra_trials(self) -> None:
        seen: list[Parameters] = []
        finalists = [candidate(i) for i in range(3)]
        settings = self.settings("turbo", "--n-trials", "31")
        menus, _, _, screen = self.run_study(
            settings,
            menu=[""],
            seen=seen,
            finalists=finalists,
            interrupt_at=1,
            evaluations=[0.6],
        )
        self.assertNotIn("Run additional trials", menus[0])
        self.assertEqual(screen.call_args.kwargs["n_candidates"], 31)
        self.assertEqual(seen, finalists[:2])
        interrupted = self.study("turbo")
        self.assertFalse(interrupted.user_attrs["finished"])
        self.assertEqual(
            [trial.state for trial in interrupted.trials],
            [TrialState.COMPLETE, TrialState.PRUNED],
        )
        stale = interrupted.ask()
        stale.set_user_attr("fixed_schedule_index", 1)
        interrupted.ask()
        menus, _, _, screen = self.run_study(
            self.settings("turbo"),
            menu=[""],
            seen=seen,
            finalists=finalists,
            evaluations=[0.4, 0.2],
        )
        self.assertNotIn("Run additional trials", menus[0])
        self.assertEqual(screen.call_args.kwargs["n_candidates"], 31)
        self.assertEqual(seen, [finalists[0], finalists[1], finalists[1], finalists[2]])
        study = self.study("turbo")
        self.assertEqual(remaining_fixed_slots(study.trials, 3), [])
        self.assertTrue(study.user_attrs["finished"])
        self.assertEqual(json.loads(study.user_attrs["settings"])["n_trials"], 31)
        completed = study.get_trials(states=(TrialState.COMPLETE,))
        self.assertEqual(
            [t.user_attrs["parameters"] for t in completed],
            [p.to_dict() for p in finalists],
        )
        self.assertEqual(
            [t.user_attrs["scores"][0]["score"]["value"] for t in completed],
            [0.6, 0.4, 0.2],
        )
        self.assertTrue(all("ara_seconds" in t.user_attrs for t in completed))
        self.assertTrue(
            all(
                "scores" not in t.user_attrs
                for t in study.get_trials(
                    states=(TrialState.RUNNING, TrialState.PRUNED)
                )
            )
        )
        self.run_study(
            self.settings("turbo"), menu=[""], seen=seen, finalists=finalists
        )
        self.assertEqual(len(seen), 4)
        self.assertEqual(len(self.study("turbo").trials), 6)

    def test_turbo_changed_finalist_schedule_rejects_resume(self) -> None:
        settings = self.settings("turbo", "--n-trials", "15")
        seen: list[Parameters] = []
        finalists = [candidate(i) for i in range(2)]
        self.run_study(settings, menu=[""], seen=seen, finalists=finalists)
        journal = Path(main._study_checkpoint_file(settings))
        original = journal.read_bytes()
        with self.assertRaisesRegex(
            ValueError, "signature changed.*fresh study_checkpoint_dir"
        ):
            self.run_study(settings, menu=[], seen=seen, finalists=finalists[::-1])
        self.assertEqual(journal.read_bytes(), original)
        self.assertEqual(seen, finalists)


if __name__ == "__main__":
    unittest.main()
