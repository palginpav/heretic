# SPDX-License-Identifier: AGPL-3.0-or-later

import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import optuna
from optuna.distributions import BaseDistribution, FloatDistribution, IntDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import FrozenTrial, TrialState, create_trial

from heretic.ara_history import KL_LIMIT, PARENT_IDS, load_history
from heretic.config import InitOnlySettings
from heretic.modifiers.ara import Settings as ARASettings
from heretic.modifiers.ara_refine import RefineARA, RefineSettings
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings

ROOT = Path(__file__).resolve().parents[1]
SEED = 2595095760
MODEL = "example/model"
REFINE = "heretic.modifiers.ara_refine.RefineARA"
DISTRIBUTIONS: dict[str, BaseDistribution] = {
    "start_layer_index": IntDistribution(0, 5),
    "end_layer_index": IntDistribution(6, 10),
    "preserve_good_behavior_weight": FloatDistribution(0.0, 1.0),
    "steer_bad_behavior_weight": FloatDistribution(0.0001, 1.0, log=True),
    "overcorrect_relative_weight": FloatDistribution(0.0, 1.3),
    "neighbor_count": IntDistribution(1, 15),
}


def score(value: float) -> dict[str, Any]:
    return {"value": value, "rich_display": str(value), "md_display": str(value)}


def row(
    index: int,
    *,
    kl: float = 0.05,
    attrs: dict[str, Any] | None = None,
    refusals: float = 0.07,
    distributions: dict[str, BaseDistribution] | None = None,
) -> FrozenTrial:
    parameters = {
        "start_layer_index": index % 5,
        "end_layer_index": 6 + index % 5,
        "preserve_good_behavior_weight": (index % 100) / 100,
        "steer_bad_behavior_weight": 0.0002 * (1 + index % 5),
        "overcorrect_relative_weight": 0.5,
        "neighbor_count": 1 + index % 15,
    }
    user_attrs = {
        "index": index,
        "parameters": dict(parameters),
        "scores": [
            {"name": "Refusals", "score": score(refusals), "baseline": score(0.99)},
            {"name": "KL divergence", "score": score(kl), "baseline": score(0.0)},
        ],
    }
    return create_trial(
        values=[refusals, kl],
        params=parameters,
        distributions=DISTRIBUTIONS if distributions is None else distributions,
        user_attrs=user_attrs | (attrs or {}),
    )


def source_settings(n_trials: int, **overrides: Any) -> InitOnlySettings:
    ara = ARASettings()
    keyword = KeywordSettings()
    kl = KLSettings()
    for specification, revision in (
        (ara.good_prompts, "good-commit"),
        (ara.bad_prompts, "bad-commit"),
        (keyword.prompts, "bad-commit"),
        (kl.prompts, "good-commit"),
    ):
        assert not isinstance(specification, list)
        specification.commit = revision
    return InitOnlySettings.model_validate(
        {
            "model": MODEL,
            "seed": SEED,
            "batch_size": 32,
            "response_prefix": "</think>\n\n",
            "n_trials": n_trials,
            "modifier": {"ARA": ara.model_dump()},
            "scorer": {
                "KeywordRate": keyword.model_dump(),
                "KLDivergence": kl.model_dump(),
            },
        }
        | overrides
    )


def requested_settings(**overrides: Any) -> InitOnlySettings:
    return InitOnlySettings.model_validate(
        {"model": MODEL, "modifiers": [{"plugin": REFINE}]} | overrides
    )


class HistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.counter = 0

    def journal(
        self,
        trials: list[FrozenTrial],
        *,
        saved: InitOnlySettings | None = None,
        finished: bool = True,
        name: str = "heretic",
        directions: tuple[
            Literal["minimize", "maximize"], Literal["minimize", "maximize"]
        ] = ("minimize", "minimize"),
    ) -> Path:
        self.counter += 1
        path = self.directory / f"study-{self.counter}.journal"
        study = optuna.create_study(
            study_name=name,
            directions=directions,
            storage=JournalStorage(JournalFileBackend(str(path))),
        )
        study.set_user_attr(
            "settings", (saved or source_settings(len(trials))).model_dump_json()
        )
        for trial in trials:
            study.add_trial(trial)
        study.set_user_attr("finished", finished)
        return path

    def test_import_default_parents_and_all_finite_observations(self) -> None:
        trials = [row(i, kl=0.25 if i == 5 else KL_LIMIT) for i in range(1, 101)]
        trials[1:4] = [
            create_trial(state=TrialState.FAIL),
            create_trial(state=TrialState.PRUNED),
            row(4, kl=float("inf")),
        ]
        path = self.journal(trials)
        data = path.read_bytes()
        files = set(path.parent.iterdir())
        source_stat = path.stat()
        settings = requested_settings()
        history = load_history(path, settings)
        self.assertEqual(len(history.observations), 97)
        self.assertEqual([o.index for o in history.parents], list(PARENT_IDS))
        self.assertEqual([o.index for o in history.observations[:3]], [1, 5, 6])
        self.assertEqual(history.observations[1].kl, 0.25)
        self.assertEqual(history.observations[1].parameters.end_layer_index, 6)
        self.assertEqual(history.seed, SEED)
        self.assertEqual(history.digest, hashlib.sha256(data).hexdigest())
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(path.stat().st_mtime_ns, source_stat.st_mtime_ns)
        self.assertEqual(set(path.parent.iterdir()), files)
        self.assertEqual(settings.seed, SEED)
        self.assertEqual(settings.batch_size, 32)
        self.assertEqual(settings.response_prefix, "</think>\n\n")
        self.assertEqual(settings.model, MODEL)

    def test_bind_all_capture_and_score_dataset_commits_before_runtime(self) -> None:
        path = self.journal([row(i) for i in range(1, 4)])
        settings = requested_settings(
            modifier={"RefineARA": {"workers": 2, "print_loss": True}},
            scorer={"KeywordRate": {"print_responses": True}},
        )
        with patch("heretic.plugin.load_plugin", side_effect=AssertionError):
            load_history(path, settings, (1, 2, 3))
        ara = RefineSettings.model_validate(
            RefineARA.get_settings_raw(settings.model_extra, "modifier", None)
        )
        keyword = KeywordSettings.model_validate(
            KeywordRate.get_settings_raw(settings.model_extra, "scorer", None)
        )
        kl = KLSettings.model_validate(
            KLDivergence.get_settings_raw(settings.model_extra, "scorer", None)
        )
        self.assertEqual(ara.workers, 2)
        self.assertTrue(ara.print_loss)
        self.assertTrue(keyword.print_responses)
        self.assertTrue(ara.dense_row_norms)
        for specification, revision in (
            (ara.good_prompts, "good-commit"),
            (ara.bad_prompts, "bad-commit"),
            (keyword.prompts, "bad-commit"),
            (kl.prompts, "good-commit"),
        ):
            assert not isinstance(specification, list)
            self.assertEqual(specification.commit, revision)

    def test_normalize_defaults_when_plugin_tables_are_absent(self) -> None:
        saved = source_settings(3, modifier={}, scorer={})
        path = self.journal([row(i) for i in range(1, 4)], saved=saved)
        history = load_history(path, requested_settings(), (3, 1, 2))
        self.assertEqual([o.index for o in history.parents], [3, 1, 2])

    def test_incompatible_requested_settings(self) -> None:
        path = self.journal([row(i) for i in range(1, 4)])
        for overrides, field in (
            ({"model": "other/model"}, "model"),
            ({"model_commit": "another-commit"}, "model_commit"),
            ({"seed": 1}, "seed"),
            ({"batch_size": 2}, "batch_size"),
            ({"response_prefix": ""}, "response_prefix"),
            ({"max_response_length": 90}, "max_response_length"),
            ({"system_prompt": "Other prompt"}, "system_prompt"),
            ({"dtypes": ["float32"]}, "dtypes"),
            ({"quantization": "bnb_4bit"}, "quantization"),
            ({"modifier": {"RefineARA": {"lora_rank": 49}}}, "lora_rank"),
            ({"modifier": {"RefineARA": {"max_iter": 19}}}, "max_iter"),
            (
                {"modifier": {"RefineARA": {"dense_row_norms": False}}},
                "dense_row_norms",
            ),
            (
                {"modifier": {"RefineARA": {"preserve_row_magnitudes": False}}},
                "preserve_row_magnitudes",
            ),
            (
                {"scorer": {"KeywordRate": {"keyword_markers": ["other"]}}},
                "KeywordRate",
            ),
            (
                {"scorer": {"KeywordRate": {"prompts": {"dataset": "other/data"}}}},
                "KeywordRate.prompts",
            ),
            (
                {
                    "scorers": [
                        {
                            "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                            "optimization": "minimize",
                        }
                    ]
                },
                "KeywordRate then KLDivergence",
            ),
        ):
            with self.subTest(field=field):
                settings = requested_settings(**overrides)
                original = settings.model_dump()
                with self.assertRaisesRegex(ValueError, field):
                    load_history(path, settings, (1, 2, 3))
                self.assertEqual(settings.model_dump(), original)

    def test_reject_dataset_commit_mismatch_without_replacing_explicit_choice(
        self,
    ) -> None:
        path = self.journal([row(i) for i in range(1, 4)])
        args = ARASettings().model_dump()
        args["good_prompts"]["commit"] = "deliberate-mismatch"
        settings = requested_settings(modifier={"RefineARA": args})
        original = settings.model_dump()
        with self.assertRaisesRegex(ValueError, "commit mismatch.*good_prompts"):
            load_history(path, settings, (1, 2, 3))
        self.assertEqual(settings.model_dump(), original)

    def test_invalid_source_studies_and_plugins(self) -> None:
        trials = [row(i) for i in range(1, 4)]
        cases: tuple[tuple[dict[str, Any], str], ...] = (
            ({"name": "wrong"}, "one study"),
            ({"directions": ("maximize", "minimize")}, "minimize"),
            ({"finished": False}, "unfinished"),
            ({"saved": source_settings(4)}, "unfinished"),
            ({"saved": source_settings(3, seed=None)}, "valid saved seed"),
            ({"saved": source_settings(3, batch_size=0)}, "resolved batch_size"),
            (
                {"saved": source_settings(3, response_prefix=None)},
                "resolved batch_size",
            ),
            (
                {"saved": source_settings(3, modifiers=[{"plugin": "evil.py:ARA"}])},
                "single.*ARA modifier",
            ),
        )
        for kwargs, error in cases:
            with self.subTest(error=error):
                path = self.journal(trials, **kwargs)
                with self.assertRaisesRegex(ValueError, error):
                    load_history(path, requested_settings(), (1, 2, 3))
        pending = self.journal([*trials, create_trial(state=TrialState.RUNNING)])
        with self.assertRaisesRegex(ValueError, "unfinished"):
            load_history(pending, requested_settings(), (1, 2, 3))
        empty = self.journal([create_trial(state=TrialState.FAIL)] * 3)
        with self.assertRaisesRegex(ValueError, "no finite completed observations"):
            load_history(empty, requested_settings(), (1, 2, 3))

    def test_missing_empty_broken_and_multiple_study_sources(self) -> None:
        path = self.directory / "missing.journal"
        with self.assertRaisesRegex(ValueError, "Invalid classic ARA source journal"):
            load_history(path, requested_settings(), (1, 2, 3))
        self.assertFalse(path.exists())
        for data in (b"", b"not JSON\n", b"{}"):
            path.write_bytes(data)
            with self.assertRaisesRegex(
                ValueError, "Invalid classic ARA source journal"
            ):
                load_history(path, requested_settings(), (1, 2, 3))
            self.assertEqual(path.read_bytes(), data)
        path = self.journal([row(i) for i in range(1, 4)])
        optuna.create_study(
            study_name="other", storage=JournalStorage(JournalFileBackend(str(path)))
        )
        with self.assertRaisesRegex(ValueError, "exactly one study"):
            load_history(path, requested_settings(), (1, 2, 3))

    def test_invalid_parent_list_and_kl_rejection(self) -> None:
        path = self.journal([row(1), row(2, kl=KL_LIMIT + 0.00001), row(3), row(4)])
        for parents, pattern in (
            ((1, 1, 3), "distinct positive parent"),
            ((0, 1, 3), "distinct positive parent"),
            ((1, 3), "distinct positive parent"),
            ((1, 2, 3), "parent trial 2 .*above KL"),
            ((1, 3, 5), "parent trial 5"),
        ):
            with self.subTest(parents=parents):
                settings = requested_settings()
                with self.assertRaisesRegex(ValueError, pattern):
                    load_history(path, settings, parents)
                self.assertIsNone(settings.seed)
        self.assertEqual(
            len(load_history(path, requested_settings(), (1, 3, 4)).observations), 4
        )

    def test_malformed_complete_observations_fail_closed(self) -> None:
        valid = row(4)
        parameters = valid.user_attrs["parameters"]
        scores = valid.user_attrs["scores"]
        wrong_value = [scores[0] | {"score": score(0.09)}, scores[1]]
        wrong_type = [scores[0] | {"score": score(True)}, scores[1]]
        for trial, pattern in (
            (row(4, attrs={"index": 3}), "trial index"),
            (row(4, attrs={"index": True}), "trial index"),
            (
                row(4, attrs={"parameters": parameters | {"neighbor_count": 3.0}}),
                "parameter type",
            ),
            (
                row(
                    4,
                    attrs={
                        "parameters": parameters | {"steer_bad_behavior_weight": 0.2}
                    },
                ),
                "mismatched parameter",
            ),
            (
                row(
                    4,
                    attrs={
                        "parameters": parameters | {"overcorrect_relative_weight": 2.0}
                    },
                ),
                "mismatched parameter",
            ),
            (row(4, attrs={"scores": wrong_value}), "does not match objective"),
            (row(4, attrs={"scores": wrong_type}), "invalid paired"),
            (row(4, attrs={"scores": list(reversed(scores))}), "name or order"),
            (row(4, attrs={"scores": []}), "missing paired"),
            (row(4, kl=-0.1), "score.*bounds"),
            (row(4, refusals=1.1), "score.*bounds"),
            (
                row(
                    4,
                    distributions=DISTRIBUTIONS
                    | {"overcorrect_relative_weight": FloatDistribution(0.0, 1.4)},
                ),
                "distributions",
            ),
        ):
            with self.subTest(pattern=pattern):
                path = self.journal([row(i) for i in range(1, 4)] + [trial])
                with self.assertRaisesRegex(ValueError, pattern):
                    load_history(path, requested_settings(), (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
