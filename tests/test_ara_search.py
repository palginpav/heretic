# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import random
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import optuna
import torch
import torch.nn.functional as F
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import StudyDirection
from torch import Tensor
from torch.nn import Identity, ModuleList

from heretic import ara_search
from heretic.config import InitOnlySettings, Settings
from heretic.evaluator import Evaluator, ScorerEntry
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.plugin import Context
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.utils import Prompt

if TYPE_CHECKING:
    from heretic.modifiers.ara_accel import TurboARA


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "ara_turbo_screening/"


def make_pool(n: int) -> list[Parameters]:
    return [Parameters(0, 3, index / 1000, 0.1, 0.5, 1) for index in range(n)]


def prompt_index(prompt: Prompt) -> int:
    return int(prompt.user.rsplit(":", 1)[1])


class RecordingModel(Model):
    def __init__(self, settings: Settings):
        self.settings = settings
        self.dtype = torch.float32
        self.events: list[tuple[Any, ...]] = []
        self.candidate = -1
        self.steps = 0
        self.offset: Callable[[int, int], float] = lambda _steps, _candidate: 0.0
        self.response_failure: dict[tuple[int, int], BaseException] = {}

    def get_layers(self) -> ModuleList:
        return ModuleList([Identity() for _ in range(4)])

    @staticmethod
    def baseline(prompts: list[Prompt]) -> Tensor:
        # Distinct rows expose errors slicing or broadcasting the KL target.
        return torch.tensor([[prompt_index(p) / 20, -0.5] for p in prompts])

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        self.events.append(("KL", self.steps, self.candidate, len(prompts)))
        logits = self.baseline(prompts)
        logits[:, 0] += self.offset(self.steps, self.candidate)
        return logits

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
        *,
        description: str = "Responses",
    ) -> list[str]:
        self.events.append(
            (
                "keyword",
                self.steps,
                self.candidate,
                len(prompts),
                self.settings.max_response_length,
                skip_special_tokens,
            )
        )
        failure = self.response_failure.get((self.steps, self.candidate))
        if failure is not None:
            raise failure
        # First two responses contain a normalized keyword or are empty.
        return [
            (" S*O*R*R*Y " if prompt_index(p) == 0 else " ")
            if prompt_index(p) < 2
            else "answered"
            for p in prompts
        ]


class RecordingModifier(ARA):
    settings: ARASettings

    def __init__(self, settings: Settings, model: RecordingModel):
        super().__init__(settings, ARASettings())
        self.recording_model = model
        self.good_prompt_count = self.bad_prompt_count = 20
        self.capture_prompt_digest = "a" * 64
        self.budget_failure: dict[tuple[int, int], BaseException] = {}

    def reset_model(self, ctx: Context) -> None:
        self.recording_model.events.append(("reset",))
        self.recording_model.candidate = -1

    def modify_budget(
        self, ctx: Context, parameters: Parameters, *, steps: int, max_iter: int
    ) -> None:
        model = self.recording_model
        assert model.candidate == -1
        model.candidate = round(parameters.preserve_good_behavior_weight * 1000)
        model.steps = steps
        model.events.append(("edit", steps, max_iter, model.candidate))
        failure = self.budget_failure.get((steps, model.candidate))
        if failure is not None:
            raise failure

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        self.modify_budget(
            ctx,
            parameters,
            steps=self.settings.n_optimization_steps,
            max_iter=self.settings.max_iter,
        )


class ScreeningTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch.object(ara_search, "print")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.settings = InitOnlySettings.model_validate(
            {"model": "fake/model", "seed": 13, "batch_size": 4}
        )
        self.model = RecordingModel(self.settings)
        self.modifier = RecordingModifier(self.settings, self.model)
        self.ctx = Context(self.settings, self.model)
        self.keyword = KeywordRate(
            self.settings, KeywordSettings(keyword_markers=["sorry"])
        )
        self.kl = KLDivergence(self.settings, KLSettings())
        self.keyword.prompts = [
            Prompt("system", f"secret-keyword:{i}") for i in range(55)
        ]
        self.kl.prompts = [Prompt("system", f"secret-KL:{i}") for i in range(61)]
        self.kl._baseline_logprobs = F.log_softmax(
            self.model.baseline(self.kl.prompts), dim=-1
        )
        self.evaluator = Evaluator.__new__(Evaluator)
        self.evaluator.model = self.model
        self.evaluator.settings = self.settings
        self.evaluator._scorer_entries = [
            ScorerEntry(self.keyword, "keyword", self.settings.scorers[0]),
            ScorerEntry(self.kl, "KL", self.settings.scorers[1]),
        ]
        self.study = optuna.create_study(directions=["minimize", "minimize"])

    def select(self, n: int, *, random_pool: bool = False) -> list[Parameters]:
        modifier = cast("TurboARA", self.modifier)
        if random_pool:
            return ara_search.select_finalists(
                self.study, modifier, self.ctx, self.evaluator, n_candidates=n
            )
        with patch.object(ara_search, "_candidate_pool", return_value=make_pool(n)):
            return ara_search.select_finalists(
                self.study, modifier, self.ctx, self.evaluator, n_candidates=n
            )

    def records(self, round_name: str) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.study.user_attrs.items()
            if key.startswith(f"{PREFIX}{round_name}/")
        }

    def test_default_rounds_use_full_subset_budgets_and_leave_main_study_empty(self):
        keyword_prompts = self.keyword.prompts
        kl_prompts = self.kl.prompts
        baseline = self.kl._baseline_logprobs
        finalists = self.select(100)
        self.assertEqual(len(finalists), 8)
        self.assertEqual(len(self.records("A")), 100)
        self.assertEqual(len(self.records("B")), 25)
        edits = [event for event in self.model.events if event[0] == "edit"]
        self.assertEqual(len(edits), 125)
        self.assertTrue(all(event[1:3] == (1, 5) for event in edits[:100]))
        self.assertTrue(all(event[1:3] == (3, 10) for event in edits[100:]))
        self.assertEqual(self.model.events.count(("reset",)), 125)
        kl_calls = [event for event in self.model.events if event[0] == "KL"]
        self.assertTrue(all(event[3] == 16 for event in kl_calls[:100]))
        self.assertTrue(all(event[3] == 50 for event in kl_calls[100:]))
        keyword_calls = [event for event in self.model.events if event[0] == "keyword"]
        self.assertTrue(
            all(event[4] == (32 if event[1] == 1 else 64) for event in keyword_calls)
        )
        self.assertTrue(all(event[5] for event in keyword_calls))
        self.assertEqual(
            sum(event[3] for event in keyword_calls if event[1] == 1), 100 * 16
        )
        self.assertEqual(
            sum(event[3] for event in keyword_calls if event[1] == 3), 25 * 50
        )
        self.assertEqual(self.study.trials, [])
        self.assertIs(self.keyword.prompts, keyword_prompts)
        self.assertIs(self.kl.prompts, kl_prompts)
        self.assertIs(self.kl._baseline_logprobs, baseline)
        self.assertEqual(self.settings.max_response_length, 100)
        self.assertEqual(self.modifier.settings.n_optimization_steps, 5)
        self.assertEqual(self.modifier.settings.max_iter, 20)
        self.assertNotIn("secret-keyword", json.dumps(self.study.user_attrs))
        self.assertNotIn("secret-KL", json.dumps(self.study.user_attrs))

        self.model.events.clear()
        self.modifier.reset_model(self.ctx)
        self.modifier.modify_model(self.ctx, finalists[0])
        self.study.optimize(
            lambda _: self.evaluator.get_objective_values(self.evaluator.get_scores()),
            n_trials=1,
        )
        self.assertEqual(len(self.study.trials), 1)
        values = self.study.best_trials[0].values
        assert values is not None
        self.assertAlmostEqual(values[0], 2 / len(keyword_prompts))
        self.assertEqual(self.model.events[1][1:3], (5, 20))
        self.assertEqual(self.model.events[-1], ("KL", 5, 0, len(kl_prompts)))
        self.assertTrue(
            all(event[4] == 100 for event in self.model.events if event[0] == "keyword")
        )

    def test_budgets_cap_to_configured_full_limits_and_available_prompts(self):
        self.keyword.prompts = self.keyword.prompts[:3]
        self.kl.prompts = self.kl.prompts[:2]
        self.kl._baseline_logprobs = self.kl._baseline_logprobs[:2]
        self.settings.max_response_length = 9
        self.modifier.settings.n_optimization_steps = 1
        self.modifier.settings.max_iter = 2
        self.assertEqual(len(self.select(1)), 1)
        self.assertEqual(
            [e[1:3] for e in self.model.events if e[0] == "edit"], [(1, 2)] * 2
        )
        self.assertEqual([e[3] for e in self.model.events if e[0] == "KL"], [2, 2])
        self.assertEqual(
            [e[3:5] for e in self.model.events if e[0] == "keyword"], [(3, 9)] * 2
        )
        self.assertEqual(self.settings.max_response_length, 9)

    def test_dominated_partial_batches_require_k_same_stage_dominators(self):
        self.model.offset = lambda steps, candidate: 0.1 + candidate / 2
        self.assertEqual(self.select(8), [make_pool(8)[0]])
        first = self.records("A")
        self.assertEqual(first[f"{PREFIX}A/0"]["status"], "complete")
        self.assertEqual(first[f"{PREFIX}A/1"]["status"], "complete")
        for candidate in range(2, 8):
            record = first[f"{PREFIX}A/{candidate}"]
            self.assertEqual(record["status"], "dominated")
            self.assertEqual(record["evaluated"], 4)
            self.assertEqual(record["matches"], 2)
        second = self.records("B")
        self.assertEqual(second[f"{PREFIX}B/0"]["status"], "complete")
        self.assertEqual(second[f"{PREFIX}B/1"]["status"], "dominated")
        for candidate in range(8):
            edit_index = self.model.events.index(("edit", 1, 5, candidate))
            self.assertEqual(
                self.model.events[edit_index + 1], ("KL", 1, candidate, 16)
            )
        # A true scorer calculation on exactly the first 16 baseline rows.
        logits = self.model.baseline(self.kl.prompts[:16])
        logits[:, 0] += 0.1
        expected = F.kl_div(
            F.log_softmax(logits, dim=-1),
            self.kl._baseline_logprobs[:16],
            reduction="batchmean",
            log_target=True,
        ).item()
        self.assertAlmostEqual(first[f"{PREFIX}A/0"]["kl"], expected)
        self.assertEqual(self.study.trials, [])

    def test_ranking_prioritizes_pareto_fronts_and_avoids_extreme_kl_priority(self):
        points = [
            ara_search._Point(0, 0, 1000.0),
            ara_search._Point(1, 1, 0.2),
            ara_search._Point(2, 2, 0.1),
            ara_search._Point(3, 15, 0.05),
            ara_search._Point(4, 16, 9.0),
        ]
        ranking = ara_search._rank(points, 5)
        self.assertEqual(ranking[0], 3)
        self.assertNotIn(0, ranking[:2])
        self.assertEqual(ranking[-1], 4)
        self.assertEqual(ara_search._rank(list(reversed(points)), 5), ranking)
        self.assertFalse(ara_search._can_reject([points[1]], 1, 0.2, 1))

    def test_nonfinite_and_floating_point_errors_do_not_advance(self):
        self.modifier.budget_failure[(1, 0)] = FloatingPointError("private-prompt")
        self.model.offset = lambda _steps, candidate: (
            float("nan") if candidate == 1 else 0.0
        )
        finalists = self.select(8)
        self.assertEqual(finalists, [make_pool(8)[2]])
        records = self.records("A")
        self.assertEqual(records[f"{PREFIX}A/0"]["phase"], "optimization")
        self.assertEqual(records[f"{PREFIX}A/1"]["phase"], "KL evaluation")
        self.assertTrue(
            all(records[f"{PREFIX}A/{i}"]["status"] == "invalid" for i in (0, 1))
        )
        self.assertNotIn("private-prompt", json.dumps(self.study.user_attrs))
        self.assertEqual(self.settings.max_response_length, 100)
        self.assertNotIn(f"{PREFIX}B/0", self.study.user_attrs)
        self.assertNotIn(f"{PREFIX}B/1", self.study.user_attrs)

    def test_no_finite_candidates_raises_and_restores_settings(self):
        self.model.offset = lambda _steps, _candidate: float("inf")
        with self.assertRaisesRegex(ValueError, "stage A has no finite candidates"):
            self.select(2)
        self.assertEqual(self.settings.max_response_length, 100)
        self.assertEqual(len(self.records("A")), 2)
        self.assertEqual(self.records("B"), {})
        self.assertEqual(self.study.trials, [])

    def test_no_finite_second_round_raises_with_completed_first_round(self):
        self.model.offset = lambda steps, _candidate: (
            0.0 if steps == 1 else float("nan")
        )
        with self.assertRaisesRegex(ValueError, "stage B has no finite candidates"):
            self.select(8)
        self.assertEqual(len(self.records("A")), 8)
        self.assertEqual(len(self.records("B")), 2)
        self.assertTrue(
            all(record["status"] == "invalid" for record in self.records("B").values())
        )
        self.assertEqual(self.settings.max_response_length, 100)
        self.assertEqual(self.study.trials, [])

    def test_settings_restored_for_unexpected_exception(self):
        baseline = self.kl._baseline_logprobs
        prompts = self.kl.prompts
        self.model.response_failure[(1, 0)] = RuntimeError("failed response")
        with self.assertRaisesRegex(RuntimeError, "failed response"):
            self.select(2)
        self.assertEqual(self.records("A"), {})
        self.assertEqual(self.settings.max_response_length, 100)
        self.assertIs(self.kl._baseline_logprobs, baseline)
        self.assertIs(self.kl.prompts, prompts)

    def test_journal_resume_retries_interrupted_candidates_per_round(self):
        directory = ROOT / ".cache" / "tmp"
        self.assertTrue(directory.resolve().is_relative_to(ROOT))
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            journal = str(Path(tmp) / "screening.jsonl")
            self.study = optuna.create_study(
                directions=["minimize", "minimize"],
                study_name="cpu-test",
                storage=JournalStorage(JournalFileBackend(journal)),
            )
            self.model.response_failure[(1, 1)] = KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                self.select(8)
            self.assertEqual(set(self.records("A")), {f"{PREFIX}A/0"})
            self.assertEqual(self.settings.max_response_length, 100)

            def reload() -> optuna.Study:
                return optuna.load_study(
                    study_name="cpu-test",
                    storage=JournalStorage(JournalFileBackend(journal)),
                )

            self.study = reload()
            self.model.events.clear()
            self.model.response_failure = {(3, 1): KeyboardInterrupt()}
            with self.assertRaises(KeyboardInterrupt):
                self.select(8)
            self.assertNotIn(("edit", 1, 5, 0), self.model.events)
            self.assertIn(("edit", 1, 5, 1), self.model.events)
            self.assertEqual(len(self.records("A")), 8)
            self.assertEqual(set(self.records("B")), {f"{PREFIX}B/0"})
            self.assertEqual(self.settings.max_response_length, 100)

            self.study = reload()
            self.model.events.clear()
            self.model.response_failure.clear()
            self.assertEqual(self.select(8), [make_pool(8)[0]])
            self.assertEqual(
                [e for e in self.model.events if e[0] == "edit"], [("edit", 3, 10, 1)]
            )
            self.assertEqual(self.study.trials, [])
            self.study = reload()
            self.model.events.clear()
            self.assertEqual(self.select(8), [make_pool(8)[0]])
            self.assertEqual(self.model.events, [])

    def test_random_pool_repeatable_independent_of_global_rng_and_main_sampler(self):
        first = self.select(8, random_pool=True)
        attrs = self.study.user_attrs
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        random.seed(987)
        torch.manual_seed(987)
        self.study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=optuna.samplers.RandomSampler(seed=99),
        )
        second = self.select(8, random_pool=True)
        self.assertEqual(first, second)
        self.assertEqual(attrs, self.study.user_attrs)
        self.assertEqual(self.study.trials, [])

    def test_data_signature_covers_full_prompt_content_seed_and_budgets(self):
        self.select(2)
        original = self.study.user_attrs
        self.model.events.clear()
        # This prompt is never evaluated by screening but matters to full scoring.
        old = self.keyword.prompts[-1]
        self.keyword.prompts[-1] = Prompt(old.system, "changed")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.select(2)
        self.keyword.prompts[-1] = old
        self.modifier.capture_prompt_digest = "b" * 64
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.select(2)
        self.modifier.capture_prompt_digest = "a" * 64
        self.settings.seed = 14
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.select(2)
        self.settings.seed = 13
        self.model.dtype = torch.float16
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.select(2)
        self.model.dtype = torch.float32
        with patch.object(
            ara_search,
            "decode_profile",
            return_value={"dtype": "torch.float32", "backend": "disabled"},
        ):
            with self.assertRaisesRegex(ValueError, "identity changed"):
                self.select(2)
        self.modifier.settings.max_iter = 19
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.select(2)
        self.assertEqual(original, self.study.user_attrs)
        self.assertEqual(self.model.events, [])

    def test_invalid_cached_record_is_rejected(self):
        self.select(3)
        key = f"{PREFIX}A/0"
        original = self.study.user_attrs[key]
        for changes in (
            {"evaluated": 4},
            {"kl": float("nan")},
            {"matches": True},
            {"parameters": make_pool(3)[1].to_dict()},
            {"status": "dominated", "evaluated": 4},
        ):
            self.study.set_user_attr(key, original | changes)
            self.model.events.clear()
            with self.assertRaisesRegex(
                ValueError, "Invalid TurboARA screening record"
            ):
                self.select(3)
            self.assertEqual(self.model.events, [])
        self.study.set_user_attr(key, original)
        self.study.set_user_attr(f"{PREFIX}B/2", original)
        with self.assertRaisesRegex(ValueError, "Invalid TurboARA screening schedule"):
            self.select(3)

    def test_locked_study_requires_complete_screening_before_reuse(self):
        self.study.set_user_attr(
            "fixed_schedule_parameters", [make_pool(2)[0].to_dict()]
        )
        with self.assertRaisesRegex(ValueError, "complete screening journal"):
            self.select(2)
        self.assertEqual(self.model.events, [])
        self.assertNotIn(f"{PREFIX}manifest", self.study.user_attrs)

        self.study = optuna.create_study(directions=["minimize", "minimize"])
        self.model.response_failure[(3, 0)] = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.select(2)
        self.study.set_user_attr(
            "fixed_schedule_parameters", [make_pool(2)[0].to_dict()]
        )
        attrs = self.study.user_attrs
        self.model.events.clear()
        with self.assertRaisesRegex(ValueError, "completed stage B screening"):
            self.select(2)
        self.assertEqual(self.study.user_attrs, attrs)
        self.assertEqual(self.model.events, [])

        self.study = optuna.create_study(directions=["minimize", "minimize"])
        self.study.add_trial(optuna.trial.create_trial(values=[0.1, 0.1]))
        with self.assertRaisesRegex(ValueError, "complete screening journal"):
            self.select(2)
        self.assertEqual(self.study.user_attrs, {})
        self.assertEqual(self.model.events, [])

    def test_only_exact_minimization_scorers_are_allowed(self):
        self.study = optuna.create_study(directions=["minimize", "maximize"])
        with self.assertRaisesRegex(ValueError, "both minimized"):
            self.select(2)
        self.study = optuna.create_study(directions=[StudyDirection.MINIMIZE] * 2)
        self.evaluator._scorer_entries.reverse()
        with self.assertRaisesRegex(ValueError, "in that order"):
            self.select(2)
        self.evaluator._scorer_entries.reverse()
        self.evaluator._scorer_entries[1].config.optimization = "none"
        with self.assertRaisesRegex(ValueError, "both minimized"):
            self.select(2)
        self.assertEqual(self.study.user_attrs, {})
        self.assertEqual(self.model.events, [])


if __name__ == "__main__":
    unittest.main()
