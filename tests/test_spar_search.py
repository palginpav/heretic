# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import tempfile
import unittest
import warnings
from collections import Counter, deque
from pathlib import Path
from typing import Any
from unittest.mock import patch

import optuna
from optuna.exceptions import ExperimentalWarning
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import Trial, TrialState

from heretic.spar_search import BalancedSampler, policy_for_slot

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("benign-aware", "target-rms-sqrt-v1")
INITIAL = {
    "start_layer": 1,
    "end_layer": 7,
    "alpha": 4.0,
    "fraction": 0.006,
    "min_contrast": 0.002,
    "control_bound": 4.0,
    "policy": POLICIES[1],
}
SEED = 2595095760
KL_LIMIT = 0.1
TERMINAL = (TrialState.COMPLETE, TrialState.FAIL)


def sampler(n_startup_trials: int = 3) -> BalancedSampler:
    return BalancedSampler(
        seed=SEED,
        n_startup_trials=n_startup_trials,
        kl_limit=KL_LIMIT,
        initial_params=INITIAL,
    )


def suggest(trial: Trial) -> dict[str, Any]:
    slot = len(trial.study.get_trials(deepcopy=False, states=TERMINAL))
    trial.set_user_attr("spar_opt_policy", policy_for_slot(slot))
    return {
        "start_layer": trial.suggest_int("start_layer", 0, 4),
        "end_layer": trial.suggest_int("end_layer", 5, 8),
        "alpha": trial.suggest_float("alpha", 1.0, 8.0),
        "fraction": trial.suggest_float("fraction", 0.001, 0.02, log=True),
        "min_contrast": trial.suggest_float("min_contrast", 0.0005, 0.008, log=True),
        "control_bound": trial.suggest_float("control_bound", 1.0, 16.0, log=True),
        "policy": trial.suggest_categorical("policy", POLICIES),
    }


def objective(trial: Trial) -> tuple[float, float]:
    params = suggest(trial)
    alpha = params["alpha"]
    return 8.0 - alpha, alpha / 40


def make_study(n_startup_trials: int = 3) -> optuna.Study:
    return optuna.create_study(
        directions=["minimize", "minimize"], sampler=sampler(n_startup_trials)
    )


class BalancedSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        level = optuna.logging.get_verbosity()
        self.addCleanup(optuna.logging.set_verbosity, level)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        warning_context = warnings.catch_warnings()
        warning_context.__enter__()
        self.addCleanup(warning_context.__exit__, None, None, None)
        warnings.simplefilter("ignore", ExperimentalWarning)

    def test_default_budget_references_and_real_constrained_scalar_history(self):
        study = make_study(n_startup_trials=10)
        recent_children: deque[optuna.Study] = deque(maxlen=2)
        create_study = optuna.create_study

        def capture_child(*args: Any, **kwargs: Any) -> optuna.Study:
            child = create_study(*args, **kwargs)
            recent_children.append(child)
            return child

        with patch(
            "heretic.spar_search.optuna.create_study", side_effect=capture_child
        ):
            study.optimize(objective, n_trials=100)

        trials = study.get_trials(deepcopy=False)
        self.assertEqual(
            Counter(t.params["policy"] for t in trials), dict.fromkeys(POLICIES, 50)
        )
        for arm, policy in enumerate(POLICIES):
            self.assertEqual(trials[arm].params, {**INITIAL, "policy": policy})
            history = trials[arm::2]
            self.assertTrue(
                all(t.user_attrs["spar_opt_policy"] == policy for t in history)
            )
            self.assertNotEqual(history[-1].params, history[0].params)

            # Last proposal in each arm used a scalar TPE with all 49 of its own
            # evaluated observations. Infeasible points influence the TPE but
            # cannot become the best point in that child study.
            child = recent_children[arm]
            self.assertEqual(child.directions, [optuna.study.StudyDirection.MINIMIZE])
            self.assertIsInstance(child.sampler, optuna.samplers.TPESampler)
            observations = child.get_trials(
                deepcopy=False, states=(TrialState.COMPLETE,)
            )
            self.assertEqual(len(observations), 49)
            for actual, expected in zip(observations, history[:-1], strict=True):
                assert expected.values is not None
                self.assertEqual(actual.value, expected.values[0])
                self.assertEqual(
                    actual.params,
                    {k: v for k, v in expected.params.items() if k != "policy"},
                )
                self.assertEqual(
                    actual.constraints["kl"], expected.values[1] - KL_LIMIT
                )
            feasible = [
                (t.value, t.number)
                for t in observations
                if t.value is not None and t.constraints["kl"] <= 0
            ]
            infeasible = [
                t.value
                for t in observations
                if t.value is not None and t.constraints["kl"] > 0
            ]
            self.assertTrue(feasible)
            self.assertTrue(infeasible)
            best_value, best_number = min(feasible)
            self.assertEqual(child.best_trial.number, best_number)
            self.assertLess(min(infeasible), best_value)

    def test_constraint_changes_steer_only_their_own_policy(self):
        original, changed = make_study(), make_study()
        original.optimize(objective, n_trials=34)

        def inverted_kl(trial: Trial) -> tuple[float, float]:
            refusals, kl = objective(trial)
            if trial.params["policy"] == POLICIES[0]:
                kl = 2 * KL_LIMIT - kl
            return refusals, kl

        changed.optimize(inverted_kl, n_trials=34)
        self.assertEqual(
            [t.params for t in original.trials[1::2]],
            [t.params for t in changed.trials[1::2]],
        )
        self.assertEqual(
            [t.params for t in original.trials[:6]],
            [t.params for t in changed.trials[:6]],
        )
        self.assertNotEqual(
            [t.params for t in original.trials[6::2]],
            [t.params for t in changed.trials[6::2]],
        )
        self.assertNotEqual(
            original.trials[2].params["alpha"], original.trials[3].params["alpha"]
        )

    def test_journal_resume_rebuilds_without_writing_or_repeating_startup(self):
        uninterrupted = make_study()
        uninterrupted.optimize(objective, n_trials=28)

        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "study.log"
            interrupted = optuna.create_study(
                storage=JournalStorage(JournalFileBackend(str(path))),
                sampler=sampler(),
                directions=["minimize", "minimize"],
                study_name="spar-opt",
            )
            interrupted.optimize(objective, n_trials=13)
            journal_before = path.read_bytes()
            resumed = optuna.load_study(
                storage=JournalStorage(JournalFileBackend(str(path))),
                sampler=sampler(),
                study_name="spar-opt",
            )
            self.assertEqual(path.read_bytes(), journal_before)
            resumed.optimize(objective, n_trials=15)
            self.assertTrue(path.read_bytes().startswith(journal_before))
            self.assertEqual(
                [(t.params, t.values) for t in resumed.trials],
                [(t.params, t.values) for t in uninterrupted.trials],
            )

    def test_interrupted_attempts_repeat_but_failed_reference_consumes_slot(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "study.log"
            study = optuna.create_study(
                storage=JournalStorage(JournalFileBackend(str(path))),
                sampler=sampler(),
                directions=["minimize", "minimize"],
                study_name="spar-opt",
            )

            pruned = study.ask()
            reference = suggest(pruned)
            study.tell(pruned, state=TrialState.PRUNED)
            stale = study.ask()
            self.assertEqual(suggest(stale), reference)

            study = optuna.load_study(
                storage=JournalStorage(JournalFileBackend(str(path))),
                sampler=sampler(),
                study_name="spar-opt",
            )
            failed = study.ask()
            self.assertEqual(suggest(failed), reference)
            study.tell(failed, state=TrialState.FAIL)

            second = study.ask()
            self.assertEqual(suggest(second), {**INITIAL, "policy": POLICIES[1]})
            study.tell(second, (3.0, KL_LIMIT))
            third = study.ask()
            params = suggest(third)
            self.assertEqual(params["policy"], POLICIES[0])
            self.assertNotEqual(params, reference)
            study.tell(third, (1.0, math.nextafter(KL_LIMIT, math.inf)))
            self.assertEqual(
                [(t.number, t.state, t.params["policy"]) for t in study.trials],
                [
                    (0, TrialState.PRUNED, POLICIES[0]),
                    (1, TrialState.RUNNING, POLICIES[0]),
                    (2, TrialState.FAIL, POLICIES[0]),
                    (3, TrialState.COMPLETE, POLICIES[1]),
                    (4, TrialState.COMPLETE, POLICIES[0]),
                ],
            )
