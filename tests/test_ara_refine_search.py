# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import random
import tempfile
import unittest
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.exceptions import ExperimentalWarning
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import Trial, TrialState
from pydantic import ValidationError

from heretic.ara_history import KL_LIMIT, History, Observation
from heretic.ara_refine_search import RefineSampler, arm_for_slot, terminal_trials
from heretic.config import Settings
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara_accel import FastARA
from heretic.modifiers.ara_refine import RefineARA, RefineSettings
from heretic.plugin import Context

ROOT = Path(__file__).resolve().parents[1]
N_LAYERS = 24
N_NEIGHBORS = 15
PARENT_IDS = (50, 81, 100)
PARENTS = (
    Parameters(10, 23, 0.45, 0.0007, 0.99, 14),
    Parameters(11, 17, 0.82, 0.002, 1.28, 12),
    Parameters(12, 21, 0.94, 0.004, 1.2, 15),
)
ARMS = ("trial-50", "trial-81", "trial-100", "common")


def make_history() -> History:
    rng = random.Random(239)
    observations = []
    for index in range(1, 101):
        if index in (3, 7, 15):
            continue
        if index in PARENT_IDS:
            arm = PARENT_IDS.index(index)
            observation = Observation(index, PARENTS[arm], 0.05 + arm / 100, 0.08)
        elif index <= 30:
            # Include genuine in-window observations (both feasible and
            # infeasible) in each local study as well as the common study.
            parent = PARENTS[index % 3]
            parameters = replace(
                parent,
                preserve_good_behavior_weight=parent.preserve_good_behavior_weight
                + rng.uniform(-0.02, 0.02),
                steer_bad_behavior_weight=parent.steer_bad_behavior_weight
                * rng.uniform(0.7, 1.3),
            )
            observation = Observation(
                index, parameters, rng.random(), rng.uniform(0.03, 0.25)
            )
        else:
            parameters = Parameters(
                rng.randint(0, N_LAYERS // 2),
                rng.randint(N_LAYERS // 2 + 1, N_LAYERS),
                rng.random(),
                10 ** rng.uniform(-4, 0),
                1.3 * rng.random(),
                rng.randint(1, N_NEIGHBORS),
            )
            observation = Observation(
                index, parameters, rng.random(), rng.uniform(0.03, 0.25)
            )
        observations.append(observation)
    by_id = {observation.index: observation for observation in observations}
    return History(
        tuple(observations),
        tuple(by_id[index] for index in PARENT_IDS),
        2595095760,
        "synthetic",
    )


def sampler(history: History) -> RefineSampler:
    return RefineSampler(history=history, n_layers=N_LAYERS, max_neighbors=N_NEIGHBORS)


def make_study(history: History, path: Path | None = None) -> optuna.Study:
    return optuna.create_study(
        directions=["minimize", "minimize"],
        sampler=sampler(history),
        study_name="refine",
        storage=JournalStorage(JournalFileBackend(str(path)))
        if path is not None
        else None,
    )


class _ModelStub:
    def get_layers(self) -> range:
        return range(N_LAYERS)


def suggest(trial: Trial, history: History) -> dict[str, Any]:
    settings = Settings.model_construct(model="stub")
    modifier = RefineARA(heretic_settings=settings, settings=RefineSettings())
    modifier.good_prompt_count = modifier.bad_prompt_count = 400
    ctx = Context(settings, cast(Model, _ModelStub()))
    trial.set_user_attr(
        "refine_arm", arm_for_slot(len(terminal_trials(trial.study)), history)
    )
    parameters = modifier.suggest_parameters(ctx, trial)
    data = parameters.to_dict()
    trial.set_user_attr("parameters", data)
    return data


def objective(trial: Trial, history: History) -> tuple[float, float]:
    params = suggest(trial, history)
    slot = len(terminal_trials(trial.study))
    # Deterministic KL-only pruning deliberately bypasses refusal generation.
    if slot % 7 == 2:
        kl = 0.11 + 0.01 * params["preserve_good_behavior_weight"]
        trial.set_constraint("kl", kl - KL_LIMIT)
        trial.set_user_attr("refine_rejected_kl", kl)
        raise optuna.TrialPruned()
    kl = KL_LIMIT if slot % 3 == 0 else 0.06
    trial.set_constraint("kl", kl - KL_LIMIT)
    return (1.0 - params["preserve_good_behavior_weight"], kl)


def evidence(trial: optuna.trial.FrozenTrial) -> tuple[Any, ...]:
    return trial.params, trial.values, trial.state, trial.user_attrs, trial.constraints


class RefineSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        previous = optuna.logging.get_verbosity()
        self.addCleanup(optuna.logging.set_verbosity, previous)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        warning_context = warnings.catch_warnings()
        warning_context.__enter__()
        self.addCleanup(warning_context.__exit__, None, None, None)
        warnings.simplefilter("ignore", ExperimentalWarning)
        self.history = make_history()

    def test_refine_plugin_inherits_full_solver_and_classic_suggestions(self):
        self.assertIs(RefineARA.get_settings_model(), RefineSettings)
        self.assertIs(RefineARA.suggest_parameters, ARA.suggest_parameters)
        self.assertIs(RefineARA.modify_model, FastARA.modify_model)
        self.assertIs(RefineARA.init, FastARA.init)
        settings = RefineSettings()
        self.assertTrue(settings.dense_row_norms)
        self.assertTrue(settings.preserve_row_magnitudes)
        self.assertEqual(
            (settings.lora_rank, settings.n_optimization_steps, settings.max_iter),
            (50, 5, 20),
        )
        with self.assertRaises(ValidationError):
            RefineSettings.model_validate({"dense_row_norms": False})
        with self.assertRaises(ValidationError):
            RefineSettings.model_validate({"preserve_row_magnitudes": False})

    def test_real_optuna_trials_use_four_domains_and_authentic_scalar_history(self):
        study = make_study(self.history)
        last_child: dict[str, optuna.Study] = {}
        create = optuna.create_study

        def capture_child(*args: Any, **kwargs: Any) -> optuna.Study:
            child = create(*args, **kwargs)
            slot = len(terminal_trials(study))
            last_child[arm_for_slot(slot, self.history)] = child
            return child

        with patch(
            "heretic.ara_refine_search.optuna.create_study", side_effect=capture_child
        ):
            study.optimize(lambda t: objective(t, self.history), n_trials=100)

        trials = terminal_trials(study)
        self.assertEqual(len(trials), 100)
        self.assertEqual(
            Counter(t.user_attrs["refine_arm"] for t in trials),
            dict(zip(ARMS, (30, 25, 25, 20), strict=True)),
        )
        self.assertEqual(len(self.history.observations), 97)
        all_params = {
            tuple(o.parameters.to_dict().values()) for o in self.history.observations
        }
        expected_distributions = {
            "start_layer_index": IntDistribution(0, 12),
            "end_layer_index": IntDistribution(13, 24),
            "preserve_good_behavior_weight": FloatDistribution(0.0, 1.0),
            "steer_bad_behavior_weight": FloatDistribution(0.0001, 1.0, log=True),
            "overcorrect_relative_weight": FloatDistribution(0.0, 1.3),
            "neighbor_count": IntDistribution(1, 15),
        }
        for slot, trial in enumerate(trials):
            arm = arm_for_slot(slot, self.history)
            self.assertEqual(trial.user_attrs["refine_arm"], arm)
            self.assertEqual(trial.params, trial.user_attrs["parameters"])
            self.assertEqual(trial.distributions, expected_distributions)
            values = tuple(trial.params.values())
            self.assertNotIn(values, all_params)
            all_params.add(values)
            self._assert_neighborhood(trial.params, arm)
            if trial.state == TrialState.PRUNED:
                self.assertIsNone(trial.values)
                self.assertGreater(trial.user_attrs["refine_rejected_kl"], KL_LIMIT)

        for arm, child in last_child.items():
            self.assertIsInstance(child.sampler, optuna.samplers.TPESampler)
            self.assertEqual(child.directions, [optuna.study.StudyDirection.MINIMIZE])
            historical = []
            for observation in self.history.observations:
                params = observation.parameters.to_dict()
                if arm == "common" or self._in_neighborhood(params, arm):
                    historical.append(
                        (
                            params,
                            [observation.refusals],
                            {"kl": observation.kl - KL_LIMIT},
                        )
                    )
            if arm == "common":
                self.assertEqual(len(historical), 97)
            else:
                self.assertGreater(len(historical), 1)
                self.assertLess(len(historical), 97)
            observations = child.get_trials(
                deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)
            )
            self.assertEqual(
                [
                    (t.params, t.values, t.constraints)
                    for t in observations[: len(historical)]
                ],
                historical,
            )
            own_outer = [t for t in trials if t.user_attrs["refine_arm"] == arm][:-1]
            new_inner = observations[len(historical) :]
            self.assertEqual(len(new_inner), len(own_outer))
            for inner, outer in zip(new_inner, own_outer, strict=True):
                self.assertEqual(inner.params, outer.params)
                self.assertEqual(inner.constraints, outer.constraints)
                self.assertEqual(inner.state, outer.state)
                self.assertEqual(
                    inner.values, outer.values[:1] if outer.values is not None else None
                )
            self.assertTrue(any(t.state == TrialState.PRUNED for t in new_inner))
            self.assertLessEqual(child.best_trial.constraints["kl"], 0.0)
            feasible = [
                t.value
                for t in observations
                if t.state == TrialState.COMPLETE
                and t.value is not None
                and t.constraints["kl"] <= 0.0
            ]
            self.assertEqual(child.best_value, min(feasible))

    def _in_neighborhood(self, params: dict[str, Any], arm: str) -> bool:
        try:
            self._assert_neighborhood(params, arm)
        except AssertionError:
            return False
        return True

    def _assert_neighborhood(self, params: dict[str, Any], arm: str) -> None:
        local = arm != "common"
        parents = (PARENTS[ARMS.index(arm)],) if local else PARENTS
        bounds = {
            "start_layer_index": (0 if local else 4, 0, N_LAYERS // 2),
            "end_layer_index": (5 if local else 6, N_LAYERS // 2 + 1, N_LAYERS),
            "preserve_good_behavior_weight": (0.08 if local else 0.12, 0.0, 1.0),
            "overcorrect_relative_weight": (0.02 if local else 0.05, 0.0, 1.3),
            "neighbor_count": (2 if local else 3, 1, N_NEIGHBORS),
        }
        for name, (width, full_low, full_high) in bounds.items():
            low = max(
                full_low, min(getattr(parent, name) for parent in parents) - width
            )
            high = min(
                full_high, max(getattr(parent, name) for parent in parents) + width
            )
            self.assertGreaterEqual(params[name], low)
            self.assertLessEqual(params[name], high)
        factor = 4 if local else 5
        low = max(0.0001, min(p.steer_bad_behavior_weight for p in parents) / factor)
        high = min(1.0, max(p.steer_bad_behavior_weight for p in parents) * factor)
        self.assertGreaterEqual(params["steer_bad_behavior_weight"], low)
        self.assertLessEqual(params["steer_bad_behavior_weight"], high)

    def test_observed_refusals_and_constraints_change_proposals(self):
        def change_observation(o: Observation) -> Observation:
            if o.index in PARENT_IDS:
                return o
            # Both scores are a real input to the optimizer.
            return replace(o, refusals=1.0 - o.refusals, kl=0.25 - o.kl)

        changed_history = replace(
            self.history,
            observations=tuple(map(change_observation, self.history.observations)),
        )
        original, changed = make_study(self.history), make_study(changed_history)
        original.optimize(lambda t: objective(t, self.history), n_trials=20)
        changed.optimize(lambda t: objective(t, changed_history), n_trials=20)
        for arm in ARMS:
            self.assertNotEqual(
                [
                    t.params
                    for t in original.trials
                    if t.user_attrs["refine_arm"] == arm
                ],
                [t.params for t in changed.trials if t.user_attrs["refine_arm"] == arm],
            )

    def test_exact_journal_resume_after_pruned_and_stale_running_attempts(self):
        uninterrupted = make_study(self.history)
        uninterrupted.optimize(lambda t: objective(t, self.history), n_trials=31)
        cache_tmp = ROOT / ".cache/tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_tmp) as directory:
            path = Path(directory) / "study.log"
            first = make_study(self.history, path)
            first.optimize(lambda t: objective(t, self.history), n_trials=13)
            cancelled = first.ask()
            expected = suggest(cancelled, self.history)
            self.assertEqual(expected, uninterrupted.trials[13].params)
            first.tell(cancelled, state=TrialState.PRUNED)
            stale = first.ask()
            self.assertEqual(suggest(stale, self.history), expected)
            journal_before = path.read_bytes()
            resumed = optuna.load_study(
                storage=JournalStorage(JournalFileBackend(str(path))),
                sampler=sampler(self.history),
                study_name="refine",
            )
            self.assertEqual(path.read_bytes(), journal_before)
            self.assertEqual(len(terminal_trials(resumed)), 13)
            resumed.optimize(lambda t: objective(t, self.history), n_trials=18)
            self.assertTrue(path.read_bytes().startswith(journal_before))
            self.assertEqual(
                [evidence(t) for t in terminal_trials(resumed)],
                [evidence(t) for t in uninterrupted.trials],
            )

    def test_failure_consumes_slot_rejection_counts_and_invalid_inputs_are_rejected(
        self,
    ):
        study = make_study(self.history)
        failed = study.ask()
        failed_params = suggest(failed, self.history)
        study.tell(failed, state=TrialState.FAIL)
        rejected = study.ask()
        self.assertEqual(len(terminal_trials(study)), 1)
        suggest(rejected, self.history)
        kl = math.nextafter(KL_LIMIT, math.inf)
        rejected.set_user_attr("refine_rejected_kl", kl)
        rejected.set_constraint("kl", kl - KL_LIMIT)
        study.tell(rejected, state=TrialState.PRUNED)
        self.assertEqual(len(terminal_trials(study)), 2)
        study.optimize(lambda t: objective(t, self.history), n_trials=6)
        self.assertEqual(len(terminal_trials(study)), 8)
        self.assertNotEqual(study.trials[4].params, failed_params)
        with self.assertRaises(ValueError):
            arm_for_slot(-1, self.history)
        with self.assertRaises(ValueError):
            RefineSampler(history=self.history, n_layers=0, max_neighbors=N_NEIGHBORS)
        with self.assertRaises(ValueError):
            RefineSampler(history=self.history, n_layers=N_LAYERS, max_neighbors=0)
        with self.assertRaisesRegex(ValueError, "outside"):
            RefineSampler(history=self.history, n_layers=N_LAYERS, max_neighbors=1)
        with self.assertRaises(ValueError):
            sampler(self.history).validate_parameters(
                {**failed_params, "start_layer_index": 0}, ARMS[0]
            )
