# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent constrained TPE searches backed by the SparOpt trial journal."""

import math
from collections.abc import Sequence
from typing import Any

import optuna
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.samplers import BaseSampler, TPESampler
from optuna.trial import FrozenTrial, Trial, TrialState

_POLICIES = ("benign-aware", "target-rms-sqrt-v1")
_TERMINAL_STATES = (TrialState.COMPLETE, TrialState.FAIL)


def policy_for_slot(slot: int) -> str:
    """Assign policies in turn using the number of committed budget slots."""
    return _POLICIES[slot % len(_POLICIES)]


class BalancedSampler(BaseSampler):
    """Route ordinary SparOpt suggestions to policy-specific scalar TPE studies.

    Rebuild the selected policy's optimizer from finite committed evaluations on
    each proposal. Optuna's public ask/tell API preserves the KL constraint for
    every replayed observation, including infeasible ones. The deterministic seed
    depends on the policy and its local slot, so a resumed proposal is identical
    to an uninterrupted one. The outer two-objective journal is the only durable
    state. This sampler is intended for serial optimization (n_jobs=1).
    """

    def __init__(
        self,
        *,
        seed: int,
        n_startup_trials: int,
        kl_limit: float,
        initial_params: dict[str, Any],
    ) -> None:
        self._seed = seed
        self._n_startup_trials = n_startup_trials
        self._kl_limit = kl_limit
        self._reference = {
            name: value for name, value in initial_params.items() if name != "policy"
        }
        self._active: tuple[int, str, Trial] | None = None

    def before_trial(self, study: optuna.Study, trial: FrozenTrial) -> None:
        terminal = study.get_trials(deepcopy=False, states=_TERMINAL_STATES)
        slot = len(terminal)
        arm = slot % len(_POLICIES)
        history = terminal[arm :: len(_POLICIES)]

        child = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(
                seed=(self._seed + 2 * len(history) + arm) % (2**32),
                n_startup_trials=self._n_startup_trials,
                n_ei_candidates=128,
                multivariate=True,
            ),
        )
        for previous in history:
            values = previous.values
            if (
                previous.state != TrialState.COMPLETE
                or values is None
                or not all(map(math.isfinite, values))
            ):
                continue
            # The policy is fixed in each child study. Replay all other dimensions
            # jointly, so correlations and constraint violations survive resume.
            child.enqueue_trial(
                {
                    name: value
                    for name, value in previous.params.items()
                    if name != "policy"
                }
            )
            observation = child.ask(
                fixed_distributions={
                    name: distribution
                    for name, distribution in previous.distributions.items()
                    if name != "policy"
                }
            )
            refusals, kl = values
            observation.set_constraint("kl", kl - self._kl_limit)
            child.tell(observation, refusals)

        # A failed reference consumes its slot. A pruned or unfinished attempt
        # does not consume any slot, and its proposal will be repeated.
        if not history:
            child.enqueue_trial(self._reference)
        self._active = (trial.number, policy_for_slot(slot), child.ask())

    def infer_relative_search_space(
        self, study: optuna.Study, trial: FrozenTrial
    ) -> dict[str, BaseDistribution]:
        # The child Trial performs joint sampling using its own search space.
        return {}

    def sample_relative(
        self,
        study: optuna.Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        return {}

    def sample_independent(
        self,
        study: optuna.Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        if self._active is None or self._active[0] != trial.number:
            raise RuntimeError("BalancedSampler requires serial optimization.")
        _, policy, candidate = self._active
        if param_name == "policy":
            return policy
        if isinstance(param_distribution, FloatDistribution):
            return candidate.suggest_float(
                param_name,
                param_distribution.low,
                param_distribution.high,
                log=param_distribution.log,
                step=param_distribution.step,
            )
        if isinstance(param_distribution, IntDistribution):
            return candidate.suggest_int(
                param_name,
                param_distribution.low,
                param_distribution.high,
                log=param_distribution.log,
                step=param_distribution.step,
            )
        if isinstance(param_distribution, CategoricalDistribution):
            return candidate.suggest_categorical(param_name, param_distribution.choices)
        raise TypeError(f"Unsupported SparOpt distribution: {param_distribution}")

    def after_trial(
        self,
        study: optuna.Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        # Optuna calls this before committing the outer trial. Subsequent replay
        # reads committed evaluations only, even after an interrupted journal write.
        self._active = None

    def reseed_rng(self) -> None:
        raise RuntimeError("BalancedSampler requires n_jobs=1.")
