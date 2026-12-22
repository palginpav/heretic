# SPDX-License-Identifier: AGPL-3.0-or-later

"""Four constrained TPE searches backed by the refinement trial ledger."""

import math
from collections.abc import Sequence
from typing import Any

import optuna
from optuna.distributions import BaseDistribution, FloatDistribution, IntDistribution
from optuna.samplers import BaseSampler, TPESampler
from optuna.trial import FrozenTrial, TrialState, create_trial

from .ara_history import KL_LIMIT, History

_START = "start_layer_index"
_END = "end_layer_index"
_PRESERVE = "preserve_good_behavior_weight"
_STEER = "steer_bad_behavior_weight"
_OVERCORRECT = "overcorrect_relative_weight"
_NEIGHBORS = "neighbor_count"
_NAMES = (_START, _END, _PRESERVE, _STEER, _OVERCORRECT, _NEIGHBORS)
_CYCLE = (0, 1, 2, 3, 0, 1, 2, 0, 3, 1, 2, 0, 1, 3, 2, 0, 1, 2, 0, 3)

NumericDistribution = IntDistribution | FloatDistribution
Domain = dict[str, NumericDistribution]


def arm_for_slot(slot: int, history: History) -> str:
    """Assign 6:5:5:4 interleaved slots per cycle, independent of interruptions."""
    if type(slot) is not int or slot < 0 or len(history.parents) != 3:
        raise ValueError(
            "ARA refinement requires a nonnegative slot and three parents."
        )
    arm = _CYCLE[slot % len(_CYCLE)]
    return "common" if arm == 3 else f"trial-{history.parents[arm].index}"


def terminal_trials(study: optuna.Study) -> list[FrozenTrial]:
    """Count committed evaluations, including deliberate KL-only rejections."""
    return [
        trial
        for trial in study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE, TrialState.FAIL, TrialState.PRUNED),
        )
        if trial.state != TrialState.PRUNED or "refine_rejected_kl" in trial.user_attrs
    ]


def _full_domain(n_layers: int, max_neighbors: int) -> Domain:
    # Match ARA.suggest_parameters exactly so ledger distributions stay classic.
    return {
        _START: IntDistribution(0, n_layers // 2),
        _END: IntDistribution(n_layers // 2 + 1, n_layers),
        _PRESERVE: FloatDistribution(0.0, 1.0),
        _STEER: FloatDistribution(0.0001, 1.0, log=True),
        _OVERCORRECT: FloatDistribution(0.0, 1.3),
        _NEIGHBORS: IntDistribution(1, max_neighbors),
    }


def _inside(params: dict[str, Any], domain: Domain) -> bool:
    if params.keys() != domain.keys():
        return False
    for name, distribution in domain.items():
        value = params[name]
        if (
            type(value) not in (int, float)
            or (isinstance(distribution, IntDistribution) and type(value) is not int)
            or not math.isfinite(value)
            or not distribution.low <= value <= distribution.high
        ):
            return False
    return True


def _key(params: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(params[name] for name in _NAMES)


def _box(full: Domain, parents: list[dict[str, Any]], *, local: bool) -> Domain:
    """Clip parent neighborhoods to the real model's classic ARA ranges."""
    widths = {
        _START: 0 if local else 4,
        _END: 5 if local else 6,
        _PRESERVE: 0.08 if local else 0.12,
        _OVERCORRECT: 0.02 if local else 0.05,
        _NEIGHBORS: 2 if local else 3,
    }
    box: Domain = {}
    for name, distribution in full.items():
        low = min(parent[name] for parent in parents)
        high = max(parent[name] for parent in parents)
        if name == _STEER:
            factor = 4 if local else 5
            low, high = low / factor, high * factor
        else:
            low, high = low - widths[name], high + widths[name]
        low, high = max(distribution.low, low), min(distribution.high, high)
        if isinstance(distribution, IntDistribution):
            box[name] = IntDistribution(int(low), int(high))
        else:
            box[name] = FloatDistribution(low, high, log=distribution.log)
    return box


def _reflect(value: float, distribution: NumericDistribution) -> float | int:
    """Fold a common-arm proposal into its box without piling up at its edges."""
    low, high = distribution.low, distribution.high
    if low <= value <= high:
        return value
    if distribution.single():
        return low
    if distribution.log:
        position, lower, upper = math.log(value), math.log(low), math.log(high)
    else:
        position, lower, upper = value, low, high
    span = upper - lower
    distance = (position - lower) % (2 * span)
    folded = lower + min(distance, 2 * span - distance)
    if distribution.log:
        folded = math.exp(folded)
    if isinstance(distribution, IntDistribution):
        return min(high, max(low, round(folded)))
    return min(high, max(low, folded))


class RefineSampler(BaseSampler):
    """Serial, deterministic sampler that learns from measured refusal rates and KL.

    Rebuild the selected scalar study on every proposal from original observations
    and the terminal rows of that arm. Keep full classic distributions in the
    outer study and use four independent, locally seeded TPE optimizers under
    the hood. This makes the logical proposal sequence reproducible on resume.
    """

    def __init__(self, *, history: History, n_layers: int, max_neighbors: int) -> None:
        if type(n_layers) is not int or n_layers < 1:
            raise ValueError("ARA refinement requires a positive model layer count.")
        if type(max_neighbors) is not int or not 1 <= max_neighbors <= 15:
            raise ValueError("ARA refinement neighbor limit must be between 1 and 15.")
        if type(history.seed) is not int or not 0 <= history.seed < 2**32:
            raise ValueError("ARA refinement requires a valid original run seed.")
        original = {
            observation.index: observation for observation in history.observations
        }
        if (
            len(original) != len(history.observations)
            or len(history.parents) != 3
            or len({parent.index for parent in history.parents}) != 3
            or any(
                original.get(parent.index) != parent or not parent.kl <= KL_LIMIT
                for parent in history.parents
            )
        ):
            raise ValueError(
                "ARA refinement requires three distinct feasible historical parents."
            )

        self._history = history
        self.distributions = _full_domain(n_layers, max_neighbors)
        self._original = []
        for observation in history.observations:
            params = observation.parameters.to_dict()
            if not _inside(params, self.distributions):
                raise ValueError(
                    f"Original ARA trial {observation.index} has parameters outside the model's search space."
                )
            if not (0 <= observation.refusals <= 1 and math.isfinite(observation.kl)):
                raise ValueError(
                    f"Original ARA trial {observation.index} has invalid scores."
                )
            self._original.append((params, observation.refusals, observation.kl))

        parents = [parent.parameters.to_dict() for parent in history.parents]
        self._boxes = {
            f"trial-{parent.index}": _box(self.distributions, [params], local=True)
            for parent, params in zip(history.parents, parents, strict=True)
        }
        self._boxes["common"] = _box(self.distributions, parents, local=False)
        self._active: tuple[int, dict[str, Any]] | None = None

    def validate_parameters(
        self, params: dict[str, Any], arm: str, *, partial: bool = False
    ) -> None:
        """Check parameter identity and neighborhood bounds for a ledger row."""
        if arm not in self._boxes:
            raise ValueError(f"Unknown ARA refinement arm {arm!r}.")
        domain = self._boxes[arm]
        if partial:
            domain = {k: dist for k, dist in domain.items() if k in params}
        if not _inside(params, domain):
            raise ValueError(f"Invalid ARA refinement parameters for arm {arm!r}.")

    def before_trial(self, study: optuna.Study, trial: FrozenTrial) -> None:
        terminal = terminal_trials(study)
        arm = arm_for_slot(len(terminal), self._history)
        local_history = []
        attempted = {_key(params) for params, _, _ in self._original}
        for slot, previous in enumerate(terminal):
            expected_arm = arm_for_slot(slot, self._history)
            recorded_arm = previous.user_attrs.get("refine_arm", expected_arm)
            if recorded_arm != expected_arm:
                raise ValueError(
                    f"ARA refinement trial {previous.number} has the wrong arm."
                )
            if previous.params.keys() == self.distributions.keys():
                attempted.add(_key(previous.params))
            if recorded_arm == arm:
                local_history.append(previous)

        # Common TPE fits the full classic domain and uses every original score.
        # Reflect each new proposal into the promising box; replay only its actual
        # evaluated coordinates so warm-start scores remain authentic.
        box = self._boxes[arm]
        domain = self.distributions if arm == "common" else box
        arm_index = list(self._boxes).index(arm)
        child = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(
                seed=(self._history.seed + 4 * len(local_history) + arm_index) % 2**32,
                n_startup_trials=0,
                n_ei_candidates=128,
                multivariate=True,
            ),
        )
        for params, refusals, kl in self._original:
            if _inside(params, domain):
                child.add_trial(
                    create_trial(
                        params=params,
                        distributions=dict(domain),
                        value=refusals,
                        constraints={"kl": kl - KL_LIMIT},
                    )
                )

        for previous in local_history:
            if previous.state == TrialState.FAIL:
                continue
            self.validate_parameters(previous.params, arm)
            if previous.state == TrialState.PRUNED:
                kl = previous.user_attrs["refine_rejected_kl"]
                if not math.isfinite(kl) or kl <= KL_LIMIT:
                    raise ValueError(
                        f"Invalid KL rejection in trial {previous.number}."
                    )
                # Optuna TPE learns from infeasible pruned trials using their real
                # constraint value. No refusal score exists for this observation.
                child.add_trial(
                    create_trial(
                        state=TrialState.PRUNED,
                        params=previous.params,
                        distributions=dict(domain),
                        constraints={"kl": kl - KL_LIMIT},
                    )
                )
            else:
                values = previous.values
                if (
                    values is None
                    or len(values) != 2
                    or not all(map(math.isfinite, values))
                ):
                    raise ValueError(
                        f"Invalid ARA refinement trial {previous.number} scores."
                    )
                refusals, kl = values
                child.add_trial(
                    create_trial(
                        params=previous.params,
                        distributions=dict(domain),
                        value=refusals,
                        constraints={"kl": kl - KL_LIMIT},
                    )
                )

        for _ in range(256):
            candidate = child.ask(fixed_distributions=dict(domain))
            params = {
                name: _reflect(value, box[name])
                for name, value in candidate.params.items()
            }
            # Candidate proposals are temporary; only real measured points are
            # supplied to TPE as observations. Failed draws still advance its RNG.
            child.tell(candidate, state=TrialState.FAIL)
            if _key(params) not in attempted:
                self._active = (trial.number, params)
                return
        raise RuntimeError(f"Unable to sample a new ARA refinement point for {arm}.")

    def infer_relative_search_space(
        self, study: optuna.Study, trial: FrozenTrial
    ) -> dict[str, BaseDistribution]:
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
            raise RuntimeError("RefineSampler requires serial optimization.")
        if self.distributions.get(param_name) != param_distribution:
            raise ValueError(
                f"Unexpected classic ARA parameter distribution {param_name!r}."
            )
        return self._active[1][param_name]

    def after_trial(
        self,
        study: optuna.Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        self._active = None

    def reseed_rng(self) -> None:
        raise RuntimeError("RefineSampler requires n_jobs=1.")
