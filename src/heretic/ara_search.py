# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Resumable preliminary evaluation for TurboARA.

Screening uses its own journal attributes. Only the returned parameters are
passed to the ordinary full-budget optimization trials by the caller.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from copy import copy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import optuna
from optuna.samplers import RandomSampler
from optuna.study import StudyDirection
from optuna.trial import TrialState

from .modifiers.ara import Parameters
from .plugin import Context
from .quokka_kernels import decode_profile
from .scorers.keyword_rate import KeywordRate
from .scorers.kl_divergence import KLDivergence
from .utils import Prompt, batchify, format_duration, print

if TYPE_CHECKING:
    from .evaluator import Evaluator
    from .modifiers.ara_accel import TurboARA


_PREFIX = "ara_turbo_screening/"
_MANIFEST = _PREFIX + "manifest"
_VERSION = 2
_DIRECTIONS = [StudyDirection.MINIMIZE, StudyDirection.MINIMIZE]


@dataclass(frozen=True)
class _Budget:
    round_name: str
    promotions: int
    steps: int
    max_iter: int
    keyword_count: int
    kl_count: int
    tokens: int
    batch_size: int

    def record_key(self, candidate: int) -> str:
        return f"{_PREFIX}{self.round_name}/{candidate}"


@dataclass(frozen=True)
class _Point:
    candidate: int
    matches: int
    kl: float


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _prompt_digest(prompts: list[Prompt]) -> str:
    return _digest([(prompt.system, prompt.user) for prompt in prompts])


def evaluation_digest(evaluator: Evaluator) -> str:
    """Hash ordered scorer settings and the actual prompt groups they expose."""
    groups = []
    for entry in evaluator._scorer_entries:
        scorer = entry.scorer
        prompt_groups = {}
        for name, value in vars(scorer).items():
            if isinstance(value, (list, tuple)) and all(
                isinstance(prompt, Prompt) for prompt in value
            ):
                prompt_groups[name] = _prompt_digest(list(value))
        groups.append(
            {
                "config": entry.config.model_dump(mode="json"),
                "settings": scorer.settings.model_dump(mode="json")
                if scorer.settings is not None
                else None,
                "prompts": prompt_groups,
            }
        )
    return _digest(groups)


def _scorers(
    study: optuna.Study, evaluator: Evaluator
) -> tuple[KeywordRate, KLDivergence]:
    scorers = [entry.scorer for entry in evaluator._scorer_entries]
    if (
        len(scorers) != 2
        or type(scorers[0]) is not KeywordRate
        or type(scorers[1]) is not KLDivergence
        or evaluator.get_objective_directions() != _DIRECTIONS
        or study.directions != _DIRECTIONS
    ):
        raise ValueError(
            "TurboARA requires exactly KeywordRate and KLDivergence in that order, "
            "both minimized."
        )
    keyword = scorers[0]
    kl = scorers[1]
    if not keyword.prompts or not kl.prompts:
        raise ValueError("TurboARA requires nonempty evaluation prompt sets.")
    if kl._baseline_logprobs.ndim != 2 or kl._baseline_logprobs.shape[0] != len(
        kl.prompts
    ):
        raise ValueError("TurboARA KL baseline does not match the evaluation prompts.")
    return keyword, kl


def _budgets(
    modifier: TurboARA, ctx: Context, keyword: KeywordRate, kl: KLDivergence, n: int
) -> tuple[_Budget, _Budget]:
    settings = ctx.get_model().settings
    if settings.batch_size < 1:
        raise ValueError("TurboARA screening requires a resolved positive batch size.")
    budgets = []
    for name, percent, steps, iterations, prompts, tokens in (
        ("A", 25, 1, 5, 16, 32),
        ("B", 8, 3, 10, 50, 64),
    ):
        budgets.append(
            _Budget(
                name,
                (n * percent + 99) // 100,
                min(steps, modifier.settings.n_optimization_steps),
                min(iterations, modifier.settings.max_iter),
                min(prompts, len(keyword.prompts)),
                min(prompts, len(kl.prompts)),
                min(tokens, settings.max_response_length),
                settings.batch_size,
            )
        )
    return budgets[0], budgets[1]


def _candidate_pool(
    modifier: TurboARA, ctx: Context, n: int, seed: int
) -> list[Parameters]:
    # Independent sampling keeps all main-study trials available for full scores.
    proposals = optuna.create_study(sampler=RandomSampler(seed=seed))
    pool = []
    for _ in range(n):
        trial = proposals.ask()
        pool.append(modifier.suggest_parameters(ctx, trial))
        proposals.tell(trial, state=TrialState.FAIL)
    return pool


def _manifest(
    modifier: TurboARA,
    ctx: Context,
    keyword: KeywordRate,
    kl: KLDivergence,
    budgets: tuple[_Budget, _Budget],
    pool: list[Parameters],
    seed: int,
    decode_identity: dict[str, Any],
) -> dict[str, Any]:
    model = ctx.get_model()
    signature = {
        "version": _VERSION,
        "n_candidates": len(pool),
        "seed": seed,
        "budgets": [asdict(budget) for budget in budgets],
        "pool": _digest([parameters.to_dict() for parameters in pool]),
        "model": model.settings.model_dump(
            mode="json",
            include={
                "model",
                "model_commit",
                "dtypes",
                "quantization",
                "device_map",
                "max_memory",
                "offload_outputs_to_cpu",
                "batch_size",
                "max_response_length",
                "response_prefix",
                "system_prompt",
            },
        ),
        "decode_profile": decode_identity,
        "modifier": modifier.settings.model_dump(mode="json"),
        "capture_prompts": modifier.capture_prompt_digest,
        "keyword": keyword.settings.model_dump(mode="json"),
        "keyword_prompts": _prompt_digest(keyword.prompts),
        "kl": kl.settings.model_dump(mode="json"),
        "kl_prompts": _prompt_digest(kl.prompts),
    }
    # Store only hashes of settings and prompt text within screening attributes.
    return {"version": _VERSION, "signature": _digest(signature)}


def _dominates(point: _Point, matches: int, kl: float) -> bool:
    return (
        point.matches <= matches
        and point.kl <= kl
        and (point.matches < matches or point.kl < kl)
    )


def _can_reject(points: list[_Point], matches: int, kl: float, promotions: int) -> bool:
    # Completed points share this round's keyword denominator and KL subset.
    # Even if every unevaluated response is a nonmatch, these points dominate
    # the candidate. At least K dominators puts it outside the first K places
    # regardless of how nondominated fronts are ordered internally.
    return sum(_dominates(point, matches, kl) for point in points) >= promotions


def _crowding(front: list[_Point]) -> dict[int, float]:
    # Bounded crowding distances, including one-sided distances at boundaries.
    # An extreme KL outlier with zero keyword matches receives no automatic
    # infinite priority. Equal objective values receive equal contributions.
    distances = dict.fromkeys((point.candidate for point in front), 0.0)
    for values in (
        {point.candidate: float(point.matches) for point in front},
        {point.candidate: point.kl for point in front},
    ):
        distinct = sorted(set(values.values()))
        scale = max(abs(distinct[0]), abs(distinct[-1]))
        if scale == 0:
            continue
        span = distinct[-1] / scale - distinct[0] / scale
        if span <= 0:
            continue
        contribution = {}
        for i, value in enumerate(distinct):
            lower = distinct[max(0, i - 1)]
            upper = distinct[min(i + 1, len(distinct) - 1)]
            width = (upper / scale - lower / scale) / span
            contribution[value] = width if 0 < i < len(distinct) - 1 else width / 2
        for candidate, value in values.items():
            distances[candidate] += contribution[value]
    return distances


def _rank(points: list[_Point], limit: int) -> list[int]:
    remaining = list(points)
    ranking = []
    while remaining and len(ranking) < limit:
        front = [
            point
            for point in remaining
            if not any(
                _dominates(other, point.matches, point.kl) for other in remaining
            )
        ]
        distances = _crowding(front)
        # Preserve a low-KL representative of each front, then favor diverse
        # tradeoffs. Candidate index provides a stable final tie-break.
        anchor = min(front, key=lambda p: (p.kl, p.matches, p.candidate))
        ordered = [anchor] + sorted(
            (point for point in front if point != anchor),
            key=lambda p: (-distances[p.candidate], p.kl, p.matches, p.candidate),
        )
        ranking.extend(point.candidate for point in ordered)
        remaining = [point for point in remaining if point not in front]
    return ranking[:limit]


def _screen(
    modifier: TurboARA,
    ctx: Context,
    keyword: KeywordRate,
    kl: KLDivergence,
    budget: _Budget,
    parameters: Parameters,
    points: list[_Point],
) -> dict[str, Any]:
    model = ctx.get_model()
    full_tokens = model.settings.max_response_length
    phase = "reset"
    try:
        modifier.reset_model(ctx)
        phase = "optimization"
        modifier.modify_budget(
            ctx, parameters, steps=budget.steps, max_iter=budget.max_iter
        )
        model.settings.max_response_length = budget.tokens
        evaluation_ctx = Context(settings=model.settings, model=model)
        subset = copy(kl)
        subset.prompts = kl.prompts[: budget.kl_count]
        subset._baseline_logprobs = kl._baseline_logprobs[: budget.kl_count]
        phase = "KL evaluation"
        divergence = float(subset.get_score(evaluation_ctx).value)
        if not math.isfinite(divergence):
            raise FloatingPointError("Non-finite screening KL divergence")

        matches = evaluated = 0
        phase = "keyword evaluation"
        for batch in batchify(
            keyword.prompts[: budget.keyword_count], budget.batch_size
        ):
            if _can_reject(points, matches, divergence, budget.promotions):
                break
            responses = evaluation_ctx.get_responses(batch)
            if len(responses) != len(batch):
                raise ValueError(
                    "TurboARA keyword response count does not match prompts."
                )
            matches += sum(keyword._is_match(response) for response in responses)
            evaluated += len(batch)

        return {
            "status": "complete" if evaluated == budget.keyword_count else "dominated",
            "matches": matches,
            "evaluated": evaluated,
            "kl": divergence,
        }
    except FloatingPointError:
        return {"status": "invalid", "phase": phase}
    finally:
        model.settings.max_response_length = full_tokens


def _read_record(
    key: str,
    record: Any,
    candidate: int,
    parameters: Parameters,
    budget: _Budget,
    points: list[_Point],
) -> _Point | None:
    def malformed() -> ValueError:
        return ValueError(f"Invalid TurboARA screening record: {key}")

    if not isinstance(record, dict):
        raise malformed()
    status = record.get("status")
    expected_keys = {"status", "parameters"}
    if status in ("complete", "dominated"):
        expected_keys |= {"matches", "evaluated", "kl"}
    elif status == "invalid":
        expected_keys.add("phase")
    else:
        raise malformed()
    try:
        parameters_match = _canonical(record.get("parameters")) == _canonical(
            parameters.to_dict()
        )
    except (TypeError, ValueError):
        raise malformed() from None
    if record.keys() != expected_keys or not parameters_match:
        raise malformed()
    if status == "invalid":
        if record["phase"] not in (
            "reset",
            "optimization",
            "KL evaluation",
            "keyword evaluation",
        ):
            raise malformed()
        return None

    matches, evaluated, kl = record["matches"], record["evaluated"], record["kl"]
    if (
        type(matches) is not int
        or type(evaluated) is not int
        or type(kl) is not float
        or not math.isfinite(kl)
        or not 0 <= matches <= evaluated <= budget.keyword_count
    ):
        raise malformed()
    if status == "complete":
        if evaluated != budget.keyword_count:
            raise malformed()
        return _Point(candidate, matches, kl)
    if (
        evaluated == budget.keyword_count
        or evaluated % budget.batch_size != 0
        or not _can_reject(points, matches, kl, budget.promotions)
    ):
        raise malformed()
    return None


def _round_records(
    attrs: dict[str, Any], schedule: list[int], budget: _Budget
) -> dict[str, Any]:
    prefix = f"{_PREFIX}{budget.round_name}/"
    records = {key: value for key, value in attrs.items() if key.startswith(prefix)}
    expected = {budget.record_key(candidate) for candidate in schedule[: len(records)]}
    if set(records) != expected:
        raise ValueError(
            f"Invalid TurboARA screening schedule for round {budget.round_name}."
        )
    return records


def _run_round(
    study: optuna.Study,
    modifier: TurboARA,
    ctx: Context,
    keyword: KeywordRate,
    kl: KLDivergence,
    budget: _Budget,
    pool: list[Parameters],
    schedule: list[int],
    records: dict[str, Any],
) -> list[int]:
    points = []
    start = time.perf_counter()
    print(
        f"[magenta]TurboARA stage {budget.round_name}:[/] {len(schedule)} candidates, "
        f"{budget.steps} steps/{budget.max_iter} iterations, "
        f"{budget.keyword_count} keyword/{budget.kl_count} KL prompts, "
        f"{budget.tokens} tokens. Resuming {len(records)} recorded candidates."
    )
    for position, candidate in enumerate(schedule, 1):
        key = budget.record_key(candidate)
        parameters = pool[candidate]
        saved = key in records
        if saved:
            record = records[key]
        else:
            record = _screen(modifier, ctx, keyword, kl, budget, parameters, points)
            record["parameters"] = parameters.to_dict()
        point = _read_record(key, record, candidate, parameters, budget, points)
        if point is not None:
            points.append(point)
        if not saved:
            study.set_user_attr(key, record)
            status = record["status"]
            if status == "invalid":
                detail = f"non-finite {record['phase']}"
            else:
                generation = (
                    f"matches={record['matches']}/{record['evaluated']}"
                    if record["evaluated"]
                    else "generation skipped"
                )
                detail = (
                    f"KL={record['kl']:.4g}, {generation} "
                    f"({budget.keyword_count} planned)"
                )
            print(
                f"* Stage {budget.round_name} {position}/{len(schedule)} "
                f"(candidate {candidate + 1}): {status}, {detail}. "
                f"elapsed {format_duration(time.perf_counter() - start)}"
            )
    if not points:
        raise ValueError(
            f"TurboARA stage {budget.round_name} has no finite candidates."
        )
    return _rank(points, budget.promotions)


def select_finalists(
    study: optuna.Study,
    modifier: TurboARA,
    ctx: Context,
    evaluator: Evaluator,
    *,
    n_candidates: int,
    decode_identity: dict[str, Any] | None = None,
) -> list[Parameters]:
    """Return parameters selected by two independent, resumable screening rounds."""
    if type(n_candidates) is not int or n_candidates < 1:
        raise ValueError("TurboARA requires a positive candidate count.")
    keyword, kl = _scorers(study, evaluator)
    seed = ctx.get_model().settings.seed
    if seed is None:
        raise ValueError("TurboARA screening requires the resolved run seed.")
    if not modifier.capture_prompt_digest:
        raise ValueError("TurboARA screening requires the captured prompt identity.")
    budgets = _budgets(modifier, ctx, keyword, kl, n_candidates)
    pool = _candidate_pool(modifier, ctx, n_candidates, seed)
    if decode_identity is None:
        decode_identity = decode_profile(ctx.get_model())
    manifest = _manifest(
        modifier, ctx, keyword, kl, budgets, pool, seed, decode_identity
    )
    all_attrs = study.user_attrs
    locked = "fixed_schedule_parameters" in all_attrs or bool(study.trials)
    attrs = {key: value for key, value in all_attrs.items() if key.startswith(_PREFIX)}
    if attrs:
        try:
            matches = _canonical(attrs.get(_MANIFEST)) == _canonical(manifest)
        except (ValueError, TypeError):
            matches = False
        if not matches:
            raise ValueError("TurboARA screening settings or dataset identity changed.")
        if any(
            key != _MANIFEST and not key.startswith((f"{_PREFIX}A/", f"{_PREFIX}B/"))
            for key in attrs
        ):
            raise ValueError("Invalid TurboARA screening journal schema.")
    elif locked:
        raise ValueError("Full TurboARA trials require a complete screening journal.")
    else:
        study.set_user_attr(_MANIFEST, manifest)

    first, second = budgets
    schedule = list(range(n_candidates))
    records = _round_records(attrs, schedule, first)
    if locked and len(records) != len(schedule):
        raise ValueError("Full TurboARA trials require completed stage A screening.")
    if len(records) != n_candidates and any(
        key.startswith(f"{_PREFIX}B/") for key in attrs
    ):
        raise ValueError(
            "TurboARA stage B records require completed stage A screening."
        )
    survivors = _run_round(
        study, modifier, ctx, keyword, kl, first, pool, schedule, records
    )
    records = _round_records(attrs, survivors, second)
    if locked and len(records) != len(survivors):
        raise ValueError("Full TurboARA trials require completed stage B screening.")
    finalists = _run_round(
        study, modifier, ctx, keyword, kl, second, pool, survivors, records
    )
    print(
        f"[magenta]TurboARA selected {len(finalists)} candidates for full evaluation.[/]"
    )
    return [pool[candidate] for candidate in finalists]
