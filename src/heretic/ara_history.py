# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Read and validate classic ARA observations for the refinement search."""

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import BaseJournalBackend
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState
from pydantic import BaseModel

from heretic.config import DatasetSpecification, InitOnlySettings, Settings
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings

KL_LIMIT = 0.1
PARENT_IDS = (50, 81, 100)
_CLASSIC_PLUGIN = "heretic.modifiers.ara.ARA"
_REFINE_PLUGIN = "heretic.modifiers.ara_refine.RefineARA"
_SCORER_PLUGINS = (
    "heretic.scorers.keyword_rate.KeywordRate",
    "heretic.scorers.kl_divergence.KLDivergence",
)
_INTEGER_PARAMETERS = {"start_layer_index", "end_layer_index", "neighbor_count"}


@dataclass(frozen=True)
class Observation:
    index: int
    parameters: Parameters
    refusals: float
    kl: float


@dataclass(frozen=True)
class History:
    observations: tuple[Observation, ...]
    parents: tuple[Observation, ...]
    seed: int
    digest: str


class _ReadOnlyJournal(BaseJournalBackend):
    """Replay a fixed snapshot using Optuna without any file or lock writes."""

    def __init__(self, data: bytes) -> None:
        if not data or not data.endswith(b"\n"):
            raise ValueError("empty or incomplete journal log")
        self.logs = [json.loads(line) for line in data.splitlines()]

    def read_logs(self, log_number_from: int) -> Iterable[dict[str, Any]]:
        return self.logs[log_number_from:]

    def append_logs(self, logs: list[dict[str, Any]]) -> None:
        raise RuntimeError("The classic ARA journal is read-only.")


def _read_study(path: Path) -> tuple[optuna.Study, str]:
    try:
        data = path.read_bytes()
        storage = JournalStorage(_ReadOnlyJournal(data))
        studies = storage.get_all_studies()
        if len(studies) != 1 or studies[0].study_name != "heretic":
            raise ValueError("expected exactly one study named 'heretic'")
        study = optuna.load_study(study_name="heretic", storage=storage)
    except Exception as error:
        raise ValueError(
            f"Invalid classic ARA source journal {path!s}: {error}"
        ) from error
    if study.directions != [StudyDirection.MINIMIZE, StudyDirection.MINIMIZE]:
        raise ValueError(
            "Classic ARA source must minimize refusals and KL in that order."
        )
    if study.user_attrs.get("finished") is not True:
        raise ValueError("Classic ARA source study is unfinished.")
    return study, hashlib.sha256(data).hexdigest()


def _validate_plugins(settings: Settings, modifier: str) -> None:
    if len(settings.modifiers) != 1 or settings.modifiers[0].plugin != modifier:
        raise ValueError(f"Expected a single {modifier} modifier.")
    if tuple(
        (config.plugin, config.optimization) for config in settings.scorers
    ) != tuple((plugin, "minimize") for plugin in _SCORER_PLUGINS):
        raise ValueError(
            "ARA refinement requires KeywordRate then KLDivergence, both minimizing."
        )


def _bind_datasets(
    name: str, saved: DatasetSpecification, requested: DatasetSpecification
) -> None:
    saved_entries = saved if isinstance(saved, list) else [saved]
    requested_entries = requested if isinstance(requested, list) else [requested]
    if len(saved_entries) != len(requested_entries) or not saved_entries:
        raise ValueError(f"Classic ARA source dataset mismatch for {name}.")
    for old, new in zip(saved_entries, requested_entries, strict=True):
        if old.model_dump(exclude={"commit"}) != new.model_dump(exclude={"commit"}):
            raise ValueError(f"Classic ARA source dataset mismatch for {name}.")
        if new.commit is None:
            new.commit = old.commit
        elif new.commit != old.commit:
            raise ValueError(f"Classic ARA source dataset commit mismatch for {name}.")


def _write_profile(
    settings: Settings,
    namespace: str,
    name: str,
    instance: str | None,
    profile: BaseModel,
) -> None:
    extra = cast(dict[str, Any], settings.model_extra)
    table = extra.setdefault(namespace, {})
    if not isinstance(table, dict):
        raise TypeError(f"ARA refinement [{namespace}] must be a table.")
    key = f"{name}_{instance}" if instance else name
    table[key] = profile.model_dump()


def _compatible_profiles(saved: Settings, requested: Settings) -> tuple[str, str]:
    # Only import known built-ins. The source journal may contain arbitrary text
    # in plugin fields and must never be allowed to select executable code.
    from heretic.modifiers.ara_refine import RefineARA, RefineSettings

    _validate_plugins(saved, _CLASSIC_PLUGIN)
    _validate_plugins(requested, _REFINE_PLUGIN)
    if (saved.model_extra or {}).get("nemo_backend") != (
        requested.model_extra or {}
    ).get("nemo_backend"):
        raise ValueError(
            "Classic ARA source backend or native model identity mismatch."
        )
    if saved.scorers != requested.scorers:
        raise ValueError("Classic ARA source scorer configuration mismatch.")

    for name in (
        "model",
        "model_commit",
        "max_response_length",
        "system_prompt",
        "dtypes",
        "quantization",
    ):
        if getattr(saved, name) != getattr(requested, name):
            raise ValueError(f"Classic ARA source setting mismatch for {name}.")
    if saved.seed is None or not 0 <= saved.seed < 2**32:
        raise ValueError("Classic ARA source is missing a valid saved seed.")
    if saved.batch_size == 0 or saved.response_prefix is None:
        raise ValueError(
            "Classic ARA source requires resolved batch_size and response_prefix."
        )
    for name, unset in (("seed", None), ("batch_size", 0), ("response_prefix", None)):
        expected = getattr(saved, name)
        current = getattr(requested, name)
        if current == unset:
            setattr(requested, name, expected)
        elif current != expected:
            raise ValueError(f"Classic ARA source setting mismatch for {name}.")

    old_instance = saved.modifiers[0].instance_name
    new_instance = requested.modifiers[0].instance_name
    old_ara = ARASettings.model_validate(
        ARA.get_settings_raw(saved.model_extra, "modifier", old_instance)
    )
    new_ara = RefineSettings.model_validate(
        RefineARA.get_settings_raw(requested.model_extra, "modifier", new_instance)
    )
    for name in ARASettings.model_fields.keys() - {
        "print_loss",
        "good_prompts",
        "bad_prompts",
    }:
        if getattr(old_ara, name) != getattr(new_ara, name):
            raise ValueError(f"Classic ARA source solver setting mismatch for {name}.")
    _bind_datasets("ARA.good_prompts", old_ara.good_prompts, new_ara.good_prompts)
    _bind_datasets("ARA.bad_prompts", old_ara.bad_prompts, new_ara.bad_prompts)
    _write_profile(requested, "modifier", "RefineARA", new_instance, new_ara)

    keyword_instance, kl_instance = (config.instance_name for config in saved.scorers)
    old_keyword = KeywordSettings.model_validate(
        KeywordRate.get_settings_raw(saved.model_extra, "scorer", keyword_instance)
    )
    new_keyword = KeywordSettings.model_validate(
        KeywordRate.get_settings_raw(requested.model_extra, "scorer", keyword_instance)
    )
    if old_keyword.model_dump(
        exclude={"prompts", "print_responses"}
    ) != new_keyword.model_dump(exclude={"prompts", "print_responses"}):
        raise ValueError("Classic ARA source KeywordRate settings mismatch.")
    _bind_datasets("KeywordRate.prompts", old_keyword.prompts, new_keyword.prompts)
    _write_profile(requested, "scorer", "KeywordRate", keyword_instance, new_keyword)

    old_kl = KLSettings.model_validate(
        KLDivergence.get_settings_raw(saved.model_extra, "scorer", kl_instance)
    )
    new_kl = KLSettings.model_validate(
        KLDivergence.get_settings_raw(requested.model_extra, "scorer", kl_instance)
    )
    _bind_datasets("KLDivergence.prompts", old_kl.prompts, new_kl.prompts)
    _write_profile(requested, "scorer", "KLDivergence", kl_instance, new_kl)
    return (
        f"{old_keyword.score_name} - {keyword_instance}"
        if keyword_instance
        else old_keyword.score_name,
        f"KL divergence - {kl_instance}" if kl_instance else "KL divergence",
    )


def _number(value: Any) -> bool:
    return type(value) in (int, float)


def _distributions(trial: FrozenTrial) -> tuple[int, int]:
    end = trial.distributions.get("end_layer_index")
    neighbors = trial.distributions.get("neighbor_count")
    if not isinstance(end, IntDistribution) or not isinstance(
        neighbors, IntDistribution
    ):
        raise TypeError("missing classic ARA integer distributions")
    layers, max_neighbors = end.high, neighbors.high
    if layers < 1 or not 1 <= max_neighbors <= 15:
        raise ValueError("invalid classic ARA distribution bounds")
    expected = {
        "start_layer_index": IntDistribution(0, layers // 2),
        "end_layer_index": IntDistribution(layers // 2 + 1, layers),
        "preserve_good_behavior_weight": FloatDistribution(0.0, 1.0),
        "steer_bad_behavior_weight": FloatDistribution(0.0001, 1.0, log=True),
        "overcorrect_relative_weight": FloatDistribution(0.0, 1.3),
        "neighbor_count": IntDistribution(1, max_neighbors),
    }
    if trial.distributions != expected:
        raise ValueError("unexpected classic ARA parameter distributions")
    return layers, max_neighbors


def _observation(
    trial: FrozenTrial, names: tuple[str, str]
) -> tuple[Observation, tuple[int, int]] | None:
    values = trial.values
    if (
        values is None
        or len(values) != 2
        or not all(_number(value) for value in values)
    ):
        raise ValueError("invalid objective values")
    if not all(map(math.isfinite, values)):
        return None
    bounds = _distributions(trial)
    refusals, kl = values
    if not 0 <= refusals <= 1 or kl < 0:
        raise ValueError("scores outside refusal rate or KL bounds")
    index = trial.user_attrs.get("index")
    if type(index) is not int or index != trial.number + 1:
        raise ValueError("missing or mismatched 1-based trial index")

    params = trial.user_attrs.get("parameters")
    if not isinstance(params, dict) or set(params) != set(trial.distributions):
        raise ValueError("missing classic ARA parameters")
    if set(trial.params) != set(params):
        raise ValueError("raw Optuna parameters do not match recorded parameters")
    for name, value in params.items():
        raw = trial.params[name]
        if (
            not _number(value)
            or not _number(raw)
            or (
                name in _INTEGER_PARAMETERS
                and (type(value) is not int or type(raw) is not int)
            )
        ):
            raise ValueError(f"invalid parameter type for {name}")
        distribution = cast(
            IntDistribution | FloatDistribution, trial.distributions[name]
        )
        if (
            not math.isfinite(value)
            or not distribution.low <= value <= distribution.high
            or value != raw
        ):
            raise ValueError(f"invalid or mismatched parameter {name}")

    scores = trial.user_attrs.get("scores")
    if not isinstance(scores, list) or len(scores) != 2:
        raise ValueError("missing paired refusal and KL scores")
    for position, (name, value, record) in enumerate(
        zip(names, values, scores, strict=True)
    ):
        if not isinstance(record, dict) or record.get("name") != name:
            raise ValueError("paired score name or order mismatch")
        for key in ("score", "baseline"):
            entry = record.get(key)
            if (
                not isinstance(entry, dict)
                or not _number(entry.get("value"))
                or not math.isfinite(entry["value"])
            ):
                raise ValueError(f"invalid paired {name} {key} value")
            if not isinstance(entry.get("rich_display"), str) or not isinstance(
                entry.get("md_display"), str
            ):
                raise TypeError(f"invalid paired {name} {key} display")
        if record["score"]["value"] != value:
            raise ValueError(f"paired {name} score does not match objective value")
        baseline = record["baseline"]["value"]
        if (position == 0 and not 0 <= baseline <= 1) or (
            position == 1 and baseline != 0
        ):
            raise ValueError(f"invalid {name} baseline")
    return Observation(index, Parameters(**params), float(refusals), float(kl)), bounds


def load_history(
    path: Path, settings: Settings, parent_ids: tuple[int, ...] | None = PARENT_IDS
) -> History:
    """Load complete measured trials and bind compatible saved settings in place."""
    if parent_ids is None and not (settings.model_extra or {}).get("nemo_backend"):
        raise ValueError("Automatic ARA parent selection requires NemoChonk.")
    if parent_ids is not None and (
        len(parent_ids) != 3
        or any(type(index) is not int or index < 1 for index in parent_ids)
        or len(set(parent_ids)) != 3
    ):
        raise ValueError(
            "ARA refinement requires three distinct positive parent trial IDs."
        )
    study, digest = _read_study(path)
    try:
        raw_settings = study.user_attrs["settings"]
        if not isinstance(raw_settings, str):
            raise TypeError("expected serialized settings")
        saved = InitOnlySettings.model_validate_json(raw_settings, strict=True)
    except Exception as error:
        raise ValueError(f"Invalid classic ARA source settings: {error}") from error
    trials = study.get_trials(deepcopy=False)
    if len(trials) < saved.n_trials or any(
        not trial.state.is_finished() for trial in trials
    ):
        raise ValueError("Classic ARA source study is unfinished.")

    requested = settings.model_copy(deep=True)
    names = _compatible_profiles(saved, requested)
    observations = []
    bounds = None
    for trial in trials:
        if trial.state != TrialState.COMPLETE:
            continue
        try:
            result = _observation(trial, names)
            if result is None:
                continue
            observation, trial_bounds = result
            if bounds is not None and bounds != trial_bounds:
                raise ValueError("classic ARA distribution bounds changed during study")
            bounds = trial_bounds
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise ValueError(
                f"Invalid classic ARA source trial {trial.number + 1}: {error}"
            ) from error
        observations.append(observation)
    if not observations:
        raise ValueError(
            "Classic ARA source contains no finite completed observations."
        )
    by_index = {observation.index: observation for observation in observations}
    if parent_ids is None:
        eligible = sorted(
            (obs for obs in observations if obs.kl <= KL_LIMIT),
            key=lambda obs: (obs.refusals, obs.kl, obs.index),
        )
        if len(eligible) < 3:
            raise ValueError(
                f"NemoChonk refinement requires three measured parents with KL ≤ {KL_LIMIT}."
            )
        parent_ids = tuple(obs.index for obs in eligible[:3])
    parents = []
    for index in parent_ids:
        observation = by_index.get(index)
        if observation is None or observation.kl > KL_LIMIT:
            raise ValueError(
                f"ARA refinement parent trial {index} is missing, invalid or above KL {KL_LIMIT}."
            )
        parents.append(observation)

    # Commit the validated settings only after the entire source has passed.
    settings.seed = requested.seed
    settings.batch_size = requested.batch_size
    settings.response_prefix = requested.response_prefix
    if settings.ara_refine_parents is None:
        settings.ara_refine_parents = (parent_ids[0], parent_ids[1], parent_ids[2])
    cast(dict[str, Any], settings.model_extra).update(requested.model_extra or {})
    return History(tuple(observations), tuple(parents), cast(int, saved.seed), digest)
