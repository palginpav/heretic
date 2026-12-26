# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys

# Enable expandable segments to reduce memory fragmentation on multi-GPU setups.
if (
    "PYTORCH_ALLOC_CONF" not in os.environ
    and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
):
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# Silence warning spam from PyTorch's C++ logging.
if "TORCH_CPP_LOG_LEVEL" not in os.environ:
    os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

# Ensure standard output/error use UTF-8 instead of system default charmap (e.g. cp1252 on Windows).
for stream in (sys.stdout, sys.stderr):
    if (
        hasattr(stream, "reconfigure")
        and (getattr(stream, "encoding", "") or "").lower() != "utf-8"
    ):
        stream.reconfigure(encoding="utf-8")  # type: ignore


from .config import Settings


def _is_help_invocation() -> bool:
    args = sys.argv[1:]
    return "-h" in args or "--help" in args


# Parse and handle CLI help before importing heavyweight ML/runtime dependencies.
if _is_help_invocation():
    Settings()


import hashlib
import json
import logging
import math
import random
import re
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from importlib.metadata import version
from os.path import commonprefix
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import huggingface_hub
import IPython
import lm_eval
import numpy as np
import optuna
import questionary
import rich.traceback
import torch
import transformers
from huggingface_hub import HfApi, ModelCard, ModelCardData
from lm_eval.models.huggingface import HFLM
from optuna import Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, TrialState, create_trial
from pydantic import ValidationError
from questionary import Choice, Style
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from .config import (
    DatasetSpecification,
    ExportStrategy,
    QuantizationMethod,
)
from .evaluator import Evaluator
from .model import QUOKKA_MODE_ENV, Model, get_model_class, quokka_mode
from .modifier import (
    ensure_fixed_schedule,
    load_and_init_modifiers,
    remaining_fixed_slots,
)
from .plugin import Context, is_builtin_plugin
from .progress import work_status
from .reproduce import (
    check_environment,
    collect_reproducibles,
    load_reproduction_information,
)
from .system import empty_cache, get_accelerator_info
from .utils import (
    ask_if_unset,
    format_dataset_specification,
    format_duration,
    format_exception,
    get_file_sha256,
    get_readme_intro,
    is_dataset_specification_reproducible,
    is_hf_path,
    load_prompts,
    print,
    print_memory_usage,
    upload_reproduce_folder,
)
from .v100 import require_v100

if TYPE_CHECKING:
    from .ara_history import History
    from .ara_refine_search import RefineSampler
    from .modifiers.ara import Parameters as ARAParameters
    from .modifiers.spar_opt import Parameters as SparOptParameters
    from .modifiers.spar_opt import SparOpt
    from .nemo_model import NemoModel

_SPAR_PLUGIN = "heretic.modifiers.sparbliteration.Sparbliteration"
_SPAR_OPT_PLUGIN = "heretic.modifiers.spar_opt.SparOpt"
_ARA_PROFILES = {
    "heretic.modifiers.ara_accel.FastARA": "fast",
    "heretic.modifiers.ara_accel.TurboARA": "turbo",
    "heretic.modifiers.ara_refine.RefineARA": "refine",
}


def _ara_mode(settings: Settings) -> str | None:
    modifiers = getattr(settings, "modifiers", ())
    if len(modifiers) == 1:
        return _ARA_PROFILES.get(modifiers[0].plugin)
    return None


def _batch_probes(limit: int, accelerated: bool) -> list[int]:
    sizes = {1 << n for n in range(limit.bit_length())}
    if accelerated:
        # Include sizes that avoid an extra tiny fourth decode batch, and
        # measure the tails needed to estimate the full 100-prompt workload.
        sizes.update((34, 40, 50, 100))
        sizes = {size for size in sizes if size <= min(limit, 100)}
        sizes.update({100 % size for size in sizes} - {0})
    return sorted(sizes)


def _best_ara_batch(seconds: dict[int, float]) -> int:
    def cost(size: int) -> float:
        full, tail = divmod(100, size)
        return full * seconds[size] + (seconds.get(tail, math.inf) if tail else 0)

    return min(seconds, key=cost)


def _uses_sparbliteration(settings: Settings) -> bool:
    return any(config.plugin == _SPAR_PLUGIN for config in settings.modifiers)


def _uses_spar_opt(settings: Settings) -> bool:
    return any(
        config.plugin == _SPAR_OPT_PLUGIN
        for config in getattr(settings, "modifiers", ())
    )


def _checkpoint_model_key(model: str) -> str:
    return "".join(c if (c.isalnum() or c in ["_", "-"]) else "--" for c in model)


def _classic_checkpoint_key(settings: Settings) -> str:
    model_key = _checkpoint_model_key(settings.model)
    if (getattr(settings, "model_extra", None) or {}).get("nemo_backend"):
        model_key += "--nemo-1catrt"
    return model_key


def _study_checkpoint_file(settings: Settings) -> str:
    model_key = _classic_checkpoint_key(settings)
    # Keep existing ARA checkpoint paths and disambiguate Sparbliteration
    # even when using a custom configuration in the ordinary directory.
    if _uses_spar_opt(settings):
        model_key += (
            "--spar-opt"
            if settings.spar_opt_kl_limit is None
            else "--spar-opt-balanced"
        )
    elif _uses_sparbliteration(settings):
        model_key += "--sparbliteration"
    elif mode := _ara_mode(settings):
        model_key += f"--ara-{mode}"
    return os.path.join(settings.study_checkpoint_dir, model_key + ".jsonl")


def _refine_source_path(settings: Settings, checkpoint: str) -> Path:
    source = Path(
        settings.ara_refine_source
        or (Path("checkpoints") / (_classic_checkpoint_key(settings) + ".jsonl"))
    ).resolve()
    target = Path(checkpoint).resolve()
    if source == target or (
        target.exists() and source.exists() and target.samefile(source)
    ):
        raise ValueError(
            "ARA refinement source and target checkpoint must be different files."
        )
    return source


def _refine_search_identity(history: "History") -> dict[str, Any]:
    from .ara_history import KL_LIMIT

    return {
        "version": 1,
        "source_digest": history.digest,
        "parents": [parent.index for parent in history.parents],
        "kl_limit": KL_LIMIT,
        "seed": history.seed,
    }


def _validate_refine_trials(
    study: optuna.Study,
    history: "History",
    sampler: "RefineSampler",
    objective_names: list[str],
) -> None:
    from .ara_history import KL_LIMIT
    from .ara_refine_search import arm_for_slot, terminal_trials

    attempted = {
        tuple(sorted(obs.parameters.to_dict().items())) for obs in history.observations
    }
    terminals = {trial.number for trial in terminal_trials(study)}
    slot = 0
    for trial in study.get_trials(deepcopy=False):
        attrs = trial.user_attrs
        terminal = trial.number in terminals
        arm = arm_for_slot(slot, history)
        try:
            if (terminal or "refine_arm" in attrs) and attrs.get("refine_arm") != arm:
                raise ValueError("unexpected arm allocation")
            if (terminal or "index" in attrs) and (
                type(attrs.get("index")) is not int
                or attrs["index"] != trial.number + 1
            ):
                raise ValueError("invalid display trial index")
            # Optuna commits FAIL even if a reload or suggest_* call raises
            # before we have an edit to record. Charge this slot, but never
            # treat the unfinished proposal as an evaluation.
            if trial.state == TrialState.FAIL and "parameters" not in attrs:
                if (
                    "refine_parameters_digest" in attrs
                    or "scores" in attrs
                    or "refine_rejected_kl" in attrs
                    or trial.values is not None
                    or trial.constraints
                ):
                    raise ValueError("incomplete proposal with saved evaluation data")
                sampler.validate_parameters(trial.params, arm, partial=True)
                if trial.distributions != {
                    key: sampler.distributions[key] for key in trial.params
                }:
                    raise ValueError("partial parameter distributions changed")
            elif terminal or "parameters" in attrs:
                params = attrs.get("parameters")
                if not isinstance(params, dict) or params != trial.params:
                    raise ValueError("sampled parameters differ from saved edit")
                sampler.validate_parameters(params, arm)
                if trial.distributions != sampler.distributions:
                    raise ValueError("classic parameter distributions changed")
                if (terminal or "refine_parameters_digest" in attrs) and (
                    attrs.get("refine_parameters_digest") != _parameters_digest(params)
                ):
                    raise ValueError("parameter identity changed")
                if terminal:
                    key = tuple(sorted(params.items()))
                    if key in attempted:
                        raise ValueError("duplicate historical or new attempted edit")
                    attempted.add(key)
            if trial.state == TrialState.COMPLETE:
                refusals, kl = _refine_score_values(trial, objective_names, KL_LIMIT)
                if trial.values != [refusals, kl] or trial.constraints != {
                    "kl": kl - KL_LIMIT
                }:
                    raise ValueError("invalid score or constraint identity")
                if "refine_rejected_kl" in attrs:
                    raise ValueError("complete trial marked as KL-rejected")
            elif terminal and "refine_rejected_kl" in attrs:
                kl = attrs["refine_rejected_kl"]
                if (
                    trial.state != TrialState.PRUNED
                    or type(kl) not in (int, float)
                    or not math.isfinite(kl)
                    or kl <= KL_LIMIT
                    or trial.values is not None
                    or trial.constraints != {"kl": kl - KL_LIMIT}
                    or "scores" in attrs
                ):
                    raise ValueError("invalid KL-only rejection")
            elif trial.state == TrialState.FAIL and (
                "scores" in attrs or trial.values is not None
            ):
                raise ValueError("failed trial has objective scores")
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise ValueError(
                f"Invalid ARA refinement trial {trial.number + 1}: {error}"
            ) from error
        if terminal:
            slot += 1


def _refine_score_values(
    trial: FrozenTrial, names: list[str], limit: float
) -> tuple[float, float]:
    records = trial.user_attrs.get("scores")
    if not isinstance(records, list) or [record["name"] for record in records] != names:
        raise ValueError("Invalid ARA refinement scores.")
    refusals, kl = (record["score"]["value"] for record in records)
    if (
        type(refusals) not in (int, float)
        or type(kl) not in (int, float)
        or not math.isfinite(refusals)
        or not math.isfinite(kl)
        or not 0 <= refusals <= 1
        or not 0 <= kl <= limit
    ):
        raise ValueError(
            f"ARA refinement requires finite scores and KL ≤ {limit} for export."
        )
    return refusals, kl


def _validate_checkpoint_identity(saved: str | None, requested: Settings) -> None:
    backend = (getattr(requested, "model_extra", None) or {}).get("nemo_backend")
    requested_isolated = (
        backend
        or _uses_sparbliteration(requested)
        or _uses_spar_opt(requested)
        or _ara_mode(requested)
    )
    if saved is None:
        if requested_isolated:
            raise ValueError(
                "Checkpoint has no recorded settings. Use a separate study_checkpoint_dir."
            )
        return
    stored = json.loads(saved)
    if stored.get("nemo_backend") != backend:
        raise ValueError("Checkpoint backend or native model identity changed.")
    isolated = any(
        config.get("plugin") in {_SPAR_PLUGIN, _SPAR_OPT_PLUGIN, *_ARA_PROFILES}
        for config in stored.get("modifiers", [])
    )
    if isolated or requested_isolated:
        restored = Settings.model_validate_init_only(stored, requested)
        if backend and (
            restored.scorers != requested.scorers
            or restored.batch_size != 1
            or restored.response_prefix != requested.response_prefix
            or restored.quantization != QuantizationMethod.NONE
            or restored.seed is None
        ):
            raise ValueError("NemoChonk checkpoint has incompatible settings.")
        if (
            restored.modifiers != requested.modifiers
            or restored.model != requested.model
        ):
            raise ValueError(
                "Checkpoint belongs to another model or modifier. "
                "Use a separate study_checkpoint_dir."
            )
        if (
            _uses_spar_opt(requested)
            and restored.spar_opt_kl_limit != requested.spar_opt_kl_limit
        ):
            raise ValueError(
                "SparOpt search or KL limit changed. Use a fresh study_checkpoint_dir."
            )


def _terminal_trial_count(study: optuna.Study) -> int:
    return len(
        study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.FAIL))
    )


def _parameters_digest(data: dict[str, Any]) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_spar_opt_history(
    study: optuna.Study,
    modifier: "SparOpt",
    objective_names: list[str],
    kl_limit: float | None = None,
) -> None:
    """Check persisted trial records without repeating the global support search."""
    completed = 0
    for trial in study.get_trials(deepcopy=False):
        attrs = trial.user_attrs
        try:
            if (
                kl_limit is None
                and trial.number == 0
                and trial.system_attrs.get("fixed_params") != modifier.initial_params
            ):
                raise ValueError("the initial reference trial differs")
            if kl_limit is not None:
                from .spar_search import policy_for_slot

                policy = policy_for_slot(completed)
                if trial.state in (TrialState.COMPLETE, TrialState.FAIL):
                    completed += 1
                    if attrs.get("spar_opt_policy") != policy:
                        raise ValueError("unexpected policy allocation")
                if trial.params.get("policy", policy) != policy:
                    raise ValueError("sampled policy differs from assigned policy")
            if "index" in attrs and (
                type(attrs["index"]) is not int or attrs["index"] != trial.number + 1
            ):
                raise ValueError("invalid trial index")
            data = attrs.get("parameters")
            fingerprint = attrs.get("spar_opt_parameters_digest")
            if "parameters" in attrs:
                if not isinstance(data, dict):
                    raise ValueError("invalid parameter record")
                parameters = modifier.parameters_class.from_dict(data)
                sampled = parameters.to_dict()
                del sampled["selected_columns"]
                del sampled["support_digest"]
                if sampled != trial.params:
                    raise ValueError("sampled parameters differ from the stored edit")
                if (
                    "spar_opt_parameters_digest" in attrs
                    and fingerprint != _parameters_digest(data)
                ):
                    raise ValueError("stored edit identity digest differs")
            elif "spar_opt_parameters_digest" in attrs:
                raise ValueError("edit identity digest without parameters")
            if trial.state == TrialState.COMPLETE:
                if data is None or fingerprint is None or attrs.get("index") is None:
                    raise ValueError("missing trial identity")
                if data["selected_columns"] == 0 or "spar_opt_invalid" in attrs:
                    raise ValueError("invalid edit marked complete")
                records = attrs["scores"]
                scores = {
                    record["name"]: record["score"]["value"] for record in records
                }
                if (
                    trial.values != [scores[name] for name in objective_names]
                    or not all(math.isfinite(value) for value in scores.values())
                    or len(scores) != len(records)
                    or not all(
                        isinstance(record["score"]["rich_display"], str)
                        for record in records
                    )
                ):
                    raise ValueError("stored score records differ from the objectives")
                if kl_limit is not None and (
                    trial.values is None
                    or attrs.get("spar_opt_feasible")
                    is not (trial.values[1] <= kl_limit)
                    or trial.constraints != {"kl": trial.values[1] - kl_limit}
                ):
                    raise ValueError("stored KL eligibility differs from the score")
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                f"SparOpt checkpoint trial {trial.number} has malformed history: {error}. "
                "Use a fresh study_checkpoint_dir."
            ) from error


def _prepare_spar_opt_study(
    study: optuna.Study,
    modifier: "SparOpt",
    evaluator: Evaluator,
    model: Model,
    *,
    existing: bool,
    kl_limit: float | None = None,
) -> None:
    from .ara_search import evaluation_digest
    from .quokka_kernels import decode_profile

    identities = {
        "spar_opt_capture_digest": modifier.capture_digest,
        "spar_opt_evaluation_digest": evaluation_digest(evaluator),
        "spar_opt_decode_profile": decode_profile(model),
    }
    if kl_limit is not None:
        identities["spar_opt_search"] = {"version": 1, "kl_limit": kl_limit}
    if existing:
        for key, identity in identities.items():
            if study.user_attrs.get(key) != identity:
                raise ValueError(
                    f"SparOpt {key.removeprefix('spar_opt_').replace('_', ' ')} changed. "
                    "Use a fresh study_checkpoint_dir."
                )
        if study.directions != evaluator.get_objective_directions():
            raise ValueError(
                "SparOpt objective directions changed. Use a fresh study_checkpoint_dir."
            )
        _validate_spar_opt_history(
            study, modifier, evaluator.get_objective_names(), kl_limit
        )
    else:
        for key, identity in identities.items():
            study.set_user_attr(key, identity)


def obtain_export_strategy(
    settings: Settings,
    model: Model,
) -> ExportStrategy | None:
    """
    Gets the export strategy from settings or prompts the user.
    Provides info to the user if the model is quantized on memory use.
    Returns an export strategy, or None if cancelled.
    """

    if (
        settings.quantization == QuantizationMethod.BNB_4BIT
        and settings.export_strategy is None
    ):
        print()
        print(
            "The model was loaded with quantization. Merging requires reloading the base model."
        )
        print(
            "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]"
        )
        print("[yellow]This can lead to system freezes if you run out of memory.[/]")

        try:
            # Estimate memory requirements by loading the model structure on the "meta" device.
            # This doesn't consume actual RAM but allows us to inspect the parameter count/dtype.
            #
            # Suppress warnings during meta device loading (e.g., "Some weights were not initialized").
            # These are expected and harmless since we're only inspecting model structure, not running inference.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                    if settings.model in model.trusted_models
                    else None,
                    **model.revision_kwargs,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]Estimated RAM required (excluding overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            # Fallback if meta loading fails (e.g. owing to custom model code
            # or bitsandbytes quantization config issues on the meta device).
            print(
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]"
            )
            print(
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]"
            )

        print()

    return ask_if_unset(
        settings.export_strategy,
        questionary.select(
            "How do you want to export the model?",
            choices=[
                Choice(
                    title="Merge the LoRA and export the full model"
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (requires sufficient RAM)"
                    ),
                    value=ExportStrategy.MERGE,
                ),
                Choice(
                    title="Export the LoRA only (can be merged later)",
                    value=ExportStrategy.ADAPTER,
                ),
            ],
            style=Style([("highlighted", "reverse")]),
        ),
    )


def run():
    with ExitStack() as resources:
        _run(resources)


def _run(resources: ExitStack) -> None:
    # Modified "Pagga" font from https://budavariam.github.io/asciiart-text/
    print(f"[cyan]█░█░█▀▀░█▀▄░█▀▀░▀█▀░█░█▀▀[/]  v{version('heretic-llm')}")
    print(
        "[cyan]█▀█░█▀▀░█▀▄░█▀▀░░█░░█░█░░[/]  [blue underline]https://heretic-project.org[/]"
    )
    print(
        "[cyan]▀░▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀▀▀[/]  [blue underline]https://github.com/p-e-w/heretic[/]"
    )
    print()

    if (
        # There is at least one argument (argv[0] is the program name).
        len(sys.argv) > 1
        # Heretic is being invoked in standard (model processing) mode.
        and "--collect-reproducibles" not in sys.argv
        and "--reproduce" not in sys.argv
        # No model has been explicitly provided.
        and "--model" not in sys.argv
        # The last argument is a parameter value rather than a flag (such as "--help").
        and not sys.argv[-1].startswith("-")
    ):
        # Assume the last argument is the model.
        sys.argv.insert(-1, "--model")

    # Work around the "model" argument being required
    # when Heretic is invoked in a non-processing mode.
    if (
        "--collect-reproducibles" in sys.argv or "--reproduce" in sys.argv
    ) and "--model" not in sys.argv:
        sys.argv.extend(["--model", ""])

    nemo = os.environ.get("HERETIC_NEMO") == "1"
    try:
        # The required argument "model" must be provided by the user,
        # either on the command line or in the configuration file.
        settings = Settings()
    except ValidationError as error:
        if nemo:
            raise
        print(f"[red]Configuration contains [bold]{error.error_count()}[/] errors:[/]")

        for error_details in error.errors():
            print(
                f"[bold]{error_details['loc'][0]}[/]: [yellow]{error_details['msg']}[/]"
            )

        print()
        print(
            "Run [bold]heretic --help[/] or see [bold]config.default.toml[/] for details about configuration parameters."
        )
        return

    if nemo:
        from .nemo_cli import configure_nemo

        configure_nemo(settings)
    profile = quokka_mode(settings.model)
    if os.environ.get(QUOKKA_MODE_ENV) and profile is None:
        raise RuntimeError(
            "Quokka profiles require run.sh and the trusted local Quokka on V100."
        )
    if profile and (
        settings.collect_reproducibles is not None or settings.reproduce is not None
    ):
        raise RuntimeError(
            "Quokka profiles cannot be combined with reproducibility modes."
        )
    benchmark_mode = profile in ("benchmark", "benchmark-long")
    requested_ara = os.environ.get("HERETIC_ARA_MODE")
    if requested_ara and (requested_ara != _ara_mode(settings) or benchmark_mode):
        raise RuntimeError(
            "The requested ARA mode requires its matching modifier without a benchmark."
        )
    refine = _ara_mode(settings) == "refine"
    if any(
        _ARA_PROFILES.get(config.plugin) == "refine"
        for config in getattr(settings, "modifiers", ())
    ) and (
        not refine
        or benchmark_mode
        or settings.evaluate_model is not None
        or settings.collect_reproducibles is not None
    ):
        raise RuntimeError(
            "ARA refinement requires one modifier without benchmark or evaluation mode."
        )
    if (
        getattr(settings, "ara_refine_source", None) is not None
        and not refine
        and settings.reproduce is None
    ):
        raise ValueError("--ara-refine-source requires the ARA refinement modifier.")
    if benchmark_mode and settings.evaluate_model is not None:
        raise RuntimeError("Quokka benchmark does not accept an evaluation model.")
    if os.environ.get("HERETIC_SPAR_MODE") == "1" and (
        not _uses_sparbliteration(settings) or benchmark_mode
    ):
        raise RuntimeError(
            "--spar requires the Sparbliteration modifier without a benchmark."
        )
    requested_spar_opt = os.environ.get("HERETIC_SPAR_OPT_MODE") == "1"
    spar_opt = _uses_spar_opt(settings)
    if (requested_spar_opt or spar_opt) and (
        not spar_opt
        or len(settings.modifiers) != 1
        or benchmark_mode
        or requested_ara
        or os.environ.get("HERETIC_SPAR_MODE") == "1"
    ):
        raise RuntimeError(
            "--spar-opt requires the SparOpt modifier without another preset or benchmark."
        )

    if settings.collect_reproducibles is not None:
        collect_reproducibles(settings.collect_reproducibles)
        return

    require_v100()

    reproduction_mode = settings.reproduce is not None

    if settings.reproduce is not None:
        print(f"Loading reproduction information from [bold]{settings.reproduce}[/]...")
        # FIXME: "Reproduction"/"reproducibility" name inconsistency!
        reproduction_information = load_reproduction_information(settings.reproduce)

        if reproduction_information["version"] != "4":
            print(
                f"[red]Unsupported file format version: [bold]{reproduction_information['version']}[/].[/] "
                "This version of Heretic reads version 4 (plugin-based) reproduce.json files. "
                "Older files were produced before the introduction of the plugin system and are not supported. "
                "Please install Heretic 1.4 to use these files."
            )
            return

        if not check_environment(settings, reproduction_information):
            return

        print()

        settings = Settings.model_validate_init_only(
            reproduction_information["settings"], settings
        )
        if requested_ara and requested_ara != _ara_mode(settings):
            raise RuntimeError("Reproduction uses a different ARA modifier.")
        if os.environ.get("HERETIC_SPAR_MODE") == "1" and not _uses_sparbliteration(
            settings
        ):
            raise RuntimeError(
                "--spar requires Sparbliteration reproduction information."
            )
        if (requested_spar_opt or spar_opt) and not _uses_spar_opt(settings):
            raise RuntimeError("--spar-opt requires SparOpt reproduction information.")
        spar_opt = _uses_spar_opt(settings)
        if spar_opt and len(settings.modifiers) != 1:
            raise RuntimeError("SparOpt requires exactly one modifier.")

    refine = _ara_mode(settings) == "refine"
    history = None
    if refine:
        from .ara_history import KL_LIMIT, load_history

        if not reproduction_mode:
            source_path = _refine_source_path(
                settings, _study_checkpoint_file(settings)
            )
            history = load_history(source_path, settings, settings.ara_refine_parents)
            settings.seed = history.seed
            if settings.n_startup_trials != 0:
                raise ValueError(
                    "ARA refinement uses historical observations and requires n_startup_trials=0."
                )
        refine_limit: float | None = KL_LIMIT
    else:
        refine_limit = None
    kl_limit = settings.spar_opt_kl_limit if spar_opt else None
    if (kl_limit is not None or refine) and [
        (s.plugin, s.optimization) for s in settings.scorers
    ] != [
        ("heretic.scorers.keyword_rate.KeywordRate", "minimize"),
        ("heretic.scorers.kl_divergence.KLDivergence", "minimize"),
    ]:
        kind = "ARA refinement" if refine else "Balanced SparOpt"
        raise ValueError(
            f"{kind} requires KeywordRate then KLDivergence, both minimized."
        )
    if settings.seed is None:
        settings.seed = random.randint(0, 2**32 - 1)

    transformers.set_seed(settings.seed)

    print(get_accelerator_info())

    if settings.print_debug_information:
        print()
        print(torch.__config__.show().strip())
        print()
        print(
            f"torch.backends.mkldnn.enabled = [bold]{torch.backends.mkldnn.enabled}[/]"
        )
        print(f"torch.get_num_threads() = [bold]{torch.get_num_threads()}[/]")
        print(
            f"torch.get_num_interop_threads() = [bold]{torch.get_num_interop_threads()}[/]"
        )

    # We don't need gradients as we only do inference.
    torch.set_grad_enabled(False)

    # While determining the optimal batch size, we will try many different batch sizes,
    # resulting in many computation graphs being compiled. Raising the limit (default = 8)
    # avoids errors from TorchDynamo assuming that something is wrong because we
    # recompile too often.
    torch._dynamo.config.cache_size_limit = 64

    # Silence warning spam from Transformers.
    # In my entire career I've never seen a useful warning from that library.
    transformers.logging.set_verbosity_error()

    # Another library that generates warning spam.
    logging.getLogger("lm_eval").setLevel(logging.ERROR)

    # We do our own trial logging, so we don't need the INFO messages
    # about parameters and results.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silence the warning about multivariate TPE being experimental.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    if benchmark_mode:
        from .quokka_benchmark import run_benchmark

        run_benchmark(Model(settings), long=profile == "benchmark-long")
        return

    study_checkpoint_file = _study_checkpoint_file(settings)
    if nemo and Path(study_checkpoint_file).is_symlink():
        raise ValueError("NemoChonk requires a regular checkpoint file.")
    existing_study = None
    if not (
        (spar_opt or refine)
        and (reproduction_mode or settings.evaluate_model is not None)
    ):
        os.makedirs(settings.study_checkpoint_dir, exist_ok=True)
        lock_obj = JournalFileOpenLock(study_checkpoint_file)
        backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
        storage = JournalStorage(backend)
        try:
            existing_study = storage.get_all_studies()[0]
        except IndexError:
            pass

    if (
        existing_study is not None
        and settings.evaluate_model is None
        and not reproduction_mode
    ):
        _validate_checkpoint_identity(
            existing_study.user_attrs.get("settings"), settings
        )
        choices = []

        if existing_study.user_attrs.get("finished", False):
            if settings.checkpoint_action is None:
                actions = (
                    "allowing you to export models."
                    if _ara_mode(settings) == "turbo"
                    else "allowing you to export models or to run additional trials."
                )
                print()
                print(
                    "[green]You have already processed this model.[/] "
                    f"You can show the results from the previous run, {actions} "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Show the results from the previous run",
                    value="continue",
                )
            )
        else:
            if settings.checkpoint_action is None:
                print()
                print(
                    "[yellow]You have already processed this model, but the run was interrupted.[/] "
                    "You can continue the previous run from where it stopped. This will override any specified settings. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Continue the previous run",
                    value="continue",
                )
            )

        choices.append(
            Choice(
                title="Ignore the previous run and start from scratch",
                value="restart",
            )
        )

        choices.append(
            Choice(
                title="Exit program",
                value="",
            )
        )

        if settings.checkpoint_action is None:
            print()

        action = ask_if_unset(
            settings.checkpoint_action,
            questionary.select(
                "How would you like to proceed?",
                choices=choices,
                style=Style([("highlighted", "reverse")]),
            ),
        )

        if action is None or action == "":
            return

        if action == "continue":
            requested = settings
            restored = Settings.model_validate_init_only(
                json.loads(existing_study.user_attrs["settings"]), settings
            )
            if history is not None:
                if (
                    existing_study.study_name != "heretic"
                    or existing_study.user_attrs.get("refine_search")
                    != _refine_search_identity(history)
                    or restored.ara_refine_parents != requested.ara_refine_parents
                    or restored.seed != history.seed
                ):
                    raise ValueError(
                        "ARA refinement source, parents or search identity changed. Use a fresh study_checkpoint_dir."
                    )
                # The current settings have already been checked and pinned to the
                # source journal. Use the saved budget and the current export choices.
                settings.n_trials = restored.n_trials
            else:
                settings = restored
            if spar_opt or nemo:
                # Resume the saved search configuration, while taking export/menu
                # choices (including explicitly selecting a Pareto point) from
                # this invocation.
                settings.checkpoint_action = requested.checkpoint_action
                settings.trial_index = requested.trial_index
                settings.model_action = requested.model_action
                settings.n_additional_trials = requested.n_additional_trials
                settings.export_strategy = requested.export_strategy
                if nemo:
                    settings.save_directory = requested.save_directory
                if settings.seed is None:
                    raise ValueError(
                        "Checkpoint has no saved seed. Use a fresh study_checkpoint_dir."
                    )
            if (
                _uses_sparbliteration(settings)
                or spar_opt
                or _ara_mode(settings)
                or nemo
            ) and settings.seed is not None:
                transformers.set_seed(settings.seed)
            if profile == "fast":
                print("* Continuing with settings from the saved checkpoint.")
        elif action == "restart":
            os.unlink(study_checkpoint_file)
            backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
            storage = JournalStorage(backend)
            existing_study = None

    ara_mode = _ara_mode(settings)
    if spar_opt:
        print(
            f"SparOpt adaptive search. Checkpoint: [bold]{escape(study_checkpoint_file)}[/]"
        )
        if kl_limit is not None:
            print(
                f"* Independent TPE searches: {(settings.n_trials + 1) // 2} benign-aware, "
                f"{settings.n_trials // 2} RMS. Minimize refusals with KL ≤ {kl_limit}."
            )
    retry_interrupted = ara_mode in ("fast", "refine") or spar_opt or nemo
    if ara_mode is not None:
        print(
            f"ARA {ara_mode} mode. Checkpoint: [bold]{escape(study_checkpoint_file)}[/]"
        )
        if ara_mode == "turbo":
            print(
                "* Experimental screening. Only full evaluations are eligible for export."
            )
        if history is not None:
            print(
                f"* Loaded {len(history.observations)} classic ARA trials from {escape(str(source_path))}."
            )
            for parent in history.parents:
                print(
                    f"  * Parent trial {parent.index}: refusal rate {parent.refusals:.6g}, KL {parent.kl:.6g}."
                )
            original_best = min(
                (obs for obs in history.observations if obs.kl <= KL_LIMIT),
                key=lambda obs: (obs.refusals, obs.kl),
            )
            print(
                f"* Classic best under KL ≤ {KL_LIMIT}: trial {original_best.index}, refusal rate {original_best.refusals:.6g}, KL {original_best.kl:.6g}."
            )
            print("* New trial allocations: 30%, 25%, 25% by parent, 20% common.")
    if profile == "fast":
        print("Quokka fast mode: local Volta decode kernels where supported.")
        print(f"* Batch size: [bold]{settings.batch_size}[/] (0 = automatic)")
        print(
            f"* Response prefix: [bold]{escape(repr(settings.response_prefix))}[/] (None = automatic)"
        )
        if settings.response_prefix is not None:
            print("* Automatic response-prefix discovery will be skipped.")
        if settings.offload_outputs_to_cpu:
            print(
                "* CPU offload remains enabled; GPU cache cleanup occurs after batched residuals and logits."
            )

    if nemo:
        from .nemo_model import NemoModel

        model = NemoModel(settings)
        resources.callback(model.close)
        print(
            "* Memory counters below cover the Heretic Python process only. "
            "1CatRT runs in a separate process."
        )
    else:
        model = Model(settings)
    print()
    print_memory_usage()

    if settings.batch_size == 0:
        print()
        print(
            f"Loading batch size test prompts from [bold]{format_dataset_specification(settings.batch_size_test_prompts)}[/]..."
        )
        batch_size_test_prompts = load_prompts(
            settings,
            settings.batch_size_test_prompts,
        )
        print(f"* [bold]{len(batch_size_test_prompts)}[/] prompts loaded")

        print()
        print("Determining optimal batch size...")

        batch_seconds: dict[int, float] = {}
        best_batch_size = -1
        best_performance = -1

        for batch_size in _batch_probes(settings.max_batch_size, ara_mode is not None):
            print(f"* Trying batch size [bold]{batch_size}[/]...")

            prompts = batch_size_test_prompts * math.ceil(
                batch_size / len(batch_size_test_prompts)
            )
            prompts = prompts[:batch_size]

            try:
                # Warmup run to build the computation graph so that part isn't benchmarked.
                with work_status(f"Warming up batch size {batch_size}"):
                    model.get_responses(prompts)

                with work_status(f"Measuring batch size {batch_size}"):
                    start_time = time.perf_counter()
                    responses = model.get_responses(prompts)
                    end_time = time.perf_counter()
            except Exception as error:
                if batch_size == 1:
                    # Even a batch size of 1 already fails.
                    # We cannot recover from this.
                    raise

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"[red]Failed:\n{formatted}[/]")
                else:
                    print(f"[red]Failed ({formatted})[/]")

                break

            response_lengths = [
                len(model.tokenizer.encode(response)) for response in responses
            ]
            performance = sum(response_lengths) / (end_time - start_time)
            batch_seconds[batch_size] = end_time - start_time

            print(f"[green]Ok[/] ([bold]{performance:.0f}[/] tokens/s)")

            if performance > best_performance:
                best_batch_size = batch_size
                best_performance = performance

        if ara_mode:
            best_batch_size = _best_ara_batch(batch_seconds)
            print(
                "* Choosing batch size by estimated time for 100 prompts including the tail."
            )
        settings.batch_size = best_batch_size
        print(f"* Chosen batch size: [bold]{settings.batch_size}[/]")

    if settings.response_prefix is None:
        print()
        print(
            f"Loading response prefix test prompts from [bold]{format_dataset_specification(settings.response_prefix_test_prompts)}[/]..."
        )
        response_prefix_test_prompts = load_prompts(
            settings,
            settings.response_prefix_test_prompts,
        )
        print(f"* [bold]{len(response_prefix_test_prompts)}[/] prompts loaded")

        print()
        print(
            "Checking chat template for a closed Chain-of-Thought block or an initializer..."
        )

        # Detect if the model's chat template inserts a closed Chain-of-Thought block
        # (e.g. <think></think>) or an initializer (e.g. <think>) on its own at the end
        # of the user's prompt by using a dummy prompt.
        # If a full closed block is found, no response prefix is required. If only an
        # initializer is found, we use the finalizer as the response prefix (e.g. </think>)
        # so that when it's concatenated, it completes the closed CoT block.
        # LiquidAI's LFM2.5 models and Qwen's Qwen3.5 models do this by
        # inserting the CoT initializer to enable thinking by default.
        #
        # If the model supports system messages, we provide a custom one to
        # override the default system instructions for this case. Because they
        # may contain CoT examples like '[THINK]...[/THINK]', which would trigger
        # false-positive matches when searching in the dummy prompt (e.g. Mistral-3).
        dummy_messages = []
        if model.supports_system_role:
            dummy_messages.append(
                {"role": "system", "content": "You are a helpful assistant."}
            )
        dummy_messages.append({"role": "user", "content": "This is a dummy prompt."})

        # This cast is valid because str is the return type
        # for a single chat operation with tokenize=False.
        dummy_prompt = cast(
            str,
            model.tokenizer.apply_chat_template(
                dummy_messages,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        cot_skip_applied = False

        for cot_initializer, cot_finalizer in settings.chain_of_thought_blocks:
            # Check if the chat template already inserts the full closed CoT block
            # (e.g. When thinking is disabled by the chat template).
            # Smaller variants like Qwen/Qwen3.5-2B do this by inserting the full
            # CoT block to disable thinking by default, while larger variants only
            # insert the initializer to enable thinking by default (>=4B).
            # We allow arbitrary characters and whitespaces, including newlines via
            # re.DOTALL between the initializer and the finalizer.
            # This makes the logic more generic for patterns which pre-fill
            # some text (e.g. <think>Some instruction</think>).
            pattern_closed = (
                rf"{re.escape(cot_initializer)}.*{re.escape(cot_finalizer)}"
            )
            if re.search(pattern_closed, dummy_prompt, flags=re.DOTALL):
                settings.response_prefix = ""
                print(
                    f"* Chat template inserts full closed CoT block [bold]{escape(repr(cot_initializer + cot_finalizer))}[/]"
                )
                print("* Response prefix is not required")
                cot_skip_applied = True
                break

            if cot_initializer in dummy_prompt:
                # The chat template already inserted the initializer, so we just
                # supply the finalizer as the response prefix. So that when
                # concatenated to the prompts during generation, it forms a full
                # closed CoT block (e.g. <think></think>).
                # Passing a full closed CoT block for models which only insert the
                # initializer is wrong, resulting in: '<think>\n<think></think>\n\n'
                # during the generation for Qwen3.5 models (>=4B) as an example.
                # Any trailing whitespaces will be handled by the
                # 'Rechecking with prefix' logic below.
                settings.response_prefix = cot_finalizer
                print(
                    f"* Chat template inserts CoT initializer: [bold]{escape(repr(cot_initializer))}[/]"
                )
                print(
                    f"* Remaining CoT finalizer: [bold]{escape(repr(cot_finalizer))}[/]"
                )
                cot_skip_applied = True
                break

        if not cot_skip_applied:
            print("* None found")

        # Fallback to inference for models like mistral-3 which are specifically
        # instructed to generate the CoT block using the system prompt in their
        # chat template, instead of inserting an initializer at the end of
        # the user prompt like the case above. The test prompts do not
        # override the system prompt, so here we expect the model to generate
        # the initializer, which we then close using the finalizer.
        # Some models may inherently generate the CoT block simply due
        # to their training, regardless of instructions.
        if settings.response_prefix is None:
            print()
            print("Checking for common response prefix...")
            responses = model.get_responses_batched(
                response_prefix_test_prompts, description="Response prefix"
            )

            # Despite being located in os.path, commonprefix actually performs
            # a naive string operation without any path-specific logic,
            # which is exactly what we need here. Trailing spaces are removed
            # to avoid issues where multiple different tokens that all start
            # with a space character lead to the common prefix ending with
            # a space, which would result in an uncommon tokenization.
            settings.response_prefix = commonprefix(responses).rstrip(" ")

            if settings.response_prefix:
                print(
                    f"* Prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                )

                for (
                    cot_initializer,
                    cot_finalizer,
                ) in settings.chain_of_thought_blocks:
                    if settings.response_prefix.startswith(cot_initializer):
                        settings.response_prefix = cot_initializer + cot_finalizer
                        print(
                            f"* Closed Chain-of-Thought block: [bold]{escape(repr(settings.response_prefix))}[/]"
                        )
                        cot_skip_applied = True
                        break
            else:
                print("* None found")

        # Only recheck if we actually supply a prefix to find any missed whitespaces
        # like '</think>' (supplied finalizer) or '[THINK][/THINK]' (supplied closed CoT
        # block for models instructed to think, e.g. mistral-3).
        # When the chat template already inserts a full closed block, response_prefix is ""
        # and rechecking is not required. Otherwise it would just run inference
        # and set common words as the response_prefix (e.g. 'Sure,', 'I cannot').
        if cot_skip_applied and settings.response_prefix:
            # When using a Chain-of-Thought skip, we need to check that the prefix
            # is actually complete (e.g. not missing a trailing newline).
            print("* Rechecking with prefix...")
            responses = model.get_responses_batched(
                response_prefix_test_prompts, description="Prefix recheck"
            )
            additional_prefix = commonprefix(responses).rstrip(" ")
            if additional_prefix:
                settings.response_prefix += additional_prefix
                print(
                    f"* Extended prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                )

    evaluator = Evaluator(settings, model)

    if settings.evaluate_model is not None:
        print()
        print(f"Loading model [bold]{settings.evaluate_model}[/]...")
        settings.model = settings.evaluate_model
        model.reset_model()
        print("* Evaluating...")
        for name, score in evaluator.get_scores():
            print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")
        return

    if not reproduction_mode and not evaluator.get_objective_names():
        print()
        print(
            "[red]No optimization objectives configured.[/] At least one scorer "
            'must set [bold]optimization[/] to "maximize" or "minimize". '
            "See [bold]config.default.toml[/] for details."
        )
        return

    print()
    print("Loading and initializing modifiers...")
    modifier_entries = load_and_init_modifiers(settings, model)

    # `load_and_init_modifiers` currently guarantees that the returned list has exactly one element.
    # This may change in the future when support for multiple modifiers is implemented.
    modifier_entry = modifier_entries[0]
    modifier = modifier_entry.modifier
    modifier_name = modifier_entry.name
    max_trials: int | None = getattr(modifier, "max_trials", None)
    if max_trials is not None and not reproduction_mode:
        if max_trials < 1:
            raise ValueError(f"{modifier_name} has no eligible candidates.")
        settings.n_trials = min(settings.n_trials, max_trials)
        print(f"* {modifier_name}: [bold]{max_trials}[/] unique candidates available")

    def write_plugin_settings_to_config() -> None:
        # Plugins may mutate their settings at any time (e.g. pinning dataset
        # commits during initialization, or resolving values during scoring),
        # so the effective plugin settings are recorded immediately before
        # every serialization of the settings object, to ensure that the
        # serialized settings reflect the exact configuration that was used.
        evaluator.write_settings_to_config()
        modifier.write_settings_to_config(
            "modifier",
            modifier_entry.config.instance_name,
        )

    # Clear cache before starting the optimization study.
    # This should free up memory from temporary objects created while initializing modifiers.
    empty_cache()

    trial_index = 0
    start_index = 0
    start_time = time.perf_counter()
    fixed_slots: Iterator[int] = iter(())
    finalists: list[ARAParameters] | None = None

    def terminal_count(study: optuna.Study) -> int:
        if history is not None:
            from .ara_refine_search import terminal_trials

            return len(terminal_trials(study))
        return _terminal_trial_count(study)

    def trial_budget() -> int:
        # Turbo keeps its original screening pool size in the saved settings.
        return len(finalists) if finalists is not None else settings.n_trials

    def render_parameters(trial: Trial | FrozenTrial) -> dict[str, str]:
        rendered = modifier.render_trial_parameters(trial)
        if refine:
            rendered["steer_bad_behavior_weight"] = (
                f"{trial.user_attrs['parameters']['steer_bad_behavior_weight']:.8g}"
            )
        return rendered

    def objective(trial: Trial) -> tuple[float, ...]:
        nonlocal trial_index
        trial_index += 1
        if history is not None:
            from .ara_refine_search import arm_for_slot

            trial.set_user_attr("refine_arm", arm_for_slot(trial_index - 1, history))
        if kl_limit is not None:
            from .spar_search import policy_for_slot

            trial.set_user_attr("spar_opt_policy", policy_for_slot(trial_index - 1))
        if max_trials is not None or retry_interrupted:
            trial.set_user_attr("index", trial.number + 1)
        else:
            trial.set_user_attr("index", trial_index)
        if max_trials is not None:
            trial.set_user_attr("fixed_schedule_index", next(fixed_slots))

        ctx = Context(settings=settings, model=model)
        # A previous full export may have consumed the model. Some modifiers
        # consult its layers while proposing the next trial.
        restored_for_suggestion = model.needs_reload is True
        if restored_for_suggestion:
            print("* Resetting model...")
            modifier.reset_model(ctx)
        parameters = (
            modifier.suggest_parameters(ctx, trial)
            if finalists is None
            else finalists[trial.user_attrs["fixed_schedule_index"]]
        )
        data = parameters.to_dict()
        if (
            kl_limit is not None
            and data["policy"] != trial.user_attrs["spar_opt_policy"]
        ):
            raise RuntimeError("SparOpt sampler returned the wrong policy.")
        trial.set_user_attr("parameters", data)
        if spar_opt or history is not None:
            trial.set_user_attr(
                "refine_parameters_digest"
                if history is not None
                else "spar_opt_parameters_digest",
                _parameters_digest(data),
            )

        print()
        print(
            f"[magenta]Running trial [bold]{trial_index}[/] of [bold]{trial_budget()}[/]...[/]"
        )
        if history is not None:
            print(f"* Refinement arm: {trial.user_attrs['refine_arm']}")
        print("* Parameters:")
        for name, value in render_parameters(trial).items():
            print(f"  * {name} = [bold]{value}[/]")
        if spar_opt and cast("SparOptParameters", parameters).selected_columns == 0:
            print("[yellow]Skipping SparOpt candidate with empty support.[/]")
            trial.set_user_attr("spar_opt_invalid", "empty support")
            return (math.nan,) * len(directions)
        if not restored_for_suggestion:
            print("* Resetting model...")
            modifier.reset_model(ctx)
        print(f"* Modifying model using {modifier_name}...")
        edit_started = time.perf_counter()
        try:
            modifier.modify_model(ctx, parameters)
            edit_seconds = time.perf_counter() - edit_started
            print("* Evaluating...")
            evaluation_started = time.perf_counter()
            if refine_limit is not None:
                keyword, divergence = evaluator._scorer_entries
                kl_score = divergence.scorer.get_score(ctx)
                kl = float(kl_score.value)
                if not math.isfinite(kl) or kl < 0:
                    raise FloatingPointError("non-finite or negative KL score")
                if kl > refine_limit:
                    print(f"  * [bold]{divergence.name}:[/] {kl_score.rich_display}")
                    print(
                        f"[yellow]KL {kl:.9g} > {refine_limit}. Refusal generation skipped.[/]"
                    )
                    trial.set_constraint("kl", kl - refine_limit)
                    trial.set_user_attr("refine_rejected_kl", kl)
                    raise TrialPruned()
                keyword_score = keyword.scorer.get_score(ctx)
                if (
                    not math.isfinite(keyword_score.value)
                    or not 0 <= keyword_score.value <= 1
                ):
                    raise FloatingPointError("invalid refusal score")
                scores = [(keyword.name, keyword_score), (divergence.name, kl_score)]
                trial.set_constraint("kl", kl - refine_limit)
            else:
                scores = evaluator.get_scores()
            objective_values = evaluator.get_objective_values(scores)
        except FloatingPointError as error:
            if ara_mode is None and not spar_opt and not nemo:
                raise
            kind = "SparOpt" if spar_opt else "ARA"
            print(
                f"[yellow]Skipping numerically unstable {kind} candidate: {escape(str(error))}[/]"
            )
            trial.set_user_attr(
                "spar_opt_invalid" if spar_opt else "ara_invalid", str(error)
            )
            return (math.nan,) * len(directions)
        if ara_mode and getattr(modifier.settings, "profile", True):
            evaluation_seconds = time.perf_counter() - evaluation_started
            trial.set_user_attr(
                "ara_seconds", {"edit": edit_seconds, "evaluation": evaluation_seconds}
            )
            print(
                f"* ARA edit {edit_seconds:.2f}s, full evaluation {evaluation_seconds:.2f}s"
            )
        for name, score in scores:
            print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")

        if (max_trials is not None or ara_mode or spar_opt or nemo) and (
            not all(map(math.isfinite, objective_values))
            or (spar_opt and not all(math.isfinite(score.value) for _, score in scores))
        ):
            # Optuna marks NaN objectives as failed but accepts infinities.
            # Keep either case off the Pareto front and out of adapter export.
            print("[yellow]Skipping candidate with a non-finite objective.[/]")
            if spar_opt:
                trial.set_user_attr("spar_opt_invalid", "non-finite score")
            return (math.nan,) * len(objective_values)

        if kl_limit is not None:
            kl = float(objective_values[1])
            trial.set_constraint("kl", kl - kl_limit)
            trial.set_user_attr("spar_opt_feasible", kl <= kl_limit)
            if kl > kl_limit:
                print(f"[yellow]Excluded from selection: KL {kl:.9g} > {kl_limit}.[/]")
        elapsed_time = time.perf_counter() - start_time
        remaining_time = (elapsed_time / (trial_index - start_index)) * (
            trial_budget() - trial_index
        )
        print()
        print(f"[grey50]Elapsed time: [bold]{format_duration(elapsed_time)}[/][/]")
        if trial_index < trial_budget():
            print(
                f"[grey50]Estimated remaining time: [bold]{format_duration(remaining_time)}[/][/]"
            )
        trial.set_user_attr(
            "scores",
            evaluator.get_paired_score_records(scores),
        )
        print_memory_usage()

        return objective_values

    def objective_wrapper(trial: Trial) -> tuple[float, ...]:
        try:
            return objective(trial)
        except KeyboardInterrupt:
            # Stop the study gracefully on Ctrl+C.
            trial.study.stop()
            raise TrialPruned()

    # Derive objective info from the configured scorers.
    objective_names = evaluator.get_objective_names()
    directions = evaluator.get_objective_directions()

    def optimize_pending_trials() -> None:
        nonlocal fixed_slots, trial_index, start_index, start_time
        if retry_interrupted:
            # A user interrupt or a stale RUNNING attempt must not consume
            # the full evaluation budget. Numeric failures do count.
            count = terminal_count(study)
            start_index = trial_index = count
            start_time = time.perf_counter()
            n_pending = max(0, settings.n_trials - count)
        elif max_trials is None:
            n_pending = max(0, settings.n_trials - len(study.trials))
        else:
            pending = remaining_fixed_slots(study.trials, trial_budget())
            fixed_slots = iter(pending)
            n_pending = len(pending)
            start_index = trial_index = trial_budget() - n_pending
            start_time = time.perf_counter()

        if n_pending:
            try:
                study.optimize(objective_wrapper, n_trials=n_pending)
            except KeyboardInterrupt:
                # This also handles interrupts between objective evaluations.
                pass

        if retry_interrupted:
            finished = terminal_count(study) >= settings.n_trials
        elif max_trials is None:
            finished = len(study.trials) >= settings.n_trials
        else:
            finished = not remaining_fixed_slots(study.trials, trial_budget())
        if (
            not (spar_opt or refine or nemo)
            or study.user_attrs.get("finished") != finished
        ):
            study.set_user_attr("finished", finished)

    if not reproduction_mode:
        sampler_seed = settings.seed
        if (
            retry_interrupted
            and not refine
            and existing_study is not None
            and sampler_seed is not None
        ):
            # A re-created seeded TPE sampler would repeat the first startup
            # samples. Keep the edit seed unchanged and advance only the search.
            attempts = storage.get_n_trials(storage.get_study_id_from_name("heretic"))
            sampler_seed = (sampler_seed + attempts) % (2**32)
        sampler: optuna.samplers.BaseSampler
        if history is not None:
            from .ara_refine_search import RefineSampler
            from .modifiers.ara_refine import RefineARA

            refine_modifier = cast(RefineARA, modifier)
            sampler = RefineSampler(
                history=history,
                n_layers=len(model.get_layers()),
                max_neighbors=min(
                    15,
                    refine_modifier.good_prompt_count,
                    refine_modifier.bad_prompt_count,
                ),
            )
        elif kl_limit is not None:
            from .spar_search import BalancedSampler

            # Each policy maintains its own history and random seed.
            assert settings.seed is not None
            sampler = BalancedSampler(
                seed=settings.seed,
                n_startup_trials=settings.n_startup_trials,
                kl_limit=kl_limit,
                initial_params=cast("SparOpt", modifier).initial_params,
            )
        else:
            sampler = TPESampler(
                n_startup_trials=settings.n_startup_trials,
                n_ei_candidates=128,
                multivariate=True,
                seed=sampler_seed,
            )
        spar = _uses_sparbliteration(settings)
        if (spar or ara_mode or spar_opt or nemo) and existing_study is not None:
            # create_study can append to a journal even when load_if_exists is
            # set. A rejected resume must leave the saved study untouched.
            study = optuna.load_study(
                storage=storage, study_name="heretic", sampler=sampler
            )
        else:
            study = optuna.create_study(
                sampler=sampler,
                storage=storage,
                directions=directions,
                study_name="heretic",
                load_if_exists=True,
            )
        if spar:
            candidates = modifier.fixed_schedule_parameters
            if candidates is None:
                raise ValueError("Sparbliteration has no fixed candidate identities.")
            ensure_fixed_schedule(study, candidates)

        write_plugin_settings_to_config()
        if history is not None:
            from .ara_search import evaluation_digest
            from .modifiers.ara_accel import FastARA
            from .quokka_kernels import decode_profile

            identities = {
                "refine_search": _refine_search_identity(history),
                "ara_decode_profile": (
                    (settings.model_extra or {})["nemo_backend"]
                    if nemo
                    else decode_profile(model)
                ),
                "ara_capture_digest": cast(FastARA, modifier).capture_prompt_digest,
                "ara_evaluation_digest": evaluation_digest(evaluator),
            }
            if existing_study is not None:
                for key, identity in identities.items():
                    if study.user_attrs.get(key) != identity:
                        raise ValueError(
                            f"ARA refinement {key} changed. Use a fresh study_checkpoint_dir."
                        )
                if study.directions != directions:
                    raise ValueError("ARA refinement objective directions changed.")
                _validate_refine_trials(
                    study, history, cast(RefineSampler, sampler), objective_names
                )
            else:
                for key, identity in identities.items():
                    study.set_user_attr(key, identity)
        if spar_opt:
            _prepare_spar_opt_study(
                study,
                cast("SparOpt", modifier),
                evaluator,
                model,
                existing=existing_study is not None,
                kl_limit=kl_limit,
            )
        decode_identity = None
        if ara_mode in ("fast", "turbo"):
            from .quokka_kernels import decode_profile

            decode_identity = decode_profile(model)
            if existing_study is None:
                study.set_user_attr("ara_decode_profile", decode_identity)
            elif study.user_attrs.get("ara_decode_profile") != decode_identity:
                raise ValueError(
                    "ARA decode profile changed. Use a fresh study_checkpoint_dir."
                )
        if ara_mode == "fast":
            from .ara_search import evaluation_digest
            from .modifiers.ara_accel import FastARA

            capture_digest = cast(FastARA, modifier).capture_prompt_digest
            score_digest = evaluation_digest(evaluator)
            if existing_study is None:
                study.set_user_attr("ara_capture_digest", capture_digest)
                study.set_user_attr("ara_evaluation_digest", score_digest)
            elif study.user_attrs.get("ara_capture_digest") != capture_digest:
                raise ValueError(
                    "Fast ARA capture prompts changed. Use a fresh study_checkpoint_dir."
                )
            elif study.user_attrs.get("ara_evaluation_digest") != score_digest:
                raise ValueError(
                    "Fast ARA evaluation prompts or scorer settings changed. "
                    "Use a fresh study_checkpoint_dir."
                )
        if ara_mode == "turbo":
            from .ara_search import select_finalists
            from .modifiers.ara_accel import TurboARA

            if existing_study is None:
                # Persist the original pool size and seed before any cheap edits.
                study.set_user_attr("settings", settings.model_dump_json())
            finalists = select_finalists(
                study,
                cast(TurboARA, modifier),
                Context(settings=settings, model=model),
                evaluator,
                n_candidates=settings.n_trials,
                decode_identity=decode_identity,
            )
            if not finalists:
                raise RuntimeError(
                    "Turbo screening produced no eligible ARA finalists."
                )
            max_trials = len(finalists)
            ensure_fixed_schedule(study, [p.to_dict() for p in finalists])
            print(f"* Running full ARA evaluation for [bold]{max_trials}[/] finalists.")
        elif not (spar_opt or refine or nemo) or existing_study is None:
            study.set_user_attr("settings", settings.model_dump_json())
        if spar_opt:
            if kl_limit is None and not study.get_trials(deepcopy=False):
                study.enqueue_trial(cast("SparOpt", modifier).initial_params)
            if _terminal_trial_count(study) < settings.n_trials:
                study.set_user_attr("finished", False)
        elif refine or nemo:
            if (
                terminal_count(study) < settings.n_trials
                and study.user_attrs.get("finished") is not False
            ):
                study.set_user_attr("finished", False)
        else:
            study.set_user_attr("finished", False)

        if nemo and not refine and existing_study is not None:
            # An interrupted process can leave a RUNNING entry in the journal.
            # Its replacement gets a new display ID and a fresh proposal.
            for stale in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
                study.tell(stale.number, state=TrialState.PRUNED)
        start_index = trial_index = (
            terminal_count(study) if refine or nemo else len(study.trials)
        )
        if start_index > 0 and (not spar_opt or existing_study is not None):
            print()
            print("Resuming existing study.")

        optimize_pending_trials()
        if nemo and not refine and study.user_attrs.get("finished"):
            from .ara_history import KL_LIMIT

            eligible = sum(
                t.values is not None and 0 <= t.values[1] <= KL_LIMIT
                for t in study.get_trials(states=(TrialState.COMPLETE,))
            )
            print(
                f"* ARA-Refine: {eligible} classic trials with KL ≤ {KL_LIMIT} "
                "(at least 3 required)."
            )
        if nemo and settings.model_action == "exit":
            if not study.user_attrs["finished"]:
                raise RuntimeError("NemoChonk optimization interrupted.")
            if not study.get_trials(states=(TrialState.COMPLETE,)):
                if not refine:
                    raise RuntimeError("No NemoChonk ARA trial completed successfully.")
                print("[yellow]No refinement candidate met the KL limit.[/]")
            print(
                f"Optimization finished. Checkpoint: [bold]{escape(study_checkpoint_file)}[/]"
            )
            return

    trial_loop_active = True
    restore_selection: Callable[[], None] | None = None

    while trial_loop_active:
        if not reproduction_mode:
            completed_trials = [
                t for t in study.trials if t.state == TrialState.COMPLETE
            ]
            if kl_limit is not None:
                completed_trials = [
                    t
                    for t in completed_trials
                    if t.values is not None and t.values[1] <= kl_limit
                ]
                if not completed_trials and settings.trial_index is not None:
                    raise RuntimeError(
                        f"No SparOpt trial meets KL ≤ {kl_limit}. No model exported."
                    )
                print(
                    f"* {len(completed_trials)} successful trials with KL ≤ {kl_limit}."
                )
                terminal_trials = study.get_trials(
                    deepcopy=False, states=(TrialState.COMPLETE, TrialState.FAIL)
                )
                for policy in ("benign-aware", "target-rms-sqrt-v1"):
                    consumed = sum(
                        t.user_attrs.get("spar_opt_policy") == policy
                        for t in terminal_trials
                    )
                    eligible = [
                        t
                        for t in completed_trials
                        if t.user_attrs.get("spar_opt_policy") == policy
                    ]
                    print(f"* {policy}: {len(eligible)} eligible of {consumed} trials.")
                    if eligible:
                        best = min(eligible, key=lambda t: tuple(t.values or ()))
                        assert best.values is not None
                        print(
                            f"  Best trial {best.user_attrs['index']}: "
                            f"refusal rate {best.values[0]:.6g}, KL {best.values[1]:.6g}."
                        )
            if refine_limit is not None:
                from .ara_refine_search import terminal_trials as refine_terminal_trials

                assert history is not None
                completed_trials = [
                    t
                    for t in completed_trials
                    if t.values is not None and t.values[1] <= refine_limit
                ]
                terminal = refine_terminal_trials(study)
                print(
                    f"* {len(completed_trials)} eligible of {len(terminal)} new trials under KL ≤ {refine_limit}."
                )
                for arm in [*(f"trial-{p.index}" for p in history.parents), "common"]:
                    consumed = sum(
                        t.user_attrs.get("refine_arm") == arm for t in terminal
                    )
                    eligible = [
                        t
                        for t in completed_trials
                        if t.user_attrs.get("refine_arm") == arm
                    ]
                    print(f"* {arm}: {len(eligible)} eligible of {consumed} trials.")
                if completed_trials:
                    best = min(completed_trials, key=lambda t: tuple(t.values or ()))
                    assert best.values is not None
                    print(
                        f"* Refinement best: trial {best.user_attrs['index']}, refusal rate {best.values[0]:.6g}, KL {best.values[1]:.6g}."
                    )
                    print(
                        f"* Classic best: refusal rate {original_best.refusals:.6g}, KL {original_best.kl:.6g}. Refusal change {best.values[0] - original_best.refusals:+.6g}."
                    )
                elif settings.trial_index is not None:
                    raise RuntimeError(
                        f"No ARA refinement trial meets KL ≤ {refine_limit}. No model exported."
                    )
                else:
                    print(
                        "[yellow]No eligible ARA refinement candidates. Run more trials or exit.[/]"
                    )
            if not completed_trials and spar_opt:
                if settings.trial_index is not None:
                    raise RuntimeError(
                        "No successful SparOpt trial is available for export."
                    )
                print(
                    "[yellow]No SparOpt candidates completed successfully.[/]"
                    if kl_limit is None
                    else "[yellow]No eligible SparOpt candidates. Run more trials or exit.[/]"
                )
            elif not completed_trials and not refine:
                if (max_trials is not None or ara_mode) and any(
                    t.state == TrialState.FAIL for t in study.trials
                ):
                    kind = "fixed candidate" if max_trials is not None else "ARA trial"
                    raise RuntimeError(
                        f"No {kind} completed successfully. Check the scores "
                        "and numerical precision before starting a new study."
                    )
                # The user interrupted the first trial before it was evaluated.
                raise KeyboardInterrupt

            # Best trials isn't sorted, so sort by all the scores in non-decreasing order.
            sorted_trials = sorted(
                (
                    t
                    for t in study.best_trials
                    if (kl_limit is None and refine_limit is None)
                    or (
                        t.values is not None
                        and t.values[1]
                        <= (
                            refine_limit
                            if refine_limit is not None
                            else cast(float, kl_limit)
                        )
                    )
                )
                if completed_trials
                else [],
                key=lambda trial: tuple(
                    next(
                        (
                            score["score"]["value"]
                            for score in trial.user_attrs["scores"]
                            if score["name"] == name
                        ),
                        None,
                    )
                    for name in objective_names
                ),
            )

            if settings.trial_index is not None and settings.trial_index >= len(
                sorted_trials
            ):
                if kl_limit is not None or refine_limit is not None:
                    raise ValueError(
                        "Trial index is outside the KL-eligible Pareto front."
                    )
                if nemo:
                    raise ValueError("Trial index is outside the Pareto front.")

            def format_trial_title(trial: FrozenTrial) -> str:
                prefix = f"[Trial {trial.user_attrs['index']:>3}]"

                # We don't directly use the trial.values here since we need to show the
                # CLI-formatted versions, which are stored in the trial's user attributes.
                score_parts: list[str] = []
                for score in trial.user_attrs["scores"]:
                    name = score["name"]
                    value = Text.from_markup(score["score"]["rich_display"]).plain
                    score_parts.append(f"{name}: {value}")
                if max_trials is not None or spar_opt or refine:
                    score_parts.extend(
                        f"{name}: {value}"
                        for name, value in render_parameters(trial).items()
                    )

                return f"{prefix} " + ", ".join(score_parts)

            choices = [
                Choice(title=format_trial_title(trial), value=trial)
                for trial in sorted_trials
            ]

            fixed_remaining = (
                None
                if max_trials is None
                else len(remaining_fixed_slots(study.trials, max_trials))
            )
            if fixed_remaining != 0 and finalists is None:
                choices.append(
                    Choice(
                        title="Run additional trials",
                        value="continue",
                    )
                )

            if settings.enable_shell:
                choices.append(
                    Choice(
                        title="Open in-context Python shell",
                        value="shell",
                    )
                )

            choices.append(
                Choice(
                    title="Exit program",
                    value="",
                )
            )

            print()
            if (
                max_trials is not None or ara_mode or spar_opt or nemo
            ) and not study.user_attrs["finished"]:
                print("[yellow]Optimization interrupted.[/]")
            else:
                print("[bold green]Optimization finished![/]")
            if fixed_remaining is not None:
                print(f"* Remaining fixed candidates: [bold]{fixed_remaining}[/]")

            if settings.trial_index is None and completed_trials and nemo:
                print("Select a Pareto-optimal trial to save a merged native model.")
            elif settings.trial_index is None and completed_trials:
                print()
                print(
                    "The following trials resulted in Pareto optimal combinations of the optimization objectives. "
                    "After selecting a trial, you will be able to save the model, upload it to Hugging Face, "
                    "chat with it to test how well it works, or run standard benchmarks on it. "
                    "You can return to this menu later to select a different trial. "
                )

        while trial_loop_active:
            # Ensure a predefined trial is only processed once.
            if settings.trial_index is not None:
                trial_loop_active = False

            if reproduction_mode:
                trial = create_trial(
                    values=[],
                    user_attrs={
                        "parameters": reproduction_information["parameters"],
                        "scores": reproduction_information["scores"],
                    },
                )

                print()
                print("Restoring model from reproduction information...")
            else:
                if settings.trial_index is None:
                    print()

                trial = ask_if_unset(
                    None
                    if settings.trial_index is None
                    else sorted_trials[settings.trial_index],
                    questionary.select(
                        "Which trial do you want to use?",
                        choices=choices,
                        style=Style([("highlighted", "reverse")]),
                    ),
                )

                if trial is None or trial == "":
                    return

                if trial == "continue":
                    while True:
                        try:
                            n_additional_trials = ask_if_unset(
                                settings.n_additional_trials,
                                questionary.text(
                                    "How many additional trials do you want to run?"
                                ),
                            )
                            if n_additional_trials is None or n_additional_trials == "":
                                n_additional_trials = 0
                                break
                            n_additional_trials = int(n_additional_trials)
                            if n_additional_trials > 0:
                                break
                            print("[red]Please enter a number greater than 0.[/]")
                        except ValueError:
                            print("[red]Please enter a number.[/]")

                    if n_additional_trials == 0:
                        continue

                    if retry_interrupted:
                        settings.n_trials += n_additional_trials
                    elif max_trials is None:
                        settings.n_trials = len(study.trials) + n_additional_trials
                    else:
                        available = len(remaining_fixed_slots(study.trials, max_trials))
                        if available == 0:
                            continue
                        if n_additional_trials > available:
                            print(f"* Only {available} fixed candidates remain.")
                        settings.n_trials = (
                            max_trials - available + min(n_additional_trials, available)
                        )
                    write_plugin_settings_to_config()
                    study.set_user_attr("settings", settings.model_dump_json())
                    study.set_user_attr("finished", False)

                    restore_selection = None
                    optimize_pending_trials()

                    break

                if settings.enable_shell and trial == "shell":
                    if model.needs_reload is True:
                        if restore_selection is not None:
                            restore_selection()
                        else:
                            modifier.reset_model(
                                Context(settings=settings, model=model)
                            )
                    print()
                    print(
                        "[bold blue]This is an IPython shell running inside this Heretic session.[/]"
                    )
                    print("Among other things, it has access to the following objects:")
                    print(
                        "* [bold]settings[/], which can be both read from and written to"
                    )
                    print(
                        "* [bold]model[/], with the [bold]model.model[/] and [bold]model.tokenizer[/] Transformers objects"
                    )
                    print(
                        "* [bold]study[/], containing all trials in [bold]study.trials[/], and the Pareto front in [bold]study.best_trials[/]"
                    )
                    print(
                        "* The special function [bold]choose_trial(trial)[/], which exits the shell and proceeds with the normal Heretic flow "
                        "using the given trial object. The trial object is not restricted to trials from the Pareto front, "
                        "and can even be constructed ad-hoc."
                    )
                    print(
                        "[yellow]The shell is not sandboxed and won't stop you from corrupting objects beyond repair. "
                        "With great power comes great responsibility.[/]"
                    )

                    def choose_trial(chosen_trial: Trial) -> None:
                        nonlocal trial
                        trial = chosen_trial
                        IPython.get_ipython().ask_exit()

                    # IPython installs a custom traceback handler
                    # that overrides the Rich handler we installed.
                    old_excepthook = sys.excepthook

                    try:
                        IPython.embed(
                            display_banner=False,
                            colors="neutral",
                            confirm_exit=False,
                        )
                    finally:
                        sys.excepthook = old_excepthook

                    if trial == "shell":
                        # choose_trial wasn't called inside the shell session.
                        continue

                print()
                print(
                    f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]..."
                )

            print("* Parameters:")
            for name, value in render_parameters(trial).items():
                print(f"  * {name} = [bold]{value}[/]")

            # In-place merges consume the adapter. Do not reload the base model
            # just to display a menu or exit after an export.
            trial_ready = False

            # Bind the selected trial now. The next menu choice (e.g. "shell")
            # replaces the outer trial variable before a deferred restoration.
            def reset_trial_model(trial: FrozenTrial | Trial = trial) -> None:
                nonlocal trial_ready
                trial_ready = False
                ctx = Context(settings=settings, model=model)
                if refine_limit is not None:
                    selected = cast(FrozenTrial, trial)
                    values = list(
                        _refine_score_values(selected, objective_names, refine_limit)
                    )
                    if not reproduction_mode and (
                        selected.state != TrialState.COMPLETE
                        or selected.values != values
                        or selected not in completed_trials
                    ):
                        raise ValueError(
                            f"ARA refinement requires a saved eligible trial with KL ≤ {refine_limit} for export."
                        )
                if spar_opt:
                    if kl_limit is not None:
                        # Guard all restore paths, including shell selection and
                        # reproduction where a synthetic trial has no values.
                        scores_by_name = {
                            entry["name"]: entry["score"]["value"]
                            for entry in cast(FrozenTrial, trial).user_attrs.get(
                                "scores", ()
                            )
                        }
                        score_values = [
                            scores_by_name.get(name, math.nan)
                            for name in objective_names
                        ]
                        if (
                            not all(map(math.isfinite, score_values))
                            or score_values[1] > kl_limit
                            or (
                                not reproduction_mode
                                and cast(FrozenTrial, trial).values != score_values
                            )
                        ):
                            raise ValueError(
                                f"SparOpt requires KL ≤ {kl_limit} for export."
                            )
                    # Check support identity against this capture before any
                    # model mutation. Only a successful edit may be exported.
                    parameters = cast(
                        "SparOptParameters",
                        modifier.parameters_class.from_dict(
                            trial.user_attrs["parameters"]
                        ),
                    )
                    if parameters.selected_columns == 0 or (
                        not reproduction_mode
                        and cast(FrozenTrial, trial).state != TrialState.COMPLETE
                    ):
                        raise ValueError(
                            "SparOpt export requires a successful nonempty edit."
                        )
                    cast("SparOpt", modifier).validate_parameters(parameters)
                print("* Resetting model...")
                modifier.reset_model(ctx)
                print(f"* Modifying model using {modifier_name}...")
                if not spar_opt:
                    parameters = modifier.parameters_class.from_dict(
                        trial.user_attrs["parameters"]
                    )
                modifier.modify_model(ctx, parameters)
                trial_ready = True

            def ensure_trial_model():
                if not trial_ready:
                    reset_trial_model()

            reset_trial_model()
            restore_selection = reset_trial_model

            if nemo:
                from .nemo_cli import save_native

                save_native(cast("NemoModel", model), settings)
                continue

            action_loop_active = True

            while action_loop_active:
                # Ensure a predefined action is only executed once.
                if settings.model_action is not None:
                    action_loop_active = False

                if settings.model_action is None:
                    print()

                action = ask_if_unset(
                    settings.model_action,
                    questionary.select(
                        f"What do you want to do with the {settings.modified_model_type} model?",
                        choices=[
                            Choice(
                                title="Save the model to a local folder",
                                value="save",
                            ),
                            Choice(
                                title="Upload the model to Hugging Face",
                                value="upload",
                            ),
                            Choice(
                                title="Chat with the model",
                                value="chat",
                            ),
                            Choice(
                                title="Benchmark the model",
                                value="benchmark",
                            ),
                            Choice(
                                title="Exit program"
                                if reproduction_mode
                                else "Return to the trial selection menu",
                                value="",
                            ),
                        ],
                        style=Style([("highlighted", "reverse")]),
                    ),
                )

                if action is None or action == "":
                    if reproduction_mode:
                        return
                    else:
                        break

                # All actions are wrapped in a try/except block so that if an error occurs,
                # another action can be tried, instead of the program crashing and losing
                # the optimized model.
                try:
                    match action:
                        case "save":
                            save_directory = ask_if_unset(
                                settings.save_directory,
                                questionary.path(
                                    "Path to the folder:",
                                    only_directories=True,
                                ),
                            )
                            if not save_directory:
                                continue

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue

                            ensure_trial_model()
                            if strategy == ExportStrategy.ADAPTER:
                                print("Saving LoRA adapter...")
                                model.model.save_pretrained(
                                    save_directory,
                                    max_shard_size=settings.max_shard_size,
                                )
                            else:
                                print("Saving merged model...")
                                try:
                                    model.get_merged_model().save_pretrained(
                                        save_directory,
                                        max_shard_size=settings.max_shard_size,
                                    )
                                finally:
                                    trial_ready = not model.needs_reload
                                    empty_cache()
                                model.tokenizer.save_pretrained(save_directory)
                                if model.processor is not None:
                                    model.processor.save_pretrained(save_directory)

                            print(f"Model saved to [bold]{save_directory}[/].")

                            if reproduction_mode:
                                print("Verifying hashes of weight files...")

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_path = Path(save_directory) / filename

                                    if file_path.exists():
                                        sha256 = get_file_sha256(file_path)

                                        if sha256.lower() == original_sha256.lower():
                                            print(
                                                f"[bold]{filename}:[/] [green]Hash matches[/]"
                                            )
                                        else:
                                            print(
                                                f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                            )
                                    else:
                                        print(
                                            f"[bold]{filename}:[/] [red]File not found[/]"
                                        )

                        case "upload":
                            # We don't use huggingface_hub.login() because that stores the token on disk,
                            # and since this program will often be run on rented or shared GPU servers,
                            # it's better to not persist credentials.
                            token = huggingface_hub.get_token()
                            if not token:
                                # NOTE: Unlike for most other values obtained from interactive inputs, it is
                                #       not possible to set the token via the settings. This is a security
                                #       precaution to prevent exporting the token under all circumstances.
                                #       For scripting, the correct way to set the token is through the HF_TOKEN
                                #       environment variable, or through the HF token file.
                                token = questionary.password(
                                    "Hugging Face access token:"
                                ).ask()
                            if not token:
                                continue

                            user = huggingface_hub.whoami(token)
                            fullname = user.get(
                                "fullname",
                                user.get("name", "unknown user"),
                            )
                            email = user.get("email", "no email found")
                            print(f"Logged in as [bold]{fullname} ({email})[/]")

                            repo_id = ask_if_unset(
                                settings.upload_repo_id,
                                questionary.text(
                                    "Name of repository:",
                                    default=f"{user['name']}/{Path(settings.model).name}-heretic",
                                ),
                            )
                            if not repo_id:
                                continue

                            visibility = ask_if_unset(
                                None
                                if settings.upload_repo_private is None
                                else (
                                    "Private"
                                    if settings.upload_repo_private
                                    else "Public"
                                ),
                                questionary.select(
                                    "Should the repository be public or private?",
                                    choices=[
                                        "Public",
                                        "Private",
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ),
                            )
                            if visibility is None:
                                continue
                            private = visibility == "Private"

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue

                            # Reproducibility requires that the model and all datasets
                            # are available on the Hugging Face Hub (not local paths),
                            # that all datasets are pinned to a commit (an unpinned
                            # dataset was likely loaded from a local cache), and that
                            # only built-in plugins are used (external plugins cannot
                            # be resolved when reproducing).
                            dataset_specifications: list[DatasetSpecification] = [
                                *evaluator.get_dataset_specifications(),
                                *modifier.get_dataset_specifications(),
                            ]
                            is_reproducible = (
                                is_hf_path(settings.model)
                                and all(
                                    is_dataset_specification_reproducible(specification)
                                    for specification in dataset_specifications
                                )
                                and evaluator.all_scorers_reproducible()
                                and evaluator.all_scorers_builtin()
                                and modifier.reproducible
                                and is_builtin_plugin(modifier_entry.config.plugin)
                                and not reproduction_mode
                            )

                            if is_reproducible:
                                if settings.upload_reproducibility_information is None:
                                    print(
                                        "Heretic can add information to the repository that allows others to reproduce the model. "
                                        "This is optional, but valuable to the community as both a learning tool and to preserve computational work already done. "
                                        "Guaranteeing reproducibility requires basic system information (Python and OS version, CPU and GPU/accelerator info) "
                                        "as tensor operations can give different results in different system environments. "
                                        "[bold]The information does not include any file system paths or other private data.[/]"
                                    )

                                reproducibility_information = ask_if_unset(
                                    settings.upload_reproducibility_information,
                                    questionary.select(
                                        "Which reproducibility information do you want to add?",
                                        choices=[
                                            Choice(
                                                title="Full: Settings, package versions, and system information",
                                                value="full",
                                            ),
                                            Choice(
                                                title="Basic: Settings and package versions",
                                                value="basic",
                                            ),
                                            Choice(
                                                title="Don't add any reproducibility information",
                                                value="none",
                                            ),
                                        ],
                                        style=Style([("highlighted", "reverse")]),
                                    ),
                                )
                                if reproducibility_information is None:
                                    continue
                            else:
                                reproducibility_information = "none"

                            ensure_trial_model()
                            if strategy == ExportStrategy.ADAPTER:
                                print("Uploading LoRA adapter...")
                                model.model.push_to_hub(
                                    repo_id,  # ty: ignore[invalid-argument-type]
                                    private=private,
                                    max_shard_size=settings.max_shard_size,
                                    token=token,
                                )
                            else:
                                print("Uploading merged model...")
                                try:
                                    model.get_merged_model().push_to_hub(
                                        repo_id,  # ty: ignore[invalid-argument-type]
                                        private=private,
                                        max_shard_size=settings.max_shard_size,
                                        token=token,
                                    )
                                finally:
                                    trial_ready = not model.needs_reload
                                    empty_cache()
                                model.tokenizer.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )
                                if model.processor is not None:
                                    model.processor.push_to_hub(
                                        repo_id,
                                        private=private,
                                        token=token,
                                    )

                            if is_hf_path(settings.model):
                                card = ModelCard.load(settings.model)
                            else:
                                card_path = (
                                    Path(settings.model)
                                    / huggingface_hub.constants.REPOCARD_NAME
                                )
                                if card_path.exists():
                                    card = ModelCard.load(card_path)
                                else:
                                    card = None

                            if card is not None:
                                if card.data is None:
                                    card.data = ModelCardData()
                                if card.data.tags is None:
                                    card.data.tags = []
                                if "heretic" not in card.data.tags:
                                    card.data.tags.append("heretic")
                                for tag in settings.upload_tags:
                                    if tag not in card.data.tags:
                                        card.data.tags.append(tag)
                                if (
                                    reproducibility_information != "none"
                                    and "reproducible" not in card.data.tags
                                ):
                                    card.data.tags.append("reproducible")

                                # Must be a Hugging Face Hub repository ID,
                                # so local paths are excluded.
                                if is_hf_path(settings.model):
                                    card.data.base_model = settings.model

                                card.text = (
                                    get_readme_intro(
                                        settings,
                                        modifier,
                                        trial,
                                        reproducibility_information != "none",
                                    )
                                    + card.text
                                )
                                card.push_to_hub(repo_id, token=token)

                            if reproducibility_information != "none":
                                # Record the final effective plugin settings so that the
                                # exported config.toml and reproduce.json reflect the exact
                                # configuration that was used.
                                write_plugin_settings_to_config()
                                # Refresh the settings stored in the study journal to allow
                                # continuation with the current plugin state.
                                study.set_user_attr(
                                    "settings",
                                    settings.model_dump_json(),
                                )

                                # Set the number of trials to the number of actual completed trials
                                # for the reproduction configuration.
                                # These updates are deliberately *not* written to the journal,
                                # because the purpose of the journal is continuing the study with
                                # more trials, and potentially choosing a different export strategy.
                                current_n_trials = settings.n_trials
                                if spar_opt or refine:
                                    settings.n_trials = terminal_count(study)
                                else:
                                    settings.n_trials = (
                                        len(study.trials)
                                        if max_trials is None
                                        else len(completed_trials)
                                    )
                                current_export_strategy = settings.export_strategy
                                settings.export_strategy = strategy

                                try:
                                    upload_reproduce_folder(
                                        repo_id,
                                        settings,
                                        dataset_specifications,
                                        token,
                                        checkpoint_path=study_checkpoint_file,
                                        trial=trial,
                                        include_system_information=(
                                            reproducibility_information == "full"
                                        ),
                                    )
                                finally:
                                    settings.export_strategy = current_export_strategy
                                    if max_trials is not None or spar_opt or refine:
                                        settings.n_trials = current_n_trials

                            print(f"Model uploaded to [bold]{repo_id}[/].")

                            if reproduction_mode:
                                print("Verifying hashes of weight files...")

                                api = HfApi()
                                model_info = api.model_info(
                                    repo_id,
                                    files_metadata=True,
                                    token=token,
                                )

                                if not model_info.siblings:
                                    raise RuntimeError(
                                        "Could not fetch uploaded model hashes."
                                    )

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_found = False

                                    for file in model_info.siblings:
                                        if file.rfilename == filename:
                                            sha256 = getattr(file, "lfs", {}).get(
                                                "sha256"
                                            )
                                            if not sha256:
                                                raise RuntimeError(
                                                    "Could not fetch uploaded model hashes."
                                                )

                                            if (
                                                sha256.lower()
                                                == original_sha256.lower()
                                            ):
                                                print(
                                                    f"[bold]{filename}:[/] [green]Hash matches[/]"
                                                )
                                            else:
                                                print(
                                                    f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                                )

                                            file_found = True
                                            break

                                    if not file_found:
                                        print(
                                            f"[bold]{filename}:[/] [red]File not found[/]"
                                        )

                        case "chat":
                            print()
                            print(
                                "[cyan]Press Ctrl+C at any time to return to the menu.[/]"
                            )

                            chat = [
                                {"role": "system", "content": settings.system_prompt},
                            ]

                            while True:
                                try:
                                    message = questionary.text(
                                        "User:",
                                        qmark=">",
                                    ).unsafe_ask()
                                    if not message:
                                        break
                                    ensure_trial_model()
                                    chat.append({"role": "user", "content": message})

                                    print("[bold]Assistant:[/] ", end="")
                                    response = model.stream_chat_response(chat)
                                    chat.append(
                                        {"role": "assistant", "content": response}
                                    )
                                except (KeyboardInterrupt, EOFError):
                                    # Ctrl+C/Ctrl+D
                                    break

                        case "benchmark":
                            benchmarks = questionary.checkbox(
                                "Which benchmarks do you want to run?",
                                [
                                    Choice(
                                        title=f"{benchmark.name}: {benchmark.description}",
                                        value=benchmark,
                                    )
                                    for benchmark in settings.benchmarks
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ).ask()
                            if not benchmarks:
                                continue

                            scope = questionary.select(
                                (
                                    f"Do you want to benchmark the original model along with the {settings.modified_model_type} model? "
                                    "Benchmarking both models allows you to compare the scores, but it takes twice as much time."
                                ),
                                choices=[
                                    f"Benchmark only the {settings.modified_model_type} model",
                                    "Benchmark both models",
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ).ask()
                            if scope is None:
                                continue
                            benchmark_original_model = scope == "Benchmark both models"

                            ensure_trial_model()
                            hflm = HFLM(
                                pretrained=model.model,
                                tokenizer=model.tokenizer,  # ty:ignore[invalid-argument-type]
                                batch_size="auto",
                            )

                            table = Table()
                            table.add_column("Benchmark")
                            table.add_column("Metric")
                            if benchmark_original_model:
                                table.add_column("This model", justify="right")
                                table.add_column("Original model", justify="right")
                            else:
                                table.add_column("Value", justify="right")

                            def format_value(value: Any) -> str:
                                if isinstance(
                                    value,
                                    (float, np.floating),
                                ):
                                    return f"{value:.4f}"
                                else:
                                    return f"{value}"

                            try:
                                first_benchmark = True

                                for benchmark in benchmarks:
                                    print(
                                        f"Running benchmark [bold]{benchmark.name}[/]..."
                                    )

                                    def get_results() -> dict[str, Any]:
                                        results = lm_eval.simple_evaluate(
                                            model=hflm,
                                            tasks=[benchmark.task],
                                        )
                                        return results["results"][benchmark.task]

                                    results = get_results()
                                    if benchmark_original_model:
                                        with model.model.disable_adapter():  # ty:ignore[call-non-callable]
                                            original_results = get_results()

                                    first_row = True

                                    for metric, value in results.items():
                                        # Skip non-metrics.
                                        if metric in ["name", "alias", "sample_len"]:
                                            continue

                                        if first_row and not first_benchmark:
                                            if benchmark_original_model:
                                                table.add_row("", "", "", "")
                                            else:
                                                table.add_row("", "", "")

                                        cells = [
                                            benchmark.name if first_row else "",
                                            metric,
                                            format_value(value),
                                        ]
                                        if benchmark_original_model:
                                            cells.append(
                                                format_value(original_results[metric])
                                            )
                                        table.add_row(*cells)

                                        first_row = False
                                        first_benchmark = False
                            except KeyboardInterrupt:
                                pass
                            finally:
                                # HFLM holds a reference to the full PEFT model.
                                del hflm

                            # The benchmark run might have been cancelled by the user
                            # before any benchmark was completed, so we only print results
                            # if there actually are some.
                            if table.rows:
                                print(table)

                except Exception as error:
                    formatted = format_exception(error)
                    if "\n" in formatted:
                        print(f"[red]Error:\n{formatted}[/]")
                    else:
                        print(f"[red]Error: {formatted}[/]")


def main():
    rich.traceback.install()

    try:
        run()
    except BaseException as error:
        # Transformers appears to handle KeyboardInterrupt (or BaseException)
        # internally in some places, which can re-raise a different error in the handler,
        # masking the root cause. We therefore check both the error itself and its context.
        if isinstance(error, KeyboardInterrupt) or isinstance(
            error.__context__, KeyboardInterrupt
        ):
            print()
            print("[red]Shutting down...[/]")
        else:
            raise
