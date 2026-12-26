# SPDX-License-Identifier: AGPL-3.0-or-later

"""Native NemoChonk configuration and checkpoint identity, independent of CUDA."""

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import questionary
from rich.markup import escape

from .config import ExportStrategy, ModifierConfig, QuantizationMethod, Settings
from .utils import print

if TYPE_CHECKING:
    from .nemo_model import NemoModel

_CLASSIC = "heretic.modifiers.ara.ARA"
_REFINE = "heretic.modifiers.ara_refine.RefineARA"
_PROJECT = Path(__file__).resolve().parents[2]
_SCORERS = [
    ("heretic.scorers.keyword_rate.KeywordRate", "minimize"),
    ("heretic.scorers.kl_divergence.KLDivergence", "minimize"),
]


def _identity(folder: Path) -> dict[str, Any]:
    # Hash small metadata, avoiding a full scan of the 60 GiB weight files.
    metadata = {}
    for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
        with (folder / name).open("rb") as file:
            digest = hashlib.sha256()
            for block in iter(lambda: file.read(1 << 20), b""):
                digest.update(block)
            metadata[name] = digest.hexdigest()
    shards = {}
    for path in sorted(folder.glob("consolidated-*.safetensors")):
        stat = path.stat()
        shards[path.name] = [stat.st_size, stat.st_mtime_ns]
    if not shards:
        raise ValueError("NemoChonk requires local consolidated safetensors shards.")
    return {"backend": "nemo-tp4-1627b12-v1", "metadata": metadata, "shards": shards}


def configure_nemo(settings: Settings) -> None:
    """Resolve native defaults before reading either the source or target study."""
    folder = Path(settings.model).resolve()
    if not folder.is_dir() or not (folder / "LICENSE.md").is_file():
        raise ValueError("NemoChonk requires a local native model directory.")
    settings.model = str(folder)
    if (
        "modifiers" not in settings.model_fields_set
        and os.environ.get("HERETIC_ARA_MODE") == "refine"
    ):
        settings.modifiers = [ModifierConfig(plugin=_REFINE)]
    if len(settings.modifiers) != 1 or settings.modifiers[0].plugin not in (
        _CLASSIC,
        _REFINE,
    ):
        raise ValueError("NemoChonk supports classic ARA and RefineARA only.")
    if [(s.plugin, s.optimization) for s in settings.scorers] != _SCORERS:
        raise ValueError(
            "NemoChonk requires KeywordRate then KLDivergence, both minimized."
        )
    if (
        settings.evaluate_model is not None
        or settings.collect_reproducibles is not None
        or settings.reproduce is not None
        or settings.enable_shell
        or settings.quantization != QuantizationMethod.NONE
        or os.environ.get("HERETIC_QUOKKA_MODE")
    ):
        raise ValueError("NemoChonk requires native ARA processing on 1CatRT.")
    if settings.model_action not in (None, "save", "exit"):
        raise ValueError("NemoChonk supports local save and exit only.")
    if settings.export_strategy not in (None, ExportStrategy.MERGE):
        raise ValueError("NemoChonk requires merged native export.")
    settings.export_strategy = ExportStrategy.MERGE
    if "batch_size" not in settings.model_fields_set:
        settings.batch_size = 1
    if settings.batch_size != 1:
        raise ValueError("NemoChonk requires batch_size=1.")
    if settings.max_response_length > 4096:
        raise ValueError("NemoChonk supports at most 4096 generated tokens.")
    if settings.response_prefix is None:
        settings.response_prefix = "[THINK][/THINK]"
    if "ara_refine_parents" not in settings.model_fields_set:
        settings.ara_refine_parents = None
    elif settings.ara_refine_parents is None:
        raise ValueError("Omit --ara-refine-parents for automatic selection.")
    if settings.modifiers[0].plugin == _REFINE:
        if "n_startup_trials" not in settings.model_fields_set:
            settings.n_startup_trials = 0
        if "study_checkpoint_dir" not in settings.model_fields_set:
            settings.study_checkpoint_dir = "checkpoints/ara-refine"

    checkpoint_dir = Path(settings.study_checkpoint_dir).resolve()
    if not checkpoint_dir.is_relative_to(_PROJECT) or checkpoint_dir.is_relative_to(
        folder
    ):
        raise ValueError(
            "NemoChonk checkpoints must be inside the project and outside the model folder."
        )
    assert settings.model_extra is not None
    settings.model_extra["nemo_backend"] = _identity(folder)


def save_native(model: "NemoModel", settings: Settings) -> None:
    """Offer only a local native merge, returning to trial selection on cancel."""
    if settings.model_action is None:
        action = questionary.select(
            "Save the merged native model?",
            choices=[
                questionary.Choice("Save to a local folder", value="save"),
                questionary.Choice("Return to trial selection", value=""),
            ],
        ).ask()
        if action != "save":
            return
    directory = settings.save_directory
    if directory is None:
        directory = questionary.path("Path to the folder:", only_directories=True).ask()
    if not directory:
        if settings.save_directory is not None:
            raise ValueError("NemoChonk requires a local export directory.")
        return
    destination = Path(directory)
    if not destination.resolve().is_relative_to(_PROJECT):
        raise ValueError("NemoChonk export must stay inside the project.")
    print(f"Saving native NemoChonk weights to [bold]{escape(directory)}[/]...")
    model.export_native(destination)
    print(f"Native model saved to [bold]{escape(directory)}[/].")
