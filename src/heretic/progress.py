# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import Protocol

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.text import Text


class Advance(Protocol):
    def __call__(self, count: int = 1, token_count: int = 0) -> None: ...


def _terminal_console() -> Console | None:
    if os.environ.get("HERETIC_PROGRESS") == "0":
        return None
    console = Console(stderr=True, highlight=False)
    return console if console.is_interactive else None


class EstimatedRemainingColumn(ProgressColumn):
    def render(self, task: Task) -> Text:
        elapsed = task.fields["completed_elapsed"]
        if task.finished:
            remaining = 0.0
        elif not task.completed or not elapsed or task.total is None:
            return Text("ETA --:--:--", style="progress.remaining")
        else:
            # Estimate from all completed work, including the first batch. Rich's
            # sliding-window speed estimate can lose every sample in slow runs.
            remaining = elapsed * (task.total - task.completed) / task.completed
        return Text(
            f"ETA {timedelta(seconds=math.ceil(remaining))}",
            style="progress.remaining",
        )


class GeneratedTokenRateColumn(ProgressColumn):
    def render(self, task: Task) -> Text:
        elapsed = task.fields["completed_elapsed"]
        if not elapsed:
            return Text("-- tok/s")
        rate = task.fields["generated_tokens"] / elapsed
        return Text(f"{rate:.1f} tok/s")


@contextmanager
def work_progress(
    description: str,
    total: int,
    unit: str,
    *,
    token_rate: bool = False,
    enabled: bool = True,
) -> Iterator[Advance | None]:
    """Display one local progress bar while processing a known amount of work."""
    console = _terminal_console() if total > 0 and enabled else None
    if console is None:
        yield None
        return

    compact = console.width < 100
    columns: list[ProgressColumn] = [
        TextColumn("{task.description}", markup=False),
        BarColumn(bar_width=6 if compact else None),
        TextColumn(f"{{task.completed:.0f}}/{{task.total:.0f}} {unit}"),
        TaskProgressColumn(),
    ]
    if not compact:
        columns.append(TextColumn("Elapsed"))
    columns.extend([TimeElapsedColumn(), EstimatedRemainingColumn()])
    if token_rate:
        columns.append(GeneratedTokenRateColumn())

    progress = Progress(
        *columns,
        console=console,
        refresh_per_second=4,
        transient=False,
    )
    task_id = progress.add_task(
        description,
        total=total,
        completed_elapsed=0.0,
        generated_tokens=0,
    )
    task = progress.tasks[0]

    def advance(count: int = 1, token_count: int = 0) -> None:
        progress.update(
            task_id,
            advance=count,
            completed_elapsed=task.elapsed,
            generated_tokens=task.fields["generated_tokens"] + token_count,
        )

    with progress:
        yield advance


def track_layers(
    indices: range, description: str, *, enabled: bool = True
) -> Iterator[int]:
    """Yield layer indices, counting each only after its work completes."""
    with work_progress(description, len(indices), "layers", enabled=enabled) as advance:
        if advance is None:
            yield from indices
        else:
            for index in indices:
                yield index
                advance()


@contextmanager
def work_status(description: str) -> Iterator[None]:
    """Show a spinner and elapsed time for an operation with no known total."""
    console = _terminal_console()
    if console is None:
        yield
        return

    progress = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}", markup=False),
        TextColumn("Elapsed"),
        TimeElapsedColumn(),
        console=console,
        refresh_per_second=4,
        transient=True,
    )
    progress.add_task(description, total=None)
    with progress:
        yield
