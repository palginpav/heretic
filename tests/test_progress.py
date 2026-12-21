# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import sys
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch
from rich.console import Console
from rich.progress import Progress
from torch import Tensor
from transformers import BatchEncoding

from heretic.config import Settings
from heretic.model import Model, ModuleIO, _count_generated_tokens
from heretic.plugin import Context
from heretic.progress import (
    Advance,
    EstimatedRemainingColumn,
    GeneratedTokenRateColumn,
    track_layers,
    work_progress,
    work_status,
)
from heretic.scorers.bert_classifier import BERTClassifier
from heretic.scorers.bert_classifier import Settings as ClassifierSettings
from heretic.utils import Prompt


class TerminalProgressTests(unittest.TestCase):
    def test_slow_first_batch_has_eta_and_token_rate(self) -> None:
        now = 0.0
        progress = Progress(get_time=lambda: now)
        task_id = progress.add_task(
            "Responses", total=5, completed_elapsed=0.0, generated_tokens=0
        )
        task = progress.tasks[0]
        eta = EstimatedRemainingColumn()
        rate = GeneratedTokenRateColumn()
        self.assertEqual(eta.render(task).plain, "ETA --:--:--")
        self.assertEqual(rate.render(task).plain, "-- tok/s")

        now = 90.0
        progress.update(
            task_id, advance=2, completed_elapsed=90.0, generated_tokens=900
        )
        self.assertEqual(eta.render(task).plain, "ETA 0:02:15")
        self.assertEqual(rate.render(task).plain, "10.0 tok/s")

        # More than Rich's default speed-estimate window elapses between samples.
        now = 180.0
        progress.update(
            task_id, advance=2, completed_elapsed=180.0, generated_tokens=1800
        )
        self.assertEqual(eta.render(task).plain, "ETA 0:00:45")
        self.assertEqual(rate.render(task).plain, "10.0 tok/s")
        now = 225.0
        progress.update(
            task_id, advance=1, completed_elapsed=225.0, generated_tokens=2250
        )
        self.assertEqual(eta.render(task).plain, "ETA 0:00:00")

    def test_progress_restores_streams_after_exception(self) -> None:
        stream = io.StringIO()
        console = Console(
            file=stream, force_terminal=True, force_interactive=True, width=80
        )
        stdout, stderr = sys.stdout, sys.stderr
        with patch("heretic.progress._terminal_console", return_value=console):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with work_progress(
                    "Prefix recheck", 5, "prompts", token_rate=True
                ) as advance:
                    assert advance is not None
                    advance(2, 20)
                    raise RuntimeError("interrupted")
        self.assertIs(sys.stdout, stdout)
        self.assertIs(sys.stderr, stderr)
        self.assertIn("Prefix recheck", stream.getvalue())
        self.assertIn("2/5 prompts", stream.getvalue())
        self.assertNotIn("100%", stream.getvalue())

    def test_layer_progress_closes_after_interruption(self) -> None:
        stream = io.StringIO()
        console = Console(
            file=stream, force_terminal=True, force_interactive=True, width=80
        )
        stdout, stderr = sys.stdout, sys.stderr
        with patch("heretic.progress._terminal_console", return_value=console):
            with self.assertRaises(KeyboardInterrupt):
                for index in track_layers(range(2, 5), "ARA"):
                    if index == 3:
                        raise KeyboardInterrupt
        self.assertIs(sys.stdout, stdout)
        self.assertIs(sys.stderr, stderr)
        self.assertIn("1/3 layers", stream.getvalue())
        self.assertNotIn("100%", stream.getvalue())

    def test_disabled_has_no_live_display(self) -> None:
        with (
            patch.dict("os.environ", {"HERETIC_PROGRESS": "0"}),
            patch("heretic.progress.Progress") as rich_progress,
        ):
            with work_progress("Responses", 5, "prompts") as advance:
                self.assertIsNone(advance)
            with work_status("Warm-up"):
                pass
        rich_progress.assert_not_called()

    def test_generated_token_count_ignores_trailing_padding(self) -> None:
        self.assertEqual(_count_generated_tokens([[3, 2, 0], [4, 5, 2]], 0, 2), 5)
        self.assertEqual(_count_generated_tokens([[3, 2, 2], [4, 5, 2]], 2, [1, 2]), 5)
        self.assertEqual(_count_generated_tokens([[2, 2], [4, 2]], 2, 2), 3)
        self.assertEqual(
            _count_generated_tokens(
                [[42, 248046, 248044, 248044]], 248044, [248046, 248044]
            ),
            2,
        )
        self.assertEqual(_count_generated_tokens([[3, 0], [4, 0]], None, 2), 4)


class BatchedProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = Model.__new__(Model)
        self.model.settings = cast(
            Settings, SimpleNamespace(batch_size=2, max_response_length=3)
        )
        self.prompts = [Prompt(system="", user=str(i)) for i in range(5)]
        self.events: list[tuple[str, int, str, list[tuple[int, int]]]] = []

    @contextmanager
    def record_progress(
        self, description: str, total: int, unit: str, **kwargs: Any
    ) -> Iterator[Advance]:
        advances: list[tuple[int, int]] = []
        self.events.append((description, total, unit, advances))

        def advance(count: int = 1, token_count: int = 0) -> None:
            advances.append((count, token_count))

        yield advance

    def test_responses_count_partial_batch_and_preserve_context_cache(self) -> None:
        def generate(
            batch: list[Prompt], **kwargs: Any
        ) -> tuple[BatchEncoding, Tensor]:
            input_ids = torch.ones(len(batch), 1, dtype=torch.long)
            generated = torch.tensor([[int(prompt.user) + 3, 2, 0] for prompt in batch])
            return BatchEncoding({"input_ids": input_ids}), torch.cat(
                (input_ids, generated), dim=1
            )

        def decode(sequences: list[list[int]], skip_special_tokens: bool) -> list[str]:
            self.assertTrue(skip_special_tokens)
            self.assertIsInstance(sequences, list)
            return [str(sequence[0]) for sequence in sequences]

        self.model.tokenizer = cast(
            Any, SimpleNamespace(batch_decode=decode, pad_token_id=0, eos_token_id=2)
        )
        self.model.model = cast(
            Any, SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2))
        )
        with (
            patch.object(
                self.model, "generate", side_effect=generate
            ) as mocked_generate,
            patch("heretic.model.work_progress", side_effect=self.record_progress),
        ):
            ctx = Context(self.model.settings, self.model)
            expected = [str(i + 3) for i in range(5)]
            self.assertEqual(ctx.get_responses(self.prompts), expected)
            self.assertEqual(ctx.get_responses(self.prompts), expected)
            self.assertEqual(mocked_generate.call_count, 3)
        self.assertEqual(
            self.events, [("Responses", 5, "prompts", [(2, 4), (2, 4), (1, 2)])]
        )

    def test_residuals_logits_and_module_io_count_partial_batches(self) -> None:
        def values(batch: list[Prompt]) -> Tensor:
            return torch.tensor([[float(prompt.user)] for prompt in batch])

        def residuals(batch: list[Prompt], **kwargs: Any) -> Tensor:
            return values(batch).unsqueeze(1)

        def module_io(batch: list[Prompt]) -> ModuleIO:
            io_values = values(batch)
            return [{"component": {0: (io_values, 2 * io_values)}}]

        with (
            patch.object(self.model, "get_residuals", side_effect=residuals),
            patch.object(self.model, "get_logits", side_effect=values),
            patch.object(self.model, "get_module_io", side_effect=module_io),
            patch.object(self.model, "get_layers", return_value=[None]),
            patch("heretic.model.work_progress", side_effect=self.record_progress),
            patch("heretic.progress.work_progress", side_effect=self.record_progress),
        ):
            expected = values(self.prompts)
            self.assertTrue(
                torch.equal(
                    self.model.get_residuals_batched(self.prompts),
                    expected.unsqueeze(1),
                )
            )
            self.assertTrue(
                torch.equal(
                    self.model.get_residuals_mean(self.prompts),
                    expected.mean(dim=0).unsqueeze(0),
                )
            )
            self.assertTrue(
                torch.equal(self.model.get_logits_batched(self.prompts), expected)
            )
            inputs, outputs = self.model.get_module_io_batched(self.prompts)[0][
                "component"
            ][0]
            self.assertTrue(torch.equal(inputs, expected))
            self.assertTrue(torch.equal(outputs, 2 * expected))
        prompt_advances = [(2, 0), (2, 0), (1, 0)]
        self.assertEqual(
            self.events,
            [
                ("Residuals", 5, "prompts", prompt_advances),
                ("Mean residuals", 5, "prompts", prompt_advances),
                ("Logits", 5, "prompts", prompt_advances),
                ("Module I/O", 5, "prompts", prompt_advances),
                ("Aggregate module I/O", 1, "layers", [(1, 0)]),
            ],
        )

    def test_classifier_reports_elapsed_status_around_unchanged_pipeline(self) -> None:
        classifier = BERTClassifier(
            heretic_settings=self.model.settings,
            settings=ClassifierSettings(batch_size=2),
        )
        classifier.prompts = self.prompts[:2]
        classifier.pipeline = Mock(return_value=[{"label": "a"}, {"label": "b"}])
        responses = ["first", "second"]
        status_events = []

        @contextmanager
        def status(description: str) -> Iterator[None]:
            status_events.append(description)
            yield
            status_events.append("done")

        with patch("heretic.scorers.bert_classifier.work_status", side_effect=status):
            self.assertEqual(classifier._classify(responses), ["a", "b"])
        self.assertEqual(status_events, ["Classifying responses", "done"])
        classifier.pipeline.assert_called_once_with(
            [{"text": "0", "text_pair": "first"}, {"text": "1", "text_pair": "second"}],
            batch_size=2,
            truncation=True,
            max_length=classifier.settings.max_length,
        )


if __name__ == "__main__":
    unittest.main()
