# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from optuna.study import StudyDirection

from heretic import main
from heretic import model as model_module
from heretic.config import (
    ExportStrategy,
    InitOnlySettings,
    QuantizationMethod,
    Settings,
)
from heretic.scorer import Score

ROOT = Path(__file__).resolve().parents[1]


class LazyExportTests(unittest.TestCase):
    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        cache_tmp.mkdir(parents=True, exist_ok=True)
        self.assertTrue(cache_tmp.resolve().is_relative_to(ROOT))
        temporary = tempfile.TemporaryDirectory(dir=cache_tmp)
        self.addCleanup(temporary.cleanup)
        self.checkpoint = Path(temporary.name)
        self.events: list[str] = []
        self.adapter = Mock()
        self.merged = Mock()
        self.model = Mock(model=self.adapter, needs_reload=False, processor=None)
        self.model._fast_quokka.return_value = False
        self.modifier = Mock(
            max_trials=None, get_dataset_specifications=Mock(return_value=[])
        )
        self.evaluator = Mock(get_dataset_specifications=Mock(return_value=[]))
        self.evaluator.get_objective_names.return_value = ["score"]
        self.evaluator.get_objective_directions.return_value = [StudyDirection.MINIMIZE]
        results = [("score", Score(1.0, "1", "1"))]
        self.evaluator.get_scores.return_value = results
        self.evaluator.get_objective_values.return_value = (1.0,)
        self.evaluator.get_paired_score_records.return_value = [
            {"name": name, "score": dict(score.__dict__)} for name, score in results
        ]
        self.modifier.render_trial_parameters.return_value = {"alpha": 1}
        self.parameters = Mock(to_dict=Mock(return_value={"alpha": 1}))
        self.modifier.parameters_class.from_dict.return_value = self.parameters

        def suggest(*_):
            self.events.append("suggest")
            self.assertIsNotNone(self.model.model)
            self.assertFalse(self.model.needs_reload)
            return self.parameters

        def reset(_):
            self.events.append("reload" if self.model.needs_reload else "reset")
            self.model.model = self.adapter
            self.model.needs_reload = False

        def modify(*_):
            self.events.append("modify")
            self.assertIs(self.model.model, self.adapter)

        def merge():
            self.events.append("merge")
            self.assertIs(self.model.model, self.adapter)
            self.model.model = None
            self.model.needs_reload = True
            return self.merged

        self.modifier.suggest_parameters.side_effect = suggest
        self.modifier.reset_model.side_effect = reset
        self.modifier.modify_model.side_effect = modify
        self.model.get_merged_model.side_effect = merge
        self.adapter.save_pretrained.side_effect = lambda *_, **__: self.events.append(
            "adapter-save"
        )
        self.merged.save_pretrained.side_effect = lambda *_, **__: self.events.append(
            "merged-save"
        )
        self.merged.push_to_hub.side_effect = lambda *_, **__: self.events.append(
            "merged-upload"
        )
        self.adapter.push_to_hub.side_effect = lambda *_, **__: self.events.append(
            "adapter-upload"
        )
        self.model.stream_chat_response.side_effect = self.chat_response

    def chat_response(self, _):
        self.assertIs(self.model.model, self.adapter)
        self.events.append("chat")
        return "response"

    def run_session(
        self,
        actions: list[str],
        *,
        strategy: ExportStrategy = ExportStrategy.MERGE,
        trials: list[str] | None = None,
        chat_messages: list[str] | None = None,
        predefined: bool = False,
    ) -> None:
        settings = InitOnlySettings.model_validate(
            {
                "model": str(self.checkpoint / "source"),
                "study_checkpoint_dir": str(self.checkpoint),
                "n_trials": 1,
                "n_additional_trials": 1,
                "batch_size": 1,
                "response_prefix": "",
                "seed": 42,
                "checkpoint_action": "continue",
                "save_directory": str(self.checkpoint / "export"),
                "export_strategy": strategy,
                "upload_repo_id": "example/export",
                "upload_repo_private": True,
                "model_action": actions.pop(0) if predefined else None,
                "trial_index": 0 if predefined else None,
                "enable_shell": trials is not None and "shell" in trials,
            }
        )
        entry = SimpleNamespace(
            modifier=self.modifier, name="Generic", config=settings.modifiers[0]
        )
        remaining_trials = ["first", ""] if trials is None else trials
        messages = [] if chat_messages is None else chat_messages

        def select(message, *, choices, **kwargs):
            if message == "Which trial do you want to use?" and not predefined:
                value = remaining_trials.pop(0)
                if value == "first":
                    value = choices[0].value
            elif message.startswith("What do you want to do with") and not predefined:
                value = actions.pop(0)
            else:
                value = None
            return Mock(ask=Mock(return_value=value))

        def ask_text(message, **kwargs):
            if message == "User:":
                return Mock(unsafe_ask=Mock(return_value=messages.pop(0)))
            return Mock()

        with (
            patch.object(main, "Settings", wraps=Settings, return_value=settings),
            patch.object(main, "quokka_mode", return_value=None),
            patch.object(main, "require_v100"),
            patch.object(main, "Model", return_value=self.model),
            patch.object(main, "Evaluator", return_value=self.evaluator),
            patch.object(main, "load_and_init_modifiers", return_value=[entry]),
            patch.object(main, "get_accelerator_info", return_value="CPU"),
            patch.object(main, "print"),
            patch.object(main, "print_memory_usage"),
            patch.object(main, "empty_cache"),
            patch.object(main.questionary, "select", side_effect=select),
            patch.object(main.questionary, "text", side_effect=ask_text),
            patch.object(main.questionary, "path", return_value=Mock()),
            patch.object(main.transformers, "set_seed"),
            patch.object(main.torch, "set_grad_enabled"),
            patch.object(main.huggingface_hub, "get_token", return_value="fake-token"),
            patch.object(main.huggingface_hub, "whoami", return_value={"name": "test"}),
            patch.object(main, "is_hf_path", return_value=False),
            patch.object(sys, "argv", ["heretic", "--model", settings.model]),
            patch.dict(os.environ, {"HERETIC_SPAR_OPT_MODE": "0"}),
        ):
            main.run()
        self.assertEqual(actions, [])

    def test_merge_save_returns_to_trial_menu_without_reload(self) -> None:
        self.run_session(["save", ""])
        self.assertEqual(self.events[-2:], ["merge", "merged-save"])
        self.assertTrue(self.model.needs_reload)
        self.model.tokenizer.save_pretrained.assert_called_once()
        self.assertEqual(self.events.count("reset"), 2)
        self.assertNotIn("reload", self.events)

    def test_predefined_merge_save_exits_without_reload(self) -> None:
        self.run_session(["save"], predefined=True)
        self.assertEqual(self.events[-2:], ["merge", "merged-save"])
        self.assertTrue(self.model.needs_reload)
        self.assertNotIn("reload", self.events)

    def test_shell_after_merge_recovers_the_selected_trial_on_demand(self) -> None:
        with patch.object(
            main.IPython, "embed", side_effect=lambda **_: self.events.append("shell")
        ):
            self.run_session(["save", ""], trials=["first", "shell", "shell", ""])
        self.assertEqual(
            self.events[-5:], ["merged-save", "reload", "modify", "shell", "shell"]
        )
        self.assertEqual(self.events.count("reload"), 1)
        self.modifier.parameters_class.from_dict.assert_called_with({"alpha": 1})

    def test_adapter_save_and_chat_do_not_reload(self) -> None:
        self.run_session(
            ["save", "chat", ""],
            strategy=ExportStrategy.ADAPTER,
            chat_messages=["hello", ""],
        )
        self.assertEqual(self.events[-2:], ["adapter-save", "chat"])
        self.assertEqual(self.events.count("reset"), 2)
        self.assertFalse(self.model.needs_reload)
        self.assertNotIn("reload", self.events)

    def test_merge_save_then_chat_restores_same_trial_only_once(self) -> None:
        self.run_session(["save", "chat", ""], chat_messages=["hello", "again", ""])
        self.assertEqual(
            self.events[-6:],
            ["merge", "merged-save", "reload", "modify", "chat", "chat"],
        )
        self.assertEqual(self.events.count("reload"), 1)

    def test_cancelled_chat_after_merge_does_not_reload(self) -> None:
        self.run_session(["save", "chat", ""], chat_messages=[""])
        self.assertEqual(self.events[-2:], ["merge", "merged-save"])
        self.assertNotIn("reload", self.events)

    def test_merge_upload_then_repeated_merge_reconstructs(self) -> None:
        self.run_session(["upload", "save", ""])
        self.assertEqual(
            self.events[-6:],
            ["merge", "merged-upload", "reload", "modify", "merge", "merged-save"],
        )
        self.model.tokenizer.push_to_hub.assert_called_once()
        self.assertTrue(self.model.needs_reload)

    def test_failed_merge_export_recovers_on_next_real_action(self) -> None:
        def fail(*_, **__):
            self.events.append("failed-save")
            raise OSError("simulated write failure")

        self.merged.save_pretrained.side_effect = fail
        self.run_session(["save", "chat", ""], chat_messages=["hello", ""])
        self.assertEqual(
            self.events[-5:], ["merge", "failed-save", "reload", "modify", "chat"]
        )
        self.model.tokenizer.save_pretrained.assert_not_called()

    def test_new_trials_after_merge_restore_before_model_dependent_suggestion(
        self,
    ) -> None:
        self.run_session(["save", ""], trials=["first", "continue", ""])
        self.assertEqual(
            self.events[-5:], ["merge", "merged-save", "reload", "suggest", "modify"]
        )
        self.assertEqual(self.events.count("reload"), 1)


class ModelMergeOwnershipTests(unittest.TestCase):
    def test_in_place_merge_releases_peft_wrapper_on_success_and_failure(self) -> None:
        class FakePeft:
            merge_and_unload = Mock()

        model = model_module.Model.__new__(model_module.Model)
        model.settings = InitOnlySettings.model_validate({"model": "example/model"})
        for error in (None, OSError("partial merge")):
            with self.subTest(error=error):
                merged = Mock()
                adapter = FakePeft()
                adapter.merge_and_unload.return_value = merged
                adapter.merge_and_unload.side_effect = error
                model.model = adapter
                model.needs_reload = False
                with (
                    patch.object(model_module, "PeftModel", FakePeft),
                    patch.object(
                        model_module, "work_status", return_value=nullcontext()
                    ),
                    patch.object(model_module, "print"),
                ):
                    if error is None:
                        self.assertIs(model.get_merged_model(), merged)
                    else:
                        with self.assertRaises(OSError):
                            model.get_merged_model()
                self.assertIsNone(model.model)
                self.assertTrue(model.needs_reload)

    def test_quantized_merge_preserves_loaded_adapter(self) -> None:
        class FakePeft:
            named_parameters = Mock(return_value=[])
            dtype = "float16"

        model = model_module.Model.__new__(model_module.Model)
        model.settings = InitOnlySettings.model_validate(
            {"model": "example/model", "quantization": QuantizationMethod.BNB_4BIT}
        )
        adapter = FakePeft()
        model.model = adapter
        model.needs_reload = False
        model.trusted_models = set()
        model.revision_kwargs = {}
        model.peft_config = Mock()
        cpu_peft = Mock(named_parameters=Mock(return_value=[]))
        with (
            patch.object(model_module, "PeftModel", FakePeft),
            patch.object(model_module, "get_model_class", return_value=Mock()),
            patch.object(model_module, "get_peft_model", return_value=cpu_peft),
            patch.object(model_module, "work_status", return_value=nullcontext()),
            patch.object(model_module, "print"),
        ):
            self.assertIs(
                model.get_merged_model(), cpu_peft.merge_and_unload.return_value
            )
        self.assertIs(model.model, adapter)
        self.assertFalse(model.needs_reload)


if __name__ == "__main__":
    unittest.main()
