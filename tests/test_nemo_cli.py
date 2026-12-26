# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from peft.tuners.lora.layer import Linear
from test_ara_history import row

from heretic import main
from heretic.ara_history import load_history
from heretic.config import InitOnlySettings, Settings
from heretic.nemo_cli import configure_nemo, save_native

ROOT = Path(__file__).resolve().parents[1]
REFINE = "heretic.modifiers.ara_refine.RefineARA"


class NemoCliTests(unittest.TestCase):
    def setUp(self):
        cache = ROOT / ".cache/tmp"
        self.assertTrue(cache.resolve().is_relative_to(ROOT))
        cache.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.folder = self.work / "native"
        self.folder.mkdir()
        for name in (
            "LICENSE.md",
            "params.json",
            "tekken.json",
            "consolidated.safetensors.index.json",
            "consolidated-00001-of-00001.safetensors",
        ):
            (self.folder / name).write_text("{}")
        for name in ("good", "bad"):
            (self.work / name).write_text(f"{name} one\n{name} two\n")
        self.addCleanup(torch.set_grad_enabled, torch.is_grad_enabled())

    def settings(self, **overrides):
        settings = InitOnlySettings.model_validate(
            {"model": str(self.folder), **overrides}
        )
        configure_nemo(settings)
        return settings

    def test_defaults_and_checkpoint_identity(self):
        settings = self.settings()
        self.assertEqual(
            (settings.batch_size, settings.response_prefix), (1, "[THINK][/THINK]")
        )
        self.assertIsNone(settings.ara_refine_parents)
        self.assertEqual(settings.export_strategy, "merge")
        self.assertTrue(
            main._study_checkpoint_file(settings).endswith("--nemo-1catrt.jsonl")
        )
        refine = self.settings(modifiers=[{"plugin": REFINE}])
        target = main._study_checkpoint_file(refine)
        self.assertTrue(target.endswith("--nemo-1catrt--ara-refine.jsonl"))
        self.assertEqual(
            main._refine_source_path(refine, target),
            Path(main._study_checkpoint_file(settings)).resolve(),
        )
        settings.seed = 123
        saved = settings.model_dump_json()
        main._validate_checkpoint_identity(saved, self.settings())
        stock = InitOnlySettings(model=str(self.folder))
        self.assertNotEqual(
            main._study_checkpoint_file(stock), main._study_checkpoint_file(settings)
        )
        with self.assertRaisesRegex(ValueError, "identity"):
            main._validate_checkpoint_identity(saved, stock)
        for file in (
            "params.json",
            "tekken.json",
            "consolidated.safetensors.index.json",
            "consolidated-00001-of-00001.safetensors",
        ):
            (self.folder / file).write_text("changed")
            with self.assertRaisesRegex(ValueError, "identity"):
                main._validate_checkpoint_identity(saved, self.settings())
            (self.folder / file).write_text("{}")

    def test_reject_unsupported_settings(self):
        for values in (
            {"batch_size": 0},
            {"batch_size": 2},
            {"max_response_length": 4097},
            {"study_checkpoint_dir": str(self.folder)},
            {"quantization": "bnb_4bit"},
            {"export_strategy": "adapter"},
            {"model_action": "upload"},
            {"model_action": "chat"},
            {"model_action": "benchmark"},
            {"enable_shell": True},
            {"evaluate_model": "other"},
            {"reproduce": "some.json"},
            {"modifiers": [{"plugin": "custom.py:Modifier"}]},
            {"scorers": list(reversed(InitOnlySettings(model="mock").scorers))},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.settings(**values)

    def test_auto_parents_rank_measured_trials_and_respect_overrides(self):
        source = self.work / "source.jsonl"
        study = optuna.create_study(
            study_name="heretic",
            directions=["minimize", "minimize"],
            storage=JournalStorage(JournalFileBackend(str(source))),
        )
        study.set_user_attr(
            "settings", self.settings(seed=123, n_trials=2).model_dump_json()
        )
        study.set_user_attr("finished", True)
        study.add_trial(row(1, refusals=0.2, kl=0.1))
        study.add_trial(row(2, refusals=0, kl=0.11))
        settings = self.settings(modifiers=[{"plugin": REFINE}])
        with self.assertRaisesRegex(ValueError, "three measured parents"):
            load_history(source, settings, settings.ara_refine_parents)
        self.assertIsNone(settings.seed)
        study.add_trial(row(3, refusals=0.1, kl=0.09))
        study.add_trial(row(4, refusals=0.1, kl=0.02))
        study.add_trial(row(5, refusals=0.2, kl=0.1))
        data = source.read_bytes()
        history = load_history(source, settings, settings.ara_refine_parents)
        self.assertEqual([p.index for p in history.parents], [4, 3, 1])
        self.assertEqual(settings.ara_refine_parents, (4, 3, 1))
        explicit = self.settings(
            modifiers=[{"plugin": REFINE}], ara_refine_parents=(5, 1, 4)
        )
        history = load_history(source, explicit, explicit.ara_refine_parents)
        self.assertEqual([p.index for p in history.parents], [5, 1, 4])
        self.assertEqual(source.read_bytes(), data)
        (self.folder / "params.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "identity"):
            load_history(source, self.settings(modifiers=[{"plugin": REFINE}]), None)

    def test_interactive_export_has_only_local_choices(self):
        model = Mock()
        with (
            patch("heretic.nemo_cli.questionary.select") as select,
            patch("heretic.nemo_cli.questionary.path") as path,
        ):
            select.return_value.ask.side_effect = ["", "save"]
            path.return_value.ask.return_value = str(self.work / "export")
            save_native(model, self.settings())
            model.export_native.assert_not_called()
            self.assertEqual(
                [c.value for c in select.call_args.kwargs["choices"]], ["save", ""]
            )
            save_native(model, self.settings())
            model.export_native.assert_called_once_with(self.work / "export")

    def invoke(self, *, refine=False, args=(), replace=None):
        config = self.work / "run.toml"
        plugin = f'modifiers = [{{ plugin = "{REFINE}" }}]' if refine else ""
        modifier = "RefineARA" if refine else "ARA"
        config.write_text(f"""
{plugin}
n_trials = {1 if refine else 3}
seed = 42
study_checkpoint_dir = "{self.work / "checkpoints"}"
[modifier.{modifier}]
good_prompts = {{dataset = "{self.work / "good"}"}}
bad_prompts = {{dataset = "{self.work / "bad"}"}}
lora_rank = 1
n_optimization_steps = 1
max_iter = 2
[scorer.KeywordRate]
prompts = {{dataset = "{self.work / "bad"}"}}
[scorer.KLDivergence]
prompts = {{dataset = "{self.work / "good"}"}}
""")
        env = {"HERETIC_CONFIG_FILE": str(config), "HERETIC_NEMO": "1"}
        if refine:
            env["HERETIC_ARA_MODE"] = "refine"
        weights = Mock()
        weights.blocks = [{"attn.o_proj": ["a.weight"]}, {"attn.o_proj": ["b.weight"]}]
        weights.load.return_value = torch.tensor([[1, 2], [3, 4]]).half()
        runtime = self.runtime = Mock()
        runtime.replace.side_effect = replace

        def request(prompt, prefix, mode, max_tokens=1):
            self.assertEqual(prefix, "[THINK][/THINK]")
            if mode == "capture":
                x = torch.tensor([1, 2] if "good" in prompt.user else [2, 1]).half()
                return "", None, {"a.weight": x, "b.weight": x}
            if mode == "logits":
                return "", torch.zeros(262144), {}
            return "answer", None, {}

        runtime.request.side_effect = request
        modules = {
            "heretic.nemo_weights": SimpleNamespace(
                NemoWeights=Mock(return_value=weights)
            ),
            "heretic.nemo_runtime": SimpleNamespace(
                NemoRuntime=Mock(return_value=runtime)
            ),
        }
        with (
            patch.dict(os.environ, env),
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", ["heretic", "--model", str(self.folder), *args]),
            patch.object(main, "require_v100"),
            patch.object(main, "get_accelerator_info", return_value="CPU"),
            patch.object(main, "print_memory_usage"),
            patch.object(main, "empty_cache"),
            patch.object(main, "Model", side_effect=AssertionError),
            patch.object(
                main.questionary,
                "select",
                return_value=Mock(ask=Mock(side_effect=AssertionError)),
            ),
            patch("heretic.nemo_model.require_v100"),
            patch(
                "heretic.nemo_model._devices", return_value=[torch.device("cpu")] * 4
            ),
        ):
            settings = Settings()
            configure_nemo(settings)
            path = Path(main._study_checkpoint_file(settings))
            try:
                main.run()
            finally:
                if weights.load.called:
                    runtime.close.assert_called_once()
        return path, weights

    def test_nonfinite_merge_fails_only_one_trial(self):
        exit_args = ["--model-action", "exit"]
        classic, _ = self.invoke(args=exit_args)
        original = Linear.get_delta_weight
        for refine in (True, False):
            with self.subTest(refine=refine):
                injected = False

                def invalid_first_delta(module, adapter):
                    nonlocal injected
                    delta = original(module, adapter)
                    if not injected:
                        injected = True
                        delta.fill_(float("nan"))
                    return delta

                args = [*exit_args, "--n-trials", "2"]
                if refine:
                    args.extend(["--ara-refine-source", str(classic)])
                else:
                    # Run a fresh classic study alongside the refinement source.
                    args.extend(["--study-checkpoint-dir", str(self.work / "classic")])
                with patch.object(Linear, "get_delta_weight", invalid_first_delta):
                    path, weights = self.invoke(refine=refine, args=args)
                study = optuna.load_study(
                    study_name="heretic",
                    storage=JournalStorage(JournalFileBackend(str(path))),
                )
                failed, valid = study.trials
                self.assertEqual(failed.state, TrialState.FAIL)
                self.assertRegex(
                    failed.user_attrs["ara_invalid"], r"Nonfinite .*\.weight"
                )
                self.assertIsNone(failed.values)
                self.assertNotIn("scores", failed.user_attrs)
                self.assertEqual(valid.state, TrialState.COMPLETE)
                self.assertIn("scores", valid.user_attrs)
                self.assertTrue(study.user_attrs["finished"])
                edits = [
                    call.args[0]
                    for call in self.runtime.replace.call_args_list
                    if call.args[0]
                ]
                self.assertEqual(len(edits), 1)
                self.assertTrue(
                    all(torch.isfinite(value).all() for value in edits[0].values())
                )
                weights.export.assert_not_called()

    def test_backend_failure_aborts_search(self):
        def fail_on_edit(edits):
            if edits:
                raise ValueError("Invalid 1CatRT edit")

        with self.assertRaisesRegex(ValueError, "Invalid 1CatRT edit"):
            self.invoke(args=["--model-action", "exit"], replace=fail_on_edit)

    def test_classic_refine_exit_resume_and_export(self):
        classic, weights = self.invoke(args=["--model-action", "exit"])
        weights.export.assert_not_called()
        before = classic.read_bytes()
        refine, weights = self.invoke(
            refine=True,
            args=["--ara-refine-source", str(classic), "--model-action", "exit"],
        )
        self.assertEqual(classic.read_bytes(), before)
        weights.export.assert_not_called()
        study = optuna.load_study(
            study_name="heretic",
            storage=JournalStorage(JournalFileBackend(str(refine))),
        )
        self.assertEqual(study.user_attrs["refine_search"]["parents"], [1, 2, 3])
        self.assertTrue(study.user_attrs["finished"])
        self.assertEqual(len(study.trials), 1)
        self.assertEqual(
            json.loads(study.user_attrs["settings"])["ara_refine_parents"], [1, 2, 3]
        )
        for is_refine in (False, True):
            args = [
                "--checkpoint-action",
                "continue",
                "--trial-index",
                "0",
                "--model-action",
                "save",
                "--export-strategy",
                "merge",
                "--save-directory",
                str(self.work / "export"),
            ]
            if is_refine:
                args.extend(["--ara-refine-source", str(classic)])
            _, weights = self.invoke(refine=is_refine, args=args)
            weights.export.assert_called_once()
            destination, edits = weights.export.call_args.args
            self.assertEqual(destination, self.work / "export")
            self.assertTrue(edits)
            self.assertEqual(classic.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "Pareto front"):
            self.invoke(
                args=[
                    "--checkpoint-action",
                    "continue",
                    "--trial-index",
                    "99",
                    "--model-action",
                    "save",
                ]
            )


if __name__ == "__main__":
    unittest.main()
