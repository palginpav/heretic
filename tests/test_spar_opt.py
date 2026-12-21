# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import tempfile
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import optuna
import torch
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import FixedTrial, TrialState
from peft.tuners.lora.layer import Linear
from test_sparbliteration import FakeHereticModel, context, modifier_for
from torch import Tensor

from heretic.config import Settings as HereticSettings
from heretic.modifier import Context
from heretic.modifiers._sparse import column_stats
from heretic.modifiers.spar_opt import Parameters, Settings, SparOpt
from heretic.modifiers.sparbliteration import Parameters as FixedParameters
from heretic.utils import Prompt


def modifier_for_search(fake: FakeHereticModel) -> tuple[SparOpt, Context]:
    modifier = SparOpt(cast(HereticSettings, SimpleNamespace()), Settings())
    return modifier, context(fake)


def adapter_deltas(fake: FakeHereticModel) -> dict[str, Tensor]:
    return {
        name: cast(Tensor, module.lora_B["default"].weight).detach()
        @ cast(Tensor, module.lora_A["default"].weight).detach()
        for name, module in fake.model.named_modules()
        if isinstance(module, Linear)
    }


class SparOptTests(unittest.TestCase):
    def setUp(self):
        self.previous_verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        self.addCleanup(optuna.logging.set_verbosity, self.previous_verbosity)

    def assert_deltas_equal(
        self, actual: dict[str, Tensor], expected: dict[str, Tensor]
    ):
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in actual.items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)

    def test_reference_trial_matches_fixed_recipe_and_edit_digest(self):
        fixed_model = FakeHereticModel(quokka=True)
        fixed, fixed_ctx = modifier_for(fixed_model)
        search_model = FakeHereticModel(quokka=True)
        search, search_ctx = modifier_for_search(search_model)
        with (
            patch(
                "heretic.modifiers.sparbliteration._stored_values", return_value=2000
            ),
            patch("heretic.modifiers.spar_opt._stored_values", return_value=2000),
        ):
            fixed.init(fixed_ctx)
            search.init(search_ctx)
        fixed_parameters = next(
            FixedParameters.from_dict(p)
            for p in fixed.fixed_schedule_parameters
            if p["recipe_id"] == "target-benign_w1_f0.01_a4"
        )
        self.assertEqual(
            search.initial_params,
            {
                "start_layer": 1,
                "end_layer": 4,
                "alpha": 4.0,
                "fraction": 0.01,
                "min_contrast": 0.002,
                "control_bound": 4.0,
                "policy": "benign-aware",
            },
        )
        self.assertFalse(hasattr(search, "max_trials"))
        self.assertIsNone(search.fixed_schedule_parameters)
        self.assertIs(search.parameters_class, Parameters)
        original = {
            name: p.detach().clone()
            for name, p in search_model.model.named_parameters()
            if ".base_layer." in name
        }
        p = search.suggest_parameters(search_ctx, FixedTrial(search.initial_params))
        self.assertGreater(p.selected_columns, 1)
        self.assertEqual(p.selected_columns, fixed_parameters.selected_columns)
        self.assertEqual(p.support_digest, fixed_parameters.support_digest)
        self.assertEqual(p, Parameters.from_dict(json.loads(json.dumps(p.to_dict()))))
        self.assertEqual(
            set(p.to_dict()),
            set(search.initial_params) | {"selected_columns", "support_digest"},
        )
        self.assertEqual(p.to_presentation_dict()["alpha"], "4")
        self.assertEqual(
            p.to_presentation_dict()["selected_columns"], str(p.selected_columns)
        )
        fixed.modify_model(fixed_ctx, fixed_parameters)
        search.modify_model(search_ctx, p)
        self.assert_deltas_equal(
            adapter_deltas(search_model), adapter_deltas(fixed_model)
        )
        for name, value in search_model.model.named_parameters():
            if name in original:
                torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        self.assertEqual(search_model.calls, 4)

    def test_adaptive_hundred_trials_are_seeded_and_capture_once(self):
        fake = FakeHereticModel(quokka=True)
        modifier, ctx = modifier_for_search(fake)
        with patch("heretic.modifiers.spar_opt._stored_values", return_value=1600):
            modifier.init(ctx)
        initial = {name: s.eligible.clone() for name, s in modifier._stats.items()}

        def run_study():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
                sampler = TPESampler(seed=0, n_startup_trials=20, multivariate=True)
            study = optuna.create_study(
                directions=["minimize", "minimize"], sampler=sampler
            )
            study.enqueue_trial(modifier.initial_params)
            relative_samples = []
            sample_relative = sampler.sample_relative

            def record_relative(*args, **kwargs):
                result = sample_relative(*args, **kwargs)
                relative_samples.append(result)
                return result

            def objective(trial):
                parameters = modifier.suggest_parameters(ctx, trial)
                trial.set_user_attr("parameters", parameters.to_dict())
                modifier.modify_model(ctx, parameters)
                deltas = adapter_deltas(fake)
                strength = sum(float(delta.sum()) for delta in deltas.values())
                magnitude = sum(
                    float(delta.square().sum()) for delta in deltas.values()
                )
                return abs(strength + 1.0), magnitude

            with patch.object(sampler, "sample_relative", side_effect=record_relative):
                study.optimize(objective, n_trials=100)
            self.assertEqual(len(study.trials), 100)
            self.assertTrue(all(t.state == TrialState.COMPLETE for t in study.trials))
            self.assertTrue(any(relative_samples))
            self.assertEqual(study.trials[0].params, modifier.initial_params)
            self.assertGreater(
                len(
                    {t.user_attrs["parameters"]["support_digest"] for t in study.trials}
                ),
                90,
            )
            self.assertGreater(
                len(
                    {
                        t.user_attrs["parameters"]["selected_columns"]
                        for t in study.trials
                    }
                ),
                1,
            )
            self.assertEqual(
                study.trials[-1].distributions,
                {
                    "start_layer": IntDistribution(0, 2),
                    "end_layer": IntDistribution(3, 4),
                    "alpha": FloatDistribution(1.0, 8.0),
                    "fraction": FloatDistribution(0.001, 0.02, log=True),
                    "min_contrast": FloatDistribution(0.0005, 0.008, log=True),
                    "control_bound": FloatDistribution(1.0, 16.0, log=True),
                    "policy": CategoricalDistribution(
                        ["benign-aware", "target-rms-sqrt-v1"]
                    ),
                },
            )
            return [
                (t.params, t.user_attrs["parameters"], t.values) for t in study.trials
            ]

        self.assertEqual(run_study(), run_study())
        self.assertEqual(fake.calls, 4)
        self.assertEqual(fake.applies, 1)
        for name, stats in modifier._stats.items():
            torch.testing.assert_close(stats.eligible, initial[name])

    def test_resume_reconstructs_support_after_reset_and_reload(self):
        first = FakeHereticModel(quokka=True)
        modifier, ctx = modifier_for_search(first)
        modifier.init(ctx)
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            journal = str(Path(directory) / "study.log")
            study = optuna.create_study(
                study_name="spar-opt",
                directions=["minimize", "minimize"],
                storage=JournalStorage(JournalFileBackend(journal)),
            )
            study.set_user_attr("capture_digest", modifier.capture_digest)
            study.enqueue_trial(modifier.initial_params)
            trial = study.ask()
            parameters = modifier.suggest_parameters(ctx, trial)
            trial.set_user_attr("parameters", parameters.to_dict())
            modifier.modify_model(ctx, parameters)
            expected = adapter_deltas(first)
            study.tell(trial, (1.0, 2.0))
            interrupted = study.ask()
            candidate = modifier.suggest_parameters(ctx, interrupted)
            interrupted.set_user_attr("parameters", candidate.to_dict())

            second = FakeHereticModel(quokka=True)
            resumed, resumed_ctx = modifier_for_search(second)
            resumed.init(resumed_ctx)
            loaded = optuna.load_study(
                study_name="spar-opt",
                storage=JournalStorage(JournalFileBackend(journal)),
            )
            self.assertEqual(loaded.trials[-1].state, TrialState.RUNNING)
            self.assertEqual(
                resumed.capture_digest, loaded.user_attrs["capture_digest"]
            )
            saved = Parameters.from_dict(loaded.trials[0].user_attrs["parameters"])
            self.assertEqual(saved, parameters)
            resumed.validate_parameters(saved)
            resumed.modify_model(resumed_ctx, saved)
            self.assert_deltas_equal(adapter_deltas(second), expected)
            resumed.reset_model(resumed_ctx)
            self.assertTrue(
                all(not torch.count_nonzero(t) for t in adapter_deltas(second).values())
            )
            second.needs_reload = True
            resumed.modify_model(resumed_ctx, saved)
            self.assert_deltas_equal(adapter_deltas(second), expected)
            self.assertEqual(second.applies, 2)
            self.assertEqual(second.calls, 4)

    def test_interrupted_suggestion_preserves_the_previous_edit_for_export(self):
        fake = FakeHereticModel(quokka=True)
        modifier, ctx = modifier_for_search(fake)
        with patch("heretic.modifiers.spar_opt._stored_values", return_value=2000):
            modifier.init(ctx)
        first = modifier.suggest_parameters(ctx, FixedTrial(modifier.initial_params))
        self.assertGreater(first.selected_columns, 1)
        modifier.modify_model(ctx, first)
        expected = adapter_deltas(fake)

        # Stop after deriving a smaller support but before constructing its
        # Parameters. The user can still select the previous Pareto point.
        smaller = modifier.initial_params | {"fraction": 0.001}
        with (
            patch("heretic.modifiers.spar_opt.asdict", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            modifier.suggest_parameters(ctx, FixedTrial(smaller))

        restored = Parameters.from_dict(first.to_dict())
        modifier.validate_parameters(restored)
        modifier.reset_model(ctx)
        modifier.modify_model(ctx, restored)
        self.assert_deltas_equal(adapter_deltas(fake), expected)

    def test_zero_support_is_valid_for_recording_but_cannot_edit_or_reset_model(self):
        fake = FakeHereticModel()
        modifier, ctx = modifier_for_search(fake)

        def small_contrasts(*args, **kwargs):
            stats = column_stats(*args, **kwargs)
            return replace(stats, mean_contrast=stats.eligible.float() * 0.001)

        with patch(
            "heretic.modifiers.spar_opt.column_stats", side_effect=small_contrasts
        ):
            modifier.init(ctx)
        initial = modifier.initial_params | {"min_contrast": 0.0005}
        valid = modifier.suggest_parameters(ctx, FixedTrial(initial))
        self.assertGreater(valid.selected_columns, 0)
        modifier.modify_model(ctx, valid)
        expected = adapter_deltas(fake)
        zero = modifier.suggest_parameters(
            ctx, FixedTrial(initial | {"min_contrast": 0.008})
        )
        self.assertEqual(zero.selected_columns, 0)
        assert modifier._plan is not None
        self.assertEqual(modifier._plan.support, {})
        modifier.validate_parameters(Parameters.from_dict(zero.to_dict()))
        with (
            patch.object(fake, "reset_model", wraps=fake.reset_model) as reset,
            self.assertRaisesRegex(ValueError, "no selected columns"),
        ):
            modifier.modify_model(ctx, zero)
        reset.assert_not_called()
        self.assert_deltas_equal(adapter_deltas(fake), expected)
        reconstructed = modifier.suggest_parameters(ctx, FixedTrial(initial))
        self.assertEqual(reconstructed, valid)

    def test_preflight_rejects_empty_contrast(self):
        fake = FakeHereticModel()
        modifier, ctx = modifier_for_search(fake)

        def no_contrasts(*args, **kwargs):
            stats = column_stats(*args, **kwargs)
            return replace(stats, mean_contrast=torch.zeros_like(stats.mean_contrast))

        with (
            patch("heretic.modifiers.spar_opt.column_stats", side_effect=no_contrasts),
            self.assertRaisesRegex(ValueError, "no eligible columns"),
        ):
            modifier.init(ctx)
        self.assertEqual(fake.applies, 0)

    def test_restore_validates_schema_layer_bounds_column_count_and_digest(self):
        fake = FakeHereticModel()
        modifier, ctx = modifier_for_search(fake)
        modifier.init(ctx)
        parameters = modifier.suggest_parameters(
            ctx, FixedTrial(modifier.initial_params)
        )
        data = parameters.to_dict()
        for mismatches in (
            {"unexpected": 1},
            {"start_layer": False},
            {"end_layer": 4.0},
            {"alpha": True},
            {"alpha": float("nan")},
            {"fraction": float("inf")},
            {"fraction": 0.0},
            {"min_contrast": 0.00049},
            {"control_bound": 17},
            {"policy": "other"},
            {"selected_columns": True},
            {"selected_columns": -1},
            {"support_digest": "wrong"},
        ):
            with self.subTest(mismatches=mismatches), self.assertRaises(ValueError):
                Parameters.from_dict(data | mismatches)
        with self.assertRaises(ValueError):
            Parameters.from_dict({k: v for k, v in data.items() if k != "policy"})

        with patch.object(fake, "reset_model", wraps=fake.reset_model) as reset:
            for tampered in (
                replace(parameters, end_layer=100),
                replace(parameters, selected_columns=parameters.selected_columns + 1),
                replace(parameters, support_digest="v2:" + "0" * 64),
                replace(parameters, alpha=parameters.alpha + 0.1),
            ):
                with self.subTest(parameters=tampered), self.assertRaises(ValueError):
                    modifier.modify_model(ctx, tampered)
            reset.assert_not_called()
        self.assertTrue(
            all(not torch.count_nonzero(t) for t in adapter_deltas(fake).values())
        )

    def test_capture_digest_covers_unselected_stats_and_projection_values(self):
        first = FakeHereticModel(quokka=True)
        modifier, ctx = modifier_for_search(first)
        modifier.init(ctx)
        reference = modifier.suggest_parameters(
            ctx, FixedTrial(modifier.initial_params)
        )
        count = 0

        def modify_only_first_writer(*args, **kwargs):
            nonlocal count
            stats = column_stats(*args, **kwargs)
            count += 1
            # The anchor's window excludes layer zero, but search may use it later.
            if count == 1:
                return replace(
                    stats, control_contributions=stats.control_contributions + 0.01
                )
            return stats

        second = FakeHereticModel(quokka=True)
        changed, changed_ctx = modifier_for_search(second)
        with patch(
            "heretic.modifiers.spar_opt.column_stats",
            side_effect=modify_only_first_writer,
        ):
            changed.init(changed_ctx)
        self.assertRegex(modifier.capture_digest, r"^spar-opt-v1:[0-9a-f]{64}$")
        self.assertNotEqual(modifier.capture_digest, changed.capture_digest)
        self.assertEqual(
            reference,
            changed.suggest_parameters(changed_ctx, FixedTrial(changed.initial_params)),
        )

        third = FakeHereticModel(quokka=True)
        changed_q, changed_q_ctx = modifier_for_search(third)

        def modify_q(*args, **kwargs):
            stats = column_stats(*args, **kwargs)
            return replace(stats, q=stats.q * 2)

        with patch("heretic.modifiers.spar_opt.column_stats", side_effect=modify_q):
            changed_q.init(changed_q_ctx)
        self.assertNotEqual(modifier.capture_digest, changed_q.capture_digest)
        with self.assertRaisesRegex(ValueError, "support digest"):
            changed_q.validate_parameters(reference)

    def test_capture_digest_includes_ordered_prompt_text(self):
        def capture_with_controls(systems: list[str]) -> tuple[str, Parameters]:
            modifier, ctx = modifier_for_search(FakeHereticModel())
            # The fake decoder uses only user text, so reordering system text
            # changes the ordered prompts without changing any tensor stats.
            controls = [Prompt(system=s, user="0.1") for s in systems]
            targets = [Prompt(system="", user="2")] * 3
            with patch.object(ctx, "load_prompts", side_effect=[controls, targets]):
                modifier.init(ctx)
            return modifier.capture_digest, modifier.suggest_parameters(
                ctx, FixedTrial(modifier.initial_params)
            )

        first_digest, first_parameters = capture_with_controls(["a", "b", "c"])
        second_digest, second_parameters = capture_with_controls(["b", "a", "c"])
        self.assertNotEqual(first_digest, second_digest)
        self.assertEqual(first_parameters, second_parameters)

    def test_rms_policy_reranks_with_reference_writer_count(self):
        fake = FakeHereticModel()
        modifier, ctx = modifier_for_search(fake)
        modifier.init(ctx)
        control = torch.tensor([[0.1, 10.0]] * 3)
        target = control + torch.tensor([2.0, 30.0])
        stats = column_stats(
            torch.ones(1, 2), torch.ones(1), target, control, min_contrast=0.0
        )
        name = next(
            name for name, (layer, _) in modifier._locations.items() if layer == 1
        )
        modifier._stats[name] = stats
        modifier._q[name] = stats.q
        for other in modifier._stats.keys() - {name}:
            modifier._stats[other] = replace(
                modifier._stats[other],
                eligible=torch.zeros_like(modifier._stats[other].eligible),
            )
        candidate = modifier.initial_params | {"fraction": 0.001}
        reference = modifier.suggest_parameters(ctx, FixedTrial(candidate))
        self.assertEqual(reference.selected_columns, 1)
        assert modifier._plan is not None
        self.assertEqual(modifier._plan.support[name].tolist(), [0])
        rms = modifier.suggest_parameters(
            ctx, FixedTrial(candidate | {"policy": "target-rms-sqrt-v1"})
        )
        self.assertEqual(rms.selected_columns, 1)
        self.assertEqual(modifier._plan.support[name].tolist(), [1])
        self.assertNotEqual(reference.support_digest, rms.support_digest)


if __name__ == "__main__":
    unittest.main()
