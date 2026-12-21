# SPDX-License-Identifier: AGPL-3.0-or-later

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch
from optuna import Trial
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from safetensors.torch import save_file
from torch import Tensor, nn

from heretic.config import QuantizationMethod, SingleDatasetSpecification
from heretic.config import Settings as HereticSettings
from heretic.model import Model
from heretic.modifier import Context
from heretic.modifiers._spar_capture import anchor_directions, capture, describe_layout
from heretic.modifiers._sparse import column_stats
from heretic.modifiers.sparbliteration import (
    Parameters,
    Settings,
    Sparbliteration,
    _stored_values,
    _support_digest,
)
from heretic.utils import Prompt


class FakeLayer(nn.Module):
    def __init__(self, hybrid: bool = False):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(2, 2, bias=False)
        attention = nn.Module()
        writer = nn.Linear(2, 2, bias=False)
        if hybrid:
            self.linear_attn = attention
            attention.out_proj = writer
        else:
            self.self_attn = attention
            attention.o_proj = writer
        self.hybrid = hybrid
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.eye(2) * 0.1)

    def forward(self, x: Tensor) -> Tensor:
        writer = self.linear_attn.out_proj if self.hybrid else self.self_attn.o_proj
        return x + cast(nn.Module, writer)(x) + cast(nn.Module, self.mlp.down_proj)(x)


class FakeDecoder(nn.Module):
    def __init__(self, quokka: bool = False):
        super().__init__()
        self.layers = nn.ModuleList(FakeLayer(quokka and i % 2 == 0) for i in range(4))
        self.norm = nn.Identity()
        self.config = SimpleNamespace(hidden_size=2)
        if quokka:
            self.config.relay_after_layer = 1
            self.relay = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.relay.weight.copy_(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
            self.layers[1].register_forward_hook(self._apply_relay)

    def _apply_relay(
        self, module: nn.Module, args: tuple[Tensor], output: Tensor
    ) -> Tensor:
        return self.relay(output)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class FakeModel(nn.Module):
    def __init__(self, quokka: bool = False):
        super().__init__()
        self.config = SimpleNamespace(model_type="quokka" if quokka else "llama")
        self.model = FakeDecoder(quokka)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


class FakeHereticModel:
    def __init__(self, quokka: bool = False):
        self.quokka = quokka
        self.model = FakeModel(quokka)
        self.tokenizer = SimpleNamespace(padding_side="left")
        self.settings = SimpleNamespace(
            model="fake/model", batch_size=2, quantization=QuantizationMethod.NONE
        )
        self.calls = 0
        self.fail = False
        self.needs_reload = False
        self.applies = 0

    def get_layers(self) -> nn.ModuleList:
        return self.model.model.layers

    def get_layer_modules(self, i: int) -> dict[str, list[nn.Module]]:
        layer = cast(FakeLayer, self.get_layers()[i])
        writer = layer.linear_attn.out_proj if layer.hybrid else layer.self_attn.o_proj
        return {
            "attn.o_proj": [cast(nn.Module, writer)],
            "mlp.down_proj": [cast(nn.Module, layer.mlp.down_proj)],
        }

    def generate(self, prompts: list[Prompt], **kwargs: object) -> None:
        assert kwargs == {"max_new_tokens": 1, "use_cache": False}
        assert not torch.is_grad_enabled()
        self.calls += 1
        x = torch.tensor([[[100.0, 100.0], [float(p.user), 0.0]] for p in prompts])
        self.model(x)
        if self.fail:
            raise RuntimeError("generation failed")

    def apply_lora(self, rank: int) -> None:
        assert rank == 1
        self.applies += 1
        for layer in self.get_layers():
            layer = cast(FakeLayer, layer)
            if layer.hybrid:
                attention, name = layer.linear_attn, "out_proj"
            else:
                attention, name = layer.self_attn, "o_proj"
            for parent, key in [(attention, name), (layer.mlp, "down_proj")]:
                module = getattr(parent, key)
                wrapped = Linear(
                    module, "default", LoraConfig(r=1, lora_alpha=1), r=1, lora_alpha=1
                )
                with torch.no_grad():
                    cast(Tensor, wrapped.lora_A["default"].weight).zero_()
                    cast(Tensor, wrapped.lora_B["default"].weight).zero_()
                setattr(parent, key, wrapped)

    def reset_model(self) -> bool:
        if self.needs_reload:
            self.model = FakeModel(self.quokka)
            self.needs_reload = False
            return False
        with torch.no_grad():
            for module in self.model.modules():
                if isinstance(module, Linear):
                    cast(Tensor, module.lora_A["default"].weight).zero_()
                    cast(Tensor, module.lora_B["default"].weight).zero_()
        return True


def prompts(value: str, count: int = 3) -> list[Prompt]:
    return [Prompt(system="", user=value) for _ in range(count)]


def context(fake: FakeHereticModel, good_count: int = 3, bad_count: int = 3) -> Context:
    return cast(
        Context,
        SimpleNamespace(
            get_model=lambda: cast(Model, fake),
            load_prompts=lambda specification: (
                prompts("0.1", good_count)
                if specification.dataset.endswith("harmless_alpaca")
                else prompts("2", bad_count)
            ),
        ),
    )


def modifier_for(fake: FakeHereticModel) -> tuple[Sparbliteration, Context]:
    settings = cast(HereticSettings, SimpleNamespace())
    modifier = Sparbliteration(settings, Settings())
    return modifier, context(fake)


class CaptureTests(unittest.TestCase):
    def test_unusable_anchor_is_not_normalized(self):
        controls = [torch.zeros(3, 2)]
        for value in (0.0, 1e-15, float("nan"), float("inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "no usable direction"),
            ):
                anchor_directions([torch.full((3, 2), value)], controls)

    def test_last_token_only_and_single_forward_for_each_batch(self):
        fake = FakeHereticModel()
        model = cast(Model, fake)
        layout = describe_layout(model, True)
        self.assertEqual([a.depth for a in layout.anchors], [1, 2, 3, 4])
        self.assertIs(layout.anchors[-1].module, fake.model.model.norm)
        inputs, residuals = capture(
            model, prompts("2"), layout.writers, layout.anchors, 2, "capture"
        )
        self.assertEqual(fake.calls, 2)
        torch.testing.assert_close(
            inputs[layout.writers[0].name], torch.tensor([[2.0, 0.0]] * 3)
        )
        torch.testing.assert_close(residuals[-1], torch.tensor([[2 * 1.2**4, 0.0]] * 3))
        self.assertEqual(inputs[layout.writers[0].name].device.type, "cpu")

    def test_quokka_pre_relay_splits_the_basis(self):
        fake = FakeHereticModel(quokka=True)
        model = cast(Model, fake)
        layout = describe_layout(model, True)
        self.assertTrue(
            any("linear_attn.out_proj" in writer.name for writer in layout.writers)
        )
        _, targets = capture(
            model, prompts("2"), layout.writers, layout.anchors, 2, "target"
        )
        _, controls = capture(
            model, prompts("0.1"), layout.writers, layout.anchors, 2, "control"
        )
        directions = anchor_directions(targets, controls)
        anchor = lambda layer: next(
            i for i, anchor in enumerate(layout.anchors) if anchor.depth >= layer + 1
        )
        torch.testing.assert_close(directions[anchor(1)], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(directions[anchor(2)], torch.tensor([0.0, 1.0]))
        self.assertTrue(layout.anchors[anchor(1)].pre_hook)
        unaware = describe_layout(model, False)
        self.assertFalse(any(anchor.pre_hook for anchor in unaware.anchors))
        _, t = capture(
            model, prompts("2"), unaware.writers, unaware.anchors, 2, "target"
        )
        _, c = capture(
            model, prompts("0.1"), unaware.writers, unaware.anchors, 2, "control"
        )
        torch.testing.assert_close(anchor_directions(t, c)[1], torch.tensor([0.0, 1.0]))

    def test_hooks_removed_on_failure(self):
        fake = FakeHereticModel(quokka=True)
        layout = describe_layout(cast(Model, fake), True)
        original = [
            (len(m._forward_pre_hooks), len(m._forward_hooks))
            for m in fake.model.modules()
        ]
        fake.fail = True
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            capture(
                cast(Model, fake),
                prompts("2"),
                layout.writers,
                layout.anchors,
                2,
                "failure",
            )
        self.assertEqual(
            original,
            [
                (len(m._forward_pre_hooks), len(m._forward_hooks))
                for m in fake.model.modules()
            ],
        )

    def test_architecture_rejection(self):
        fake = FakeHereticModel()
        fake.model.config.model_type = "olmo3"
        with self.assertRaisesRegex(ValueError, "architecture"):
            describe_layout(cast(Model, fake), True)
        fake.model.config.model_type = "llama"
        fake.settings.quantization = QuantizationMethod.BNB_4BIT
        with self.assertRaisesRegex(ValueError, "unquantized"):
            describe_layout(cast(Model, fake), True)
        fake.settings.quantization = QuantizationMethod.NONE
        cast(nn.Module, fake.model.model.layers[0].mlp).experts = nn.ModuleList()
        with self.assertRaisesRegex(ValueError, "MoE"):
            describe_layout(cast(Model, fake), True)


class ModifierTests(unittest.TestCase):
    def test_metadata_and_capture_cardinality(self):
        fake = FakeHereticModel()
        modifier, _ = modifier_for(fake)
        self.assertEqual(modifier.parameters_class, Parameters)
        self.assertEqual(
            cast(SingleDatasetSpecification, Settings().good_prompts).split,
            "train[:96]",
        )
        self.assertEqual(
            cast(SingleDatasetSpecification, Settings().bad_prompts).split, "train[:96]"
        )
        with self.assertRaisesRegex(ValueError, "divisible by 3"):
            modifier.init(context(fake, good_count=4, bad_count=4))
        self.assertEqual(fake.calls, 0)

    def test_fixed_recipes_reset_restore_and_rank_one_edit(self):
        fake = FakeHereticModel()
        modifier, ctx = modifier_for(fake)
        original = {
            name: p.detach().clone() for name, p in fake.model.named_parameters()
        }
        modifier.init(ctx)
        self.assertEqual(fake.calls, 4)
        self.assertEqual(modifier.max_trials, 6)
        params = [
            modifier.suggest_parameters(
                ctx, cast(Trial, SimpleNamespace(number=i, user_attrs={}))
            )
            for i in range(6)
        ]
        self.assertEqual(len({p.recipe_id for p in params}), 6)
        self.assertEqual(
            modifier.fixed_schedule_parameters, [p.to_dict() for p in params]
        )
        self.assertEqual(
            modifier.suggest_parameters(
                ctx,
                cast(
                    Trial,
                    SimpleNamespace(number=99, user_attrs={"fixed_schedule_index": 1}),
                ),
            ),
            params[1],
        )
        with self.assertRaisesRegex(ValueError, "schedule"):
            modifier.suggest_parameters(
                ctx, cast(Trial, SimpleNamespace(number=6, user_attrs={}))
            )
        restored = Parameters.from_dict(params[0].to_dict())
        self.assertEqual(restored, params[0])
        self.assertEqual(
            restored.to_presentation_dict()["selected_columns"],
            str(restored.selected_columns),
        )
        modifier.modify_model(ctx, restored)
        support = modifier._plans[restored.recipe_id]
        recipe = modifier._recipes[restored.recipe_id]
        for name, module in fake.model.named_modules():
            if not isinstance(module, Linear):
                continue
            weight = module.base_layer.weight.detach()
            torch.testing.assert_close(weight, original[name + ".weight"])
            actual = cast(Tensor, module.lora_B["default"].weight) @ cast(
                Tensor, module.lora_A["default"].weight
            )
            expected = torch.zeros_like(weight)
            if name in support:
                indices = support[name]
                direction = modifier._directions[name]
                expected[:, indices] = -recipe.alpha * torch.outer(
                    direction, direction @ weight[:, indices]
                )
            torch.testing.assert_close(actual, expected)
        modifier.modify_model(ctx, params[2])
        for name, module in fake.model.named_modules():
            if (
                isinstance(module, Linear)
                and name not in modifier._plans[params[2].recipe_id]
            ):
                self.assertEqual(
                    torch.count_nonzero(
                        cast(Tensor, module.lora_B["default"].weight)
                    ).item(),
                    0,
                )
        modifier.reset_model(ctx)
        for module in fake.model.modules():
            if isinstance(module, Linear):
                self.assertEqual(
                    torch.count_nonzero(
                        cast(Tensor, module.lora_A["default"].weight)
                    ).item(),
                    0,
                )
        fake.needs_reload = True
        modifier.modify_model(ctx, restored)
        self.assertEqual(fake.applies, 2)
        self.assertEqual(fake.calls, 4)
        with self.assertRaisesRegex(ValueError, "count"):
            modifier.modify_model(
                ctx, replace(restored, selected_columns=restored.selected_columns + 1)
            )

        with self.assertRaisesRegex(ValueError, "support digest"):
            modifier.modify_model(ctx, replace(restored, support_digest="invalid"))

    def test_digest_identifies_selected_factors_and_writer_boundaries(self):
        support = {"b": torch.tensor([0]), "a": torch.tensor([1, 2])}
        q = {"a": torch.tensor([3.0, 4.0, 5.0]), "b": torch.tensor([1.0, 2.0])}
        directions = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([0.0, 1.0])}
        digest = _support_digest(support, q, directions, 1.5)
        self.assertRegex(digest, r"^v2:[0-9a-f]{64}$")
        self.assertEqual(
            digest,
            _support_digest(dict(reversed(list(support.items()))), q, directions, 1.5),
        )
        self.assertEqual(
            digest,
            _support_digest(
                support, q | {"a": torch.tensor([99.0, 4.0, 5.0])}, directions, 1.5
            ),
        )
        self.assertNotEqual(
            digest,
            _support_digest(
                support, q | {"a": torch.tensor([3.0, 4.1, 5.0])}, directions, 1.5
            ),
        )
        self.assertNotEqual(
            digest,
            _support_digest(
                support, q, directions | {"a": torch.tensor([0.8, 0.6])}, 1.5
            ),
        )
        self.assertNotEqual(digest, _support_digest(support, q, directions, 2.0))
        self.assertNotEqual(
            digest,
            _support_digest(
                {"c": support["a"], "b": support["b"]},
                q | {"c": q["a"]},
                directions | {"c": directions["a"]},
                1.5,
            ),
        )

    def test_restore_rejects_changed_projected_values_with_same_columns(self):
        modifier, ctx = modifier_for(FakeHereticModel())
        modifier.init(ctx)
        saved = Parameters.from_dict(modifier.fixed_schedule_parameters[0])

        def changed_q(*args, **kwargs):
            stats = column_stats(*args, **kwargs)
            # Keep contrast scores and supports exactly as in the original
            # capture while changing only the projected column values.
            return replace(stats, q=stats.q * 2)

        new_modifier, new_ctx = modifier_for(FakeHereticModel())
        with patch(
            "heretic.modifiers.sparbliteration.column_stats", side_effect=changed_q
        ):
            new_modifier.init(new_ctx)
        changed = Parameters.from_dict(new_modifier.fixed_schedule_parameters[0])
        self.assertEqual(changed.recipe_id, saved.recipe_id)
        self.assertEqual(changed.selected_columns, saved.selected_columns)
        self.assertNotEqual(changed.support_digest, saved.support_digest)
        for name, indices in modifier._plans[saved.recipe_id].items():
            torch.testing.assert_close(
                indices, new_modifier._plans[saved.recipe_id][name]
            )
        with self.assertRaisesRegex(ValueError, "support digest"):
            new_modifier.modify_model(new_ctx, saved)

    def test_noop_candidates_rejected_without_attaching_adapters(self):
        fake = FakeHereticModel()
        modifier, ctx = modifier_for(fake)
        modifier.settings.min_contrast = 1e6
        with self.assertRaisesRegex(ValueError, "no eligible columns"):
            modifier.init(ctx)
        self.assertEqual(fake.applies, 0)

    def test_stored_values_from_safetensors_headers(self):
        parent = Path(".cache/tmp")
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            path = Path(directory)
            self.assertEqual(_stored_values(directory, 37), 37)
            save_file(
                {"a": torch.zeros(2, 3), "b": torch.zeros(4)},
                path / "model.safetensors",
            )
            self.assertEqual(_stored_values(directory, 37), 10)
            save_file({"a": torch.zeros(2, 3)}, path / "model-00001.safetensors")
            save_file({"b": torch.zeros(4)}, path / "model-00002.safetensors")
            (path / "model.safetensors.index.json").write_text(
                '{"weight_map":{"a":"model-00001.safetensors","b":"model-00002.safetensors"}}'
            )
            self.assertEqual(_stored_values(directory, 37), 10)
            (path / "model.safetensors.index.json").write_text(
                '{"weight_map":{"a":"../model-00001.safetensors"}}'
            )
            with self.assertRaisesRegex(ValueError, "shard path"):
                _stored_values(directory, 37)


if __name__ == "__main__":
    unittest.main()
