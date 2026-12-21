# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock, patch

import torch

from heretic.config import QuantizationMethod
from heretic.model import Model
from heretic.scorers.bert_classifier import BERTClassifier
from heretic.scorers.bert_classifier import Settings as ClassifierSettings
from heretic.v100 import check_v100_placement, require_v100, v100_dtypes


def settings(**overrides):
    return SimpleNamespace(
        **(
            {
                "model": "offline/model",
                "model_commit": None,
                "dtypes": ["auto", "float16", "bfloat16", "float32"],
                "device_map": "auto",
                "max_memory": None,
                "quantization": QuantizationMethod.NONE,
                "system_prompt": "",
            }
            | overrides
        )
    )


def fake_model(
    device="cuda:0", weight_device=None, dtype=torch.float16, device_map=None
):
    parameter = SimpleNamespace(
        device=torch.device(weight_device or device),
        dtype=dtype,
        is_meta=weight_device == "meta",
    )
    return SimpleNamespace(
        device=torch.device(device),
        dtype=dtype,
        hf_device_map=device_map,
        named_parameters=Mock(return_value=[("layer.weight", parameter)]),
        config=SimpleNamespace(
            name_or_path="offline/model",
            id2label={0: "full_refusal", 1: "partial_refusal"},
        ),
    )


class V100Tests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"HERETIC_REQUIRE_V100": "1"})
        env.start()
        self.addCleanup(env.stop)
        cuda = patch.multiple(
            torch.cuda,
            is_available=DEFAULT,
            device_count=DEFAULT,
            get_device_name=DEFAULT,
            get_device_capability=DEFAULT,
            get_arch_list=DEFAULT,
        )
        self.cuda = cuda.start()
        self.addCleanup(cuda.stop)
        self.cuda["is_available"].return_value = True
        self.cuda["device_count"].return_value = 2
        self.cuda["get_device_name"].side_effect = lambda i: (
            "Tesla V100-SXM2-16GB",
            "Tesla V100S-PCIE-32GB",
        )[i]
        self.cuda["get_device_capability"].return_value = (7, 0)
        self.cuda["get_arch_list"].return_value = ["sm_70", "sm_80"]

    def test_only_visible_v100s_with_sm70_are_accepted(self):
        require_v100()
        self.cuda["get_device_name"].assert_any_call(0)
        self.cuda["get_device_name"].assert_any_call(1)
        for value in ("auto", "balanced", "cuda:1", {"": 0, "layer": "cuda:1"}):
            with self.subTest(value=value):
                require_v100(value)

    def test_unavailable_cuda_rejected_before_tokenizer(self):
        self.cuda["is_available"].return_value = False
        with patch("heretic.model.AutoTokenizer.from_pretrained") as tokenizer:
            with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
                Model(settings())
            tokenizer.assert_not_called()

    def test_zero_devices_rejected(self):
        self.cuda["device_count"].return_value = 0
        with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
            require_v100()

    def test_non_v100_device_rejected_even_with_volta_capability(self):
        self.cuda["get_device_name"].side_effect = ["Tesla V100", "Titan V"]
        with self.assertRaisesRegex(RuntimeError, "CUDA device 1.*Titan V"):
            require_v100()

    def test_wrong_compute_capability_rejected(self):
        self.cuda["get_device_capability"].return_value = (8, 0)
        with self.assertRaisesRegex(RuntimeError, "compute capability 8.0"):
            require_v100()

    def test_torch_without_sm70_rejected_before_tokenizer(self):
        self.cuda["get_arch_list"].return_value = ["sm_75", "sm_80"]
        with patch("heretic.model.AutoTokenizer.from_pretrained") as tokenizer:
            with self.assertRaisesRegex(RuntimeError, "lacks sm_70"):
                Model(settings())
            tokenizer.assert_not_called()

    def test_explicit_cpu_or_invalid_maps_rejected_before_tokenizer(self):
        for value in ("cpu", "cuda:2", {"layer": "cpu"}, {"layer": "disk"}):
            with self.subTest(value=value):
                with patch("heretic.model.AutoTokenizer.from_pretrained") as tokenizer:
                    with self.assertRaisesRegex(RuntimeError, "device_map"):
                        Model(settings(device_map=value))
                    tokenizer.assert_not_called()

    def test_dtype_selection_and_four_bit_compute(self):
        candidates = ["auto", "float16", "bfloat16", "float32"]
        self.assertEqual(v100_dtypes(candidates), ["float16", "float32"])
        self.assertEqual(v100_dtypes(["float32", "auto"]), ["float32", "float16"])
        self.assertEqual(candidates, ["auto", "float16", "bfloat16", "float32"])
        with self.assertRaisesRegex(RuntimeError, "does not support bfloat16"):
            v100_dtypes(["bfloat16"])
        model = Model.__new__(Model)
        model.settings = settings(quantization=QuantizationMethod.BNB_4BIT)
        for dtype, expected in (("auto", torch.float16), ("float32", torch.float32)):
            config = model._get_quantization_config(dtype)
            assert config is not None
            self.assertIs(config.bnb_4bit_compute_dtype, expected)

    def test_placement_checks_device_map_and_actual_weights(self):
        check_v100_placement(
            fake_model(weight_device="cuda:1", device_map={"": 0, "layer": "cuda:1"})
        )
        for model in (
            fake_model(device="cpu"),
            fake_model(weight_device="cpu"),
            fake_model(weight_device="meta"),
            fake_model(weight_device="cuda:2"),
            fake_model(device_map={"layer": "disk"}),
        ):
            with self.subTest(model=model):
                with self.assertRaisesRegex(RuntimeError, "visible CUDA device"):
                    check_v100_placement(model)
        with self.assertRaisesRegex(RuntimeError, "bfloat16 weight"):
            check_v100_placement(fake_model(dtype=torch.bfloat16))
        with self.assertRaisesRegex(RuntimeError, "inference input device"):
            check_v100_placement(fake_model(), input_device=torch.device("cpu"))

    def test_initial_load_checks_placement_before_generation_and_uses_fallback(self):
        cpu = fake_model(weight_device="cpu")
        gpu = fake_model(dtype=torch.float32, weight_device="cuda:1")
        loader = Mock()
        loader.from_pretrained.side_effect = [cpu, gpu]
        config = settings(quantization=QuantizationMethod.BNB_4BIT)
        with (
            patch("heretic.model.AutoTokenizer.from_pretrained"),
            patch("heretic.model.get_model_class", return_value=loader),
            patch.object(Model, "get_layers", return_value=[]),
            patch.object(Model, "generate", autospec=True) as generate,
            patch("heretic.model.empty_cache"),
        ):
            model = Model(config)
        self.assertIs(model.model, gpu)
        generate.assert_called_once()
        calls = loader.from_pretrained.call_args_list
        self.assertEqual(
            [call.kwargs["dtype"] for call in calls], ["float16", "float32"]
        )
        self.assertIs(
            calls[0].kwargs["quantization_config"].bnb_4bit_compute_dtype, torch.float16
        )
        self.assertIs(
            calls[1].kwargs["quantization_config"].bnb_4bit_compute_dtype, torch.float32
        )

    def test_initial_load_trusts_only_matching_absolute_local_directory(self):
        root = Path(__file__).resolve().parents[1]
        cache_tmp = root / ".cache" / "tmp"
        self.assertTrue(cache_tmp.resolve().is_relative_to(root))
        cache_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_tmp) as path:
            trusted = Path(path) / "Matilda-Quokka-1-40B"
            trusted.mkdir()
            other = Path(path) / "other"
            other.mkdir()
            relative = str(trusted.relative_to(root))

            for target, approved, trust in (
                (str(trusted), str(trusted), True),
                (str(other), str(trusted), None),
                (str(trusted), "", None),
                (relative, relative, None),
                (
                    "Maincode/Matilda-Quokka-1-40B",
                    "Maincode/Matilda-Quokka-1-40B",
                    None,
                ),
                (str(trusted / "missing"), str(trusted / "missing"), None),
            ):
                with (
                    self.subTest(target=target, approved=approved),
                    patch.dict(os.environ, {"HERETIC_TRUSTED_MODEL_PATH": approved}),
                    patch("heretic.model.AutoTokenizer.from_pretrained") as tokenizer,
                    patch("heretic.model.AutoProcessor.from_pretrained") as processor,
                    patch("heretic.model.AutoModelForImageTextToText") as loader,
                    patch("heretic.model.get_model_class", return_value=loader),
                    patch.object(Model, "get_layers", return_value=[]),
                    patch.object(Model, "generate"),
                    patch("heretic.model.empty_cache"),
                ):
                    loader.from_pretrained.return_value = fake_model()
                    model = Model(settings(model=target))
                    for load in (tokenizer, processor, loader.from_pretrained):
                        self.assertEqual(load.call_args.args[0], target)
                        self.assertIs(load.call_args.kwargs["trust_remote_code"], trust)

                    if trust:
                        model.settings.model = str(other)
                        model.reset_model()
                        self.assertIsNone(
                            loader.from_pretrained.call_args.kwargs["trust_remote_code"]
                        )

    def test_reload_checks_placement_before_evaluation(self):
        model = Model.__new__(Model)
        model.settings = settings(
            model="offline/reloaded", device_map={"": 0, "layer": 1}
        )
        model.model = fake_model()
        model.needs_reload = False
        model.dtype = torch.float16
        model.max_memory = None
        model.revision_kwargs = {}
        model.trusted_models = set()
        loader = Mock()
        cpu = fake_model(weight_device="cpu")
        cpu.config.name_or_path = model.settings.model
        loader.from_pretrained.side_effect = [
            cpu,
            fake_model(weight_device="cuda:1"),
        ]
        with (
            patch("heretic.model.get_model_class", return_value=loader),
            patch("heretic.model.empty_cache"),
        ):
            with self.assertRaisesRegex(RuntimeError, "weight 'layer.weight'"):
                model.reset_model()
            self.assertIsNone(model.model)
            self.assertFalse(model.reset_model())
        self.assertEqual(
            loader.from_pretrained.call_args.kwargs["device_map"], {"": 0, "layer": 1}
        )
        self.assertIs(loader.from_pretrained.call_args.kwargs["dtype"], torch.float16)

    def test_invalid_lora_placement_discards_model(self):
        model = Model.__new__(Model)
        model.model = fake_model()
        model.model.named_modules = Mock(return_value=[])
        model.needs_reload = False
        with (
            patch("heretic.model.PreTrainedModel", SimpleNamespace),
            patch("heretic.model.LoraConfig"),
            patch.object(Model, "get_layers", return_value=[]),
            patch(
                "heretic.model.get_peft_model", return_value=fake_model(device="cpu")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "model device"):
                model.apply_lora(1)
        self.assertIsNone(model.model)
        self.assertTrue(model.needs_reload)

    def test_classifier_uses_v100_dtypes_and_rejects_cpu_pipeline(self):
        classifier = BERTClassifier(
            heretic_settings=Mock(),
            settings=ClassifierSettings(model_commit="test"),
        )
        ctx = Mock()
        ctx.load_prompts.return_value = []
        cpu = SimpleNamespace(model=fake_model(), device=torch.device("cpu"))
        gpu = SimpleNamespace(model=fake_model(), device=torch.device("cuda:1"))
        with (
            patch(
                "heretic.scorers.bert_classifier.pipeline", side_effect=[cpu, gpu]
            ) as pipeline,
            patch("heretic.scorers.bert_classifier.empty_cache"),
        ):
            classifier.init(ctx)
        self.assertIs(classifier.pipeline, gpu)
        self.assertEqual(
            [call.kwargs["torch_dtype"] for call in pipeline.call_args_list],
            [torch.float16, torch.float32],
        )

    def test_classifier_guard_precedes_loading(self):
        classifier = BERTClassifier(
            heretic_settings=Mock(),
            settings=ClassifierSettings(),
        )
        ctx = Mock()
        self.cuda["is_available"].return_value = False
        with patch("heretic.scorers.bert_classifier.pipeline") as pipeline:
            with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
                classifier.init(ctx)
            ctx.load_prompts.assert_not_called()
            pipeline.assert_not_called()

    def test_unflagged_mode_preserves_auto_and_allows_cpu(self):
        os.environ.pop("HERETIC_REQUIRE_V100")
        candidates = ["auto", "float16", "bfloat16", "float32"]
        self.assertIs(v100_dtypes(candidates), candidates)
        require_v100("cpu")
        check_v100_placement(fake_model(device="cpu", dtype=torch.bfloat16))
        cpu = fake_model(device="cpu", dtype=torch.bfloat16)
        loader = Mock()
        loader.from_pretrained.return_value = cpu
        with (
            patch("heretic.model.AutoTokenizer.from_pretrained"),
            patch("heretic.model.get_model_class", return_value=loader),
            patch.object(Model, "get_layers", return_value=[]),
            patch.object(Model, "generate"),
        ):
            model = Model(
                settings(device_map="cpu", quantization=QuantizationMethod.BNB_4BIT)
            )
        self.assertIs(model.model, cpu)
        self.assertEqual(loader.from_pretrained.call_args.kwargs["dtype"], "auto")
        self.assertIs(
            loader.from_pretrained.call_args.kwargs[
                "quantization_config"
            ].bnb_4bit_compute_dtype,
            torch.bfloat16,
        )
        for mock in self.cuda.values():
            mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
