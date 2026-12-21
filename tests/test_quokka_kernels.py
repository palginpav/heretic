# SPDX-License-Identifier: AGPL-3.0-or-later
import ctypes
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import torch

from heretic import quokka_kernels as kernels


class KernelDispatchTests(unittest.TestCase):
    def setUp(self):
        # CPU tensors plus a mocked launcher test Python dispatch without CUDA.
        self.devices = {torch.device("cpu")}
        self.original = Mock(return_value="fallback")
        self.library = cast(
            ctypes.CDLL, SimpleNamespace(quokka_gdn=Mock(), quokka_conv=Mock())
        )
        self.counters = {"gdn": 0, "conv": 0}
        self.gdn = kernels._wrap_gdn(
            self.original, self.library, self.devices, self.counters
        )
        self.conv = kernels._wrap_conv(
            self.original, self.library, self.devices, self.counters
        )

    def gdn_inputs(self):
        vector = torch.zeros(2, 1, 3, 128, dtype=torch.float16)
        value = torch.zeros(2, 1, 4, 128, dtype=torch.float16)[:, :, :3]
        state = torch.zeros(2, 3, 128, 128, dtype=torch.float32)
        g = torch.zeros(2, 1, 3, dtype=torch.float32)
        beta = torch.zeros_like(g, dtype=torch.float16)
        self.assertFalse(value.is_contiguous())
        return (vector, vector, value, g, beta), state

    @torch.no_grad()
    def test_gdn_decode_makes_contiguous_inputs_and_returns_new_state(self):
        args, state = self.gdn_inputs()
        original_state = state.clone()
        with patch.object(kernels, "_launch") as launch:
            out, next_state = self.gdn(
                *args,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=None,
                use_cache=True,
            )
        self.assertEqual(self.counters, {"gdn": 1, "conv": 0})
        self.original.assert_not_called()
        function, name, buffers, batch, heads = launch.call_args.args
        self.assertIs(function, self.library.quokka_gdn)
        self.assertEqual((name, batch, heads), ("GDN", 2, 3))
        self.assertTrue(all(t.is_contiguous() for t in buffers))
        torch.testing.assert_close(buffers[2], args[2])
        torch.testing.assert_close(state, original_state)
        self.assertIs(buffers[-2], out)
        self.assertIs(buffers[-1], next_state)
        self.assertEqual(out.shape, args[0].shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(next_state.shape, state.shape)
        self.assertEqual(next_state.dtype, torch.float32)
        self.assertNotEqual(next_state.data_ptr(), state.data_ptr())

    @torch.no_grad()
    def test_gdn_fallback_for_unsupported_inputs(self):
        args, state = self.gdn_inputs()
        cases = [
            (args, {"initial_state": None}),
            (args, {"initial_state": state.half()}),
            (args, {"use_qk_l2norm_in_kernel": False}),
            (args, {"cu_seqlens": torch.tensor([0, 1])}),
            ((*args[:3], args[3].half(), args[4]), {}),
            ((args[0][..., :64], *args[1:]), {}),
        ]
        with patch.object(kernels, "_launch") as launch:
            for call_args, changes in cases:
                with self.subTest(changes=changes.keys()):
                    options = {"initial_state": state, "use_qk_l2norm_in_kernel": True}
                    options.update(changes)
                    self.assertEqual(self.gdn(*call_args, **options), "fallback")
                    self.original.assert_called_with(
                        *call_args, output_final_state=False, **options
                    )
        launch.assert_not_called()
        self.assertEqual(self.counters["gdn"], 0)

    def conv_inputs(self):
        x = torch.zeros(2, 5, 1, dtype=torch.float16)
        state = torch.zeros(2, 5, 4, dtype=torch.float16)
        weight = torch.zeros(5, 4, dtype=torch.float16)
        return x, state, weight

    @torch.no_grad()
    def test_conv_decode_updates_state_in_place_and_version(self):
        x, state, weight = self.conv_inputs()
        version = state._version
        with patch.object(kernels, "_launch") as launch:
            out = self.conv(x, state, weight, activation="silu")
        function, name, buffers, batch, channels = launch.call_args.args
        self.assertIs(function, self.library.quokka_conv)
        self.assertEqual((name, batch, channels), ("convolution", 2, 5))
        self.assertIs(buffers[1], state)
        self.assertIs(buffers[-1], out)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, x.dtype)
        self.assertEqual(state._version, version + 1)
        self.assertEqual(self.counters, {"gdn": 0, "conv": 1})
        self.original.assert_not_called()

    @torch.no_grad()
    def test_conv_unsupported_and_shared_storage_fallback(self):
        x, state, weight = self.conv_inputs()
        calls = [
            (x, state, weight, None, "relu"),
            (x, state, weight, torch.zeros(5), "silu"),
            (x, state[..., :3], weight, None, "silu"),
            (x, state, weight.float(), None, "silu"),
            (state[..., :1], state, weight, None, "silu"),
            (x, state[:, :, :1].expand_as(state), weight, None, "silu"),
            (x.expand(2, 5, 2), state, weight, None, "silu"),
        ]
        with patch.object(kernels, "_launch") as launch:
            for args in calls:
                self.assertEqual(self.conv(*args), "fallback")
                self.original.assert_called_with(*args)
        launch.assert_not_called()
        self.assertEqual(self.counters["conv"], 0)

    def test_grad_enabled_uses_fallback(self):
        x, state, weight = self.conv_inputs()
        self.assertEqual(self.conv(x, state, weight, activation="silu"), "fallback")
        self.assertEqual(self.counters["conv"], 0)

    @torch.no_grad()
    def test_launch_failure_is_propagated_without_retry_or_count(self):
        x, state, weight = self.conv_inputs()
        with patch.object(
            kernels, "_launch", side_effect=RuntimeError("launch failure")
        ):
            with self.assertRaisesRegex(RuntimeError, "launch failure"):
                self.conv(x, state, weight, activation="silu")
        self.assertEqual(self.counters["conv"], 0)
        self.original.assert_not_called()

    def test_launch_uses_tensor_device_and_current_stream(self):
        buffers = self.conv_inputs()
        function = Mock(return_value=0)
        with (
            patch.object(
                torch.cuda, "device", return_value=nullcontext()
            ) as set_device,
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=42),
            ) as stream,
        ):
            kernels._launch(function, "conv", buffers, 2, 5)
            function.assert_called_once_with(*(t.data_ptr() for t in buffers), 2, 5, 42)
            set_device.assert_called_once_with(buffers[0].device)
            stream.assert_called_once_with(buffers[0].device)
            function.return_value = 7
            with self.assertRaisesRegex(RuntimeError, "error 7"):
                kernels._launch(function, "conv", buffers, 2, 5)


class DecodeContextTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            config=SimpleNamespace(model_type="quokka"), training=False
        )
        self.devices = {torch.device("cuda:0")}
        self.library = cast(
            ctypes.CDLL, SimpleNamespace(quokka_gdn=Mock(), quokka_conv=Mock())
        )

    def test_non_quokka_training_and_disabled_contexts_do_not_load(self):
        other = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen3_5"), training=False
        )
        training = SimpleNamespace(config=self.model.config, training=True)
        with patch.object(kernels, "_load_library") as load:
            for model in (other, training):
                with kernels.fast_decode(model) as counters:
                    self.assertEqual(counters, {"gdn": 0, "conv": 0})
            with patch.dict(os.environ, HERETIC_QUOKKA_FAST_DECODE="0"):
                with kernels.fast_decode(self.model) as counters:
                    self.assertEqual(counters, {"gdn": 0, "conv": 0})
        load.assert_not_called()

    def test_profile_uses_shared_eligibility_and_reports_fallback(self):
        wrapper = SimpleNamespace(
            dtype=torch.float16, _fast_quokka=lambda: True, model=self.model
        )
        cpu = torch.nn.Linear(2, 2).eval()
        cpu.config = self.model.config
        with (
            patch.dict(os.environ, HERETIC_QUOKKA_FAST_DECODE="1"),
            patch.object(kernels, "_sm70_devices", return_value=self.devices),
            patch.object(
                kernels, "_load_library", side_effect=OSError("missing")
            ) as load,
        ):
            profile = kernels.decode_profile(wrapper)
            self.assertEqual(profile["backend"], "library-unavailable")
            self.assertEqual(profile["dtype"], "torch.float16")
            load.assert_called_once()
            load.reset_mock()
            wrapper._fast_quokka = lambda: False
            self.assertEqual(kernels.decode_profile(wrapper)["backend"], "standard")
            wrapper._fast_quokka = lambda: True
            wrapper.model = cpu
            self.assertEqual(
                kernels.decode_profile(wrapper)["backend"], "no-sm70-model-device"
            )
            wrapper.model = SimpleNamespace(
                config=SimpleNamespace(model_type="qwen3_5"), training=False
            )
            self.assertEqual(
                kernels.decode_profile(wrapper)["backend"], "ineligible-model"
            )
            wrapper.model = self.model
            with patch.dict(os.environ, HERETIC_QUOKKA_FAST_DECODE="0"):
                self.assertEqual(kernels.decode_profile(wrapper)["backend"], "disabled")
            load.assert_not_called()

    def test_cpu_and_missing_library_fallback(self):
        with (
            patch.object(kernels, "_sm70_devices", return_value=set()),
            patch.object(kernels, "_load_library") as load,
            kernels.fast_decode(self.model) as counters,
        ):
            self.assertEqual(counters, {"gdn": 0, "conv": 0})
            load.assert_not_called()
        with (
            patch.object(kernels, "_sm70_devices", return_value=self.devices),
            patch.object(kernels, "_load_library", side_effect=OSError("missing")),
            self.assertWarnsRegex(RuntimeWarning, "--build"),
            kernels.fast_decode(self.model) as counters,
        ):
            self.assertEqual(counters, {"gdn": 0, "conv": 0})

    def test_peft_wrappers_are_patched_and_restored_even_on_error(self):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        original_gdn = qwen.torch_recurrent_gated_delta_rule
        original_conv = qwen.causal_conv1d_update
        peft = SimpleNamespace(training=True, get_base_model=lambda: self.model)
        with (
            patch.object(kernels, "_sm70_devices", return_value=self.devices),
            patch.object(kernels, "_load_library", return_value=self.library),
        ):
            with kernels.fast_decode(peft) as counters:
                self.assertIsNot(qwen.torch_recurrent_gated_delta_rule, original_gdn)
                self.assertIsNot(qwen.causal_conv1d_update, original_conv)
                self.assertEqual(counters, {"gdn": 0, "conv": 0})
            self.assertIs(qwen.torch_recurrent_gated_delta_rule, original_gdn)
            self.assertIs(qwen.causal_conv1d_update, original_conv)
            with self.assertRaisesRegex(RuntimeError, "generation error"):
                with kernels.fast_decode(peft):
                    raise RuntimeError("generation error")
            self.assertIs(qwen.torch_recurrent_gated_delta_rule, original_gdn)
            self.assertIs(qwen.causal_conv1d_update, original_conv)


if __name__ == "__main__":
    unittest.main()
