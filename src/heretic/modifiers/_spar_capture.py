# SPDX-License-Identifier: AGPL-3.0-or-later
# Capture residual directions and writer inputs for Sparbliteration.

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from heretic.config import QuantizationMethod
from heretic.model import Model
from heretic.progress import work_progress
from heretic.utils import Prompt, batchify


@dataclass(frozen=True)
class Writer:
    name: str
    layer: int
    component: str
    module: nn.Linear


@dataclass(frozen=True)
class Anchor:
    depth: int
    module: nn.Module
    pre_hook: bool = False


@dataclass
class Layout:
    writers: list[Writer]
    anchors: list[Anchor]
    width: int
    n_layers: int
    n_weights: int


def describe_layout(model: Model, relay_aware: bool) -> Layout:
    """Admit dense architectures with identity residual-writer boundaries."""
    root = model.model
    model_type = getattr(root.config, "model_type", None)
    if model_type not in {
        "quokka",
        "qwen3_5",
        "qwen3_5_text",
        "qwen2",
        "qwen3",
        "llama",
        "mistral",
    }:
        raise ValueError(
            f"Sparbliteration does not support architecture {model_type!r}. "
            "Use a supported dense decoder with identity residual-writer boundaries."
        )
    if (
        model.settings.quantization != QuantizationMethod.NONE
        or getattr(root, "is_quantized", False)
        or getattr(root.config, "quantization_config", None) is not None
    ):
        raise ValueError(
            "Sparbliteration requires unquantized floating-point weights (quantization = 'none')."
        )

    layers = model.get_layers()
    names = {id(module): name for name, module in root.named_modules()}
    layers_name = names.get(id(layers))
    if not layers_name or not len(layers):
        raise ValueError("Sparbliteration could not locate the text decoder layers.")
    decoder = root.get_submodule(layers_name.rpartition(".")[0])
    norm = getattr(decoder, "norm", None)
    config = getattr(decoder, "config", root.config)
    width = getattr(config, "hidden_size", None)
    if not isinstance(norm, nn.Module) or not isinstance(width, int) or width <= 0:
        raise ValueError(
            "Sparbliteration requires a final text norm and a known residual width."
        )

    writers = []
    seen = set()
    for i, layer in enumerate(layers):
        # Supported decoder classes write these projections directly into the
        # residual stream. Reject routed/shared experts and alternate wrappers.
        mlp = getattr(layer, "mlp", None)
        if any(
            hasattr(mlp, key) for key in ("experts", "shared_experts", "shared_expert")
        ):
            raise ValueError(
                "Sparbliteration supports dense MLPs only, without MoE experts."
            )
        expected = {
            "mlp.down_proj": getattr(mlp, "down_proj", None),
            "attn.o_proj": getattr(getattr(layer, "self_attn", None), "o_proj", None)
            or getattr(getattr(layer, "linear_attn", None), "out_proj", None),
        }
        modules = model.get_layer_modules(i)
        if set(modules) != set(expected) or any(
            len(modules[key]) != 1 or modules[key][0] is not expected[key]
            for key in expected
        ):
            raise ValueError(
                f"Sparbliteration requires one dense attention and one dense MLP writer in layer {i}."
            )
        for component, group in modules.items():
            module = group[0]
            name = names.get(id(module))
            if (
                not isinstance(module, nn.Linear)
                or not module.weight.is_floating_point()
                or module.weight.device.type == "meta"
                or module.weight.ndim != 2
                or module.weight.shape[0] != width
                or module.weight.shape[1] <= 0
                or not name
                or name in seen
            ):
                raise ValueError(
                    f"Sparbliteration requires a unique resident [residual width, input channels] linear weight for layer {i} {component}."
                )
            seen.add(name)
            writers.append(Writer(name, i, component, module))

    n_layers = len(layers)
    depths = sorted({math.ceil(k * n_layers / 16) for k in range(1, 17)})
    anchors = [
        Anchor(depth, norm if depth == n_layers else layers[depth - 1])
        for depth in depths
    ]
    if model_type == "quokka" and relay_aware:
        relay = getattr(decoder, "relay", None)
        relay_layer = getattr(config, "relay_after_layer", None)
        if (
            not isinstance(relay, nn.Module)
            or not isinstance(relay_layer, int)
            or not 0 <= relay_layer < n_layers
        ):
            raise ValueError(
                "Sparbliteration could not locate Quokka's pre-relay boundary; verify relay_after_layer."
            )
        # When depths coincide, select the pre-relay direction for writers
        # in that layer. Writers after the relay use a later anchor.
        anchors = [
            anchor
            for anchor in anchors
            if anchor.depth != relay_layer + 1 or anchor.depth == n_layers
        ]
        anchors.insert(0, Anchor(relay_layer + 1, relay, pre_hook=True))
        anchors.sort(key=lambda anchor: anchor.depth)

    # Count loaded parameters once, before attaching any LoRA adapters. This
    # works for both local and remote checkpoints and counts tied weights once.
    return Layout(
        writers, anchors, width, n_layers, sum(p.numel() for p in root.parameters())
    )


def capture(
    model: Model,
    prompts: list[Prompt],
    writers: list[Writer],
    anchors: list[Anchor],
    width: int,
    description: str,
) -> tuple[dict[str, Tensor], list[Tensor]]:
    """Collect only last-token slices in preallocated CPU buffers."""
    if not prompts or model.settings.batch_size <= 0:
        raise ValueError(
            "Sparbliteration needs nonempty prompts and a positive resolved batch size."
        )
    if getattr(model.tokenizer, "padding_side", None) != "left":
        raise ValueError("Sparbliteration requires Heretic's left-padded tokenizer.")

    writer_rows = {
        writer.name: torch.empty(
            (len(prompts), writer.module.in_features), dtype=torch.float32, device="cpu"
        )
        for writer in writers
    }
    anchor_rows = [
        torch.empty((len(prompts), width), dtype=torch.float32, device="cpu")
        for _ in anchors
    ]
    handles: list[RemovableHandle] = []
    start = end = 0
    seen: set[int] = set()

    def record(buffer: Tensor, value: Any) -> None:
        if isinstance(value, tuple):
            value = value[0]
        if (
            not isinstance(value, Tensor)
            or value.ndim != 3
            or value.shape[0] != end - start
            or value.shape[1] == 0
            or value.shape[2] != buffer.shape[1]
        ):
            raise ValueError(
                "Sparbliteration received unexpected capture tensor shape; expected [batch, token, channels]."
            )
        if id(buffer) in seen:
            raise ValueError(
                "Sparbliteration capture hook ran multiple times for one batch."
            )
        # Copying the selected token directly releases any reference to the
        # full sequence and transfers only a batch-by-channels slice.
        buffer[start:end].copy_(value[:, -1, :].detach())
        seen.add(id(buffer))

    def attach(module: nn.Module, buffer: Tensor, pre_hook: bool) -> None:
        if pre_hook:

            def on_input(
                _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> None:
                record(buffer, args if args else kwargs.get("hidden_states"))

            handles.append(module.register_forward_pre_hook(on_input, with_kwargs=True))
        else:

            def on_output(
                _module: nn.Module, _args: tuple[Any, ...], output: Any
            ) -> None:
                record(buffer, output)

            handles.append(module.register_forward_hook(on_output))

    try:
        for writer in writers:
            attach(writer.module, writer_rows[writer.name], True)
        for anchor, buffer in zip(anchors, anchor_rows, strict=True):
            attach(anchor.module, buffer, anchor.pre_hook)

        with (
            torch.no_grad(),
            work_progress(description, len(prompts), "prompts") as advance,
        ):
            for batch in batchify(prompts, model.settings.batch_size):
                end = start + len(batch)
                seen.clear()
                model.generate(batch, max_new_tokens=1, use_cache=False)
                if len(seen) != len(writers) + len(anchors):
                    raise ValueError(
                        "Sparbliteration did not capture every expected writer and anchor in the batch."
                    )
                start = end
                if advance is not None:
                    advance(len(batch))
    finally:
        for handle in handles:
            handle.remove()

    return writer_rows, anchor_rows


def anchor_directions(target: list[Tensor], control: list[Tensor]) -> list[Tensor]:
    """Reduce each anchor to its unit difference of means."""
    result = []
    for index, (t, c) in enumerate(zip(target, control, strict=True)):
        delta = t.mean(0) - c.mean(0)
        norm = cast(Tensor, torch.linalg.vector_norm(delta))
        if not torch.isfinite(norm) or norm < 1e-12:
            raise ValueError(
                f"Sparbliteration anchor {index + 1} has no usable direction. Check the capture datasets."
            )
        result.append(delta / norm)
    return result
