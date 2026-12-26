# SPDX-License-Identifier: AGPL-3.0-or-later

"""Expose NemoChonk's editable projections to ARA and delegate inference to 1CatRT."""

import atexit
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from torch import Tensor, nn

from .config import Settings
from .model import Model, ModuleIO
from .progress import work_progress
from .utils import Prompt
from .v100 import require_v100


def _devices() -> list[torch.device]:
    if torch.cuda.device_count() != 4:
        raise RuntimeError("NemoChonk TP4 requires four visible CUDA devices.")
    return [torch.device("cuda", index) for index in range(4)]


class _Writers(nn.Module):
    """Only the dense stream writers live in PyTorch."""

    dtype = torch.float16
    layers: nn.ModuleList

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList()


class NemoModel(Model):
    model: _Writers

    def __init__(self, settings: Settings):
        require_v100(settings.device_map)
        devices = _devices()
        from .nemo_runtime import NemoRuntime
        from .nemo_weights import NemoWeights

        self.settings = settings
        self.needs_reload = False
        self.supports_system_role = True
        self.processor = None
        self.dtype = torch.float16
        self.model = _Writers()
        folder = Path(settings.model)
        self.weights = NemoWeights(folder)
        index = 0
        for block in self.weights.blocks:
            layer = nn.ModuleDict()
            for component, names in block.items():
                modules = nn.ModuleList()
                for name in names:
                    weight = self.weights.load(name).to(devices[index % len(devices)])
                    out_features, in_features = weight.shape
                    module = nn.Linear(
                        in_features, out_features, bias=False, device="meta"
                    )
                    module.weight = nn.Parameter(weight, requires_grad=False)
                    modules.append(module)
                    index += 1
                layer[component.replace(".", "_")] = modules
            self.model.layers.append(layer)

        self._synced_versions: tuple[int, ...] | None = ()
        self.runtime = NemoRuntime(folder)
        self._closed = False
        atexit.register(self.close)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            atexit.unregister(self.close)
            self.runtime.close()

    def _fast_quokka(self) -> bool:
        return False

    def get_layers(self) -> nn.ModuleList:
        return self.model.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[nn.Module]]:
        layer = cast(nn.ModuleDict, self.model.layers[layer_index])
        return {
            component: list(cast(nn.ModuleList, layer[component.replace(".", "_")]))
            for component in self.weights.blocks[layer_index]
        }

    def _writers(self) -> Iterator[tuple[str, nn.Module]]:
        for index, block in enumerate(self.weights.blocks):
            modules = self.get_layer_modules(index)
            for component, names in block.items():
                yield from zip(names, modules[component], strict=True)

    def apply_lora(self, lora_rank: int) -> None:
        if hasattr(self, "peft_config"):
            raise RuntimeError("NemoChonk LoRA already initialized.")
        self.peft_config = LoraConfig(r=lora_rank, lora_alpha=lora_rank, lora_dropout=0)
        for layer in self.model.layers:
            for modules in layer.values():
                for index, base in enumerate(modules):
                    adapter = Linear(
                        base,
                        "default",
                        config=self.peft_config,
                        r=lora_rank,
                        lora_alpha=lora_rank,
                    )
                    adapter.lora_A.float()
                    adapter.lora_B.float()
                    modules[index] = adapter
        self._zero_lora_weights()

    def reset_model(self) -> bool:
        self._zero_lora_weights()
        self._synced_versions = None
        return True

    @torch.no_grad()
    def _edits(self) -> dict[str, Tensor]:
        edits = {}
        for name, module in self._writers():
            if not isinstance(module, Linear):
                continue
            if not torch.count_nonzero(module.get_parameter("lora_B.default.weight")):
                continue
            merged = module.get_parameter(
                "base_layer.weight"
            ).float() + module.get_delta_weight("default")
            # Round once to native storage precision before 1CatRT's FP16 conversion.
            effective = merged.cpu().bfloat16().half().contiguous()
            if not torch.isfinite(effective).all():
                raise FloatingPointError(
                    f"Nonfinite merged NemoChonk weights for {name}"
                )
            edits[name] = effective
        return edits

    def _sync(self) -> None:
        if self._closed:
            raise RuntimeError("NemoChonk runtime is closed.")
        # ARA and FastARA update factors in place. Keep the previous runtime
        # snapshot until a solve or reset changes the adapter.
        versions = tuple(
            param._version for param in self.model.parameters() if param.requires_grad
        )
        if versions != self._synced_versions:
            self.runtime.replace(self._edits())
            self._synced_versions = versions

    def export_native(self, destination: Path) -> None:
        self.weights.export(destination, self._edits())

    @torch.no_grad()
    def get_module_io(self, prompts: list[Prompt]) -> ModuleIO:
        self._sync()
        weights = {
            name: module.get_parameter(
                "base_layer.weight" if isinstance(module, Linear) else "weight"
            )
            for name, module in self._writers()
        }
        inputs = {
            name: torch.empty(
                (len(prompts), weight.shape[1]), dtype=torch.float16, device="cpu"
            )
            for name, weight in weights.items()
        }
        with work_progress("Module I/O", len(prompts), "prompts") as advance:
            for index, prompt in enumerate(prompts):
                _, _, capture = self.runtime.request(
                    prompt, self.settings.response_prefix or "", "capture"
                )
                if capture.keys() != inputs.keys():
                    raise ValueError("Unexpected NemoChonk capture targets.")
                for name, vector in capture.items():
                    if (
                        vector.shape != inputs[name].shape[1:]
                        or vector.dtype != torch.float16
                    ):
                        raise ValueError(f"Invalid NemoChonk capture for {name}")
                    inputs[name][index].copy_(vector)
                if advance is not None:
                    advance()

        # Batch the products per writer so each FP16 base is promoted only once.
        result: ModuleIO = []
        for block in self.weights.blocks:
            layer = {}
            for component, names in block.items():
                pairs = {}
                for index, name in enumerate(names):
                    weight = weights[name]
                    x = inputs[name]
                    y = x.to(weight.device).float() @ weight.float().T
                    pairs[index] = (x, y.half().cpu())
                layer[component] = pairs
            result.append(layer)
        return result

    def get_module_io_batched(self, prompts: list[Prompt]) -> ModuleIO:
        return self.get_module_io(prompts)

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        self._sync()
        logits = []
        for prompt in prompts:
            _, scores, _ = self.runtime.request(
                prompt, self.settings.response_prefix or "", "logits"
            )
            if (
                scores is None
                or scores.shape != (262144,)
                or scores.dtype != torch.float32
            ):
                raise ValueError("Invalid NemoChonk first-token logits.")
            logits.append(scores)
        return torch.stack(logits)

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
        *,
        on_generated_tokens: Callable[[int], None] | None = None,
    ) -> list[str]:
        self._sync()
        responses = []
        token_count = 0
        for prompt in prompts:
            text, _, _ = self.runtime.request(
                prompt,
                self.settings.response_prefix or "",
                "generate",
                self.settings.max_response_length,
            )
            responses.append(text)
            if on_generated_tokens is not None:
                token_count += self.runtime.last_generated_tokens
        if on_generated_tokens is not None:
            on_generated_tokens(token_count)
        return responses
