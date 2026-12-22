import json
import os
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class Int8Linear(nn.Module):
    rotation: int = 0

    def __init__(self, layer: nn.Linear, scale: torch.Tensor):
        super().__init__()
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.native = os.getenv("SD_NATIVE_INT8", "1") != "0"
        self.bias = layer.bias
        self.register_buffer("qweight", torch.empty_like(layer.weight, dtype=torch.int8))
        self.register_buffer("scale", scale)

    @property
    def weight(self) -> torch.Tensor:
        # Some models read weight.dtype to select the activation dtype.
        return self.qweight.to(torch.bfloat16) * self.scale.to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.native and torch.version.hip and x.is_cuda
            and self.in_features % 16 == 0 and x.numel() > 0
        ):
            import comfy_kitchen as ck

            if ck.registry.is_available("hip"):
                return ck.int8_linear(
                    x.to(torch.bfloat16), self.qweight, self.scale, bias=self.bias,
                    out_dtype=torch.bfloat16, convrot=bool(self.rotation),
                    convrot_groupsize=self.rotation or 256,
                )
        if self.rotation:
            x = _rotate(x, self.rotation)
        return F.linear(x.to(torch.bfloat16), self.weight, self.bias)


def _rotate(x: torch.Tensor, group: int) -> torch.Tensor:
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation

    return _rotate_activation(x, _build_hadamard(group, x.device, x.dtype), group)


class Int8Embedding(nn.Module):
    def __init__(self, layer: nn.Embedding, scale: torch.Tensor, rotation: int):
        super().__init__()
        self.rotation = rotation
        self.register_buffer("qweight", torch.empty_like(layer.weight, dtype=torch.int8))
        self.register_buffer("scale", scale)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        rows = self.qweight[indices].float()
        scale = self.scale if self.scale.numel() == 1 else self.scale[indices]
        if self.rotation:
            rows = _rotate(rows, self.rotation)
        return (rows * scale).to(torch.bfloat16)


def load_int8[T: nn.Module](
    model: T, path: Path, *,
    remap: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
) -> T:
    state = load_file(path)
    if remap is not None:
        state = remap(state)
    converted = 0
    for name, layer in list(model.named_modules()):
        key = f"{name}.weight"
        if key not in state or state[key].dtype != torch.int8:
            continue
        if not isinstance(layer, (nn.Linear, nn.Embedding)):
            raise ValueError(f"{path}: unsupported INT8 layer {key}")
        rotation = 0
        metadata = state.pop(f"{name}.comfy_quant", None)
        if metadata is not None:
            quant = json.loads(bytes(metadata.tolist()))
            if quant.get("format") != "int8_tensorwise":
                raise ValueError(f"{path}: unsupported quantization for {key}")
            if quant.get("convrot"):
                rotation = quant["convrot_groupsize"]
                if rotation != 256 or layer.weight.shape[1] % rotation:
                    raise ValueError(f"{path}: unsupported ConvRot group size for {key}")
        for suffix in ("weight_scale", "weight.scale", "scale_weight", "scale"):
            scale = state.pop(f"{name}.{suffix}", None)
            if scale is not None:
                break
        rows = layer.weight.shape[0]
        if scale is None or not scale.is_floating_point() or scale.shape not in (
            (), (1,), (1, 1), (rows,), (rows, 1)
        ):
            raise ValueError(f"{path}: expected scalar or per-output scale for {key}")
        scale = scale.reshape(-1, 1)
        state[f"{name}.scale"] = scale
        state[f"{name}.qweight"] = state.pop(key)
        if isinstance(layer, nn.Embedding):
            model.set_submodule(name, Int8Embedding(layer, scale, rotation))
        else:
            linear = Int8Linear(layer, scale)
            linear.rotation = rotation
            model.set_submodule(name, linear)
        converted += 1
    if not converted:
        raise ValueError(f"{path}: no matching INT8 linear weights")
    for key, value in state.items():
        if value.is_floating_point() and not key.endswith((".scale", ".bands")):
            state[key] = value.to(torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval()
