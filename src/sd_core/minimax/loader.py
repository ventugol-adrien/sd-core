from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from safetensors import safe_open

_ROWWISE_FP8_FORMAT = "pipeline-rowwise-fp8-v1"


@dataclass(frozen=True)
class MiniMaxH3CheckpointInfo:
    path: Path
    size_bytes: int
    quantization: str
    block_count: int
    uses_adaln_basis: bool
    tensor_dtypes: dict[str, int]
    converted_from: str
    description: str


class MiniMaxH3Fp8Linear(nn.Linear):
    _dtype_anchor: nn.Parameter

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        weight = self._parameters.pop("weight")
        bias_parameter = self._parameters.pop("bias")
        # Diffusers infers activation dtype from the first floating-point parameter.
        self.register_parameter(
            "_dtype_anchor",
            nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False),
        )
        self.register_parameter("weight", weight)
        self.register_parameter("bias", bias_parameter)
        self.register_buffer(
            "weight_scale", torch.ones(out_features, dtype=torch.float16)
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        input = input.to(dtype=torch.bfloat16)
        weight = self.weight.to(dtype=torch.bfloat16)
        scale = self.weight_scale.to(dtype=torch.bfloat16).unsqueeze(1)
        bias = (
            self.bias.to(dtype=torch.bfloat16) if self.bias is not None else None
        )
        return nn.functional.linear(input, weight * scale, bias)


class MiniMaxH3AdaLNTimestepTable(nn.Module):
    def __init__(self, table: torch.Tensor):
        super().__init__()
        if table.ndim != 2 or table.shape[0] < 2:
            raise ValueError(
                "MiniMax-H3 AdaLN timestep table must have shape (steps, rank)."
            )
        self.register_buffer("table", table.to(dtype=torch.float32))

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        if timestep.ndim != 1:
            raise ValueError("MiniMax-H3 timestep must be a one-dimensional tensor.")
        position = timestep.to(device=self.table.device, dtype=torch.float32).clamp(
            0.0, 1.0
        )
        position = position * (self.table.shape[0] - 1)
        lower = position.floor().to(torch.long)
        upper = (lower + 1).clamp_max(self.table.shape[0] - 1)
        fraction = (position - lower).unsqueeze(-1)
        return torch.lerp(
            self.table.index_select(0, lower),
            self.table.index_select(0, upper),
            fraction,
        )


def _minimax_h3_adaln_linear(linear: nn.Linear, temb: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=temb.device.type, enabled=False):
        weight = linear.weight.float()
        output_dtype = linear.weight.dtype
        if isinstance(linear, MiniMaxH3Fp8Linear):
            weight = weight * linear.weight_scale.float().unsqueeze(1)
            output_dtype = torch.bfloat16
        modulation = nn.functional.linear(
            temb.float(),
            weight,
            linear.bias.float() if linear.bias is not None else None,
        )
    return modulation.to(output_dtype)


class MiniMaxH3CompressedAdaLNModulation(nn.Module):
    def __init__(self, linear: nn.Linear, hidden_size: int):
        super().__init__()
        self.linear = linear
        self.hidden_size = hidden_size

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        modulation = _minimax_h3_adaln_linear(self.linear, temb)
        modulation = modulation.view(-1, 6 * self.hidden_size)
        return modulation.chunk(6, dim=-1)


class MiniMaxH3CompressedAdaLNOut(nn.Module):
    def __init__(self, norm: nn.RMSNorm, linear: nn.Linear):
        super().__init__()
        self.norm = norm
        self.linear = linear

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        shift, scale = _minimax_h3_adaln_linear(self.linear, temb).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (
            1.0 + scale.index_select(0, timestep_indices)
        ) + shift.index_select(0, timestep_indices)


class MiniMaxH3GateValueSwiGLU(nn.Module):
    def __init__(self, proj: nn.Linear):
        super().__init__()
        self.proj = proj

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, value = self.proj(hidden_states).chunk(2, dim=-1)
        return nn.functional.silu(gate) * value


def _checkpoint_tensor(handle: Any, key: str, device: torch.device) -> torch.Tensor:
    return handle.get_tensor(key).to(device=device)


def _quantized_checkpoint_weight(
    handle: Any,
    base_key: str,
    device: torch.device,
    expected_shape: tuple[int, int],
) -> torch.Tensor:
    from comfy_kitchen.tensor import (
        AsymW4A8Int8Layout,
        QuantizedTensor,
        TensorWiseINT8Layout,
    )

    marker = _checkpoint_tensor(handle, f"{base_key}.comfy_quant", torch.device("cpu"))
    config = json.loads(marker.numpy().tobytes())
    qdata = _checkpoint_tensor(handle, f"{base_key}.weight", device)
    quant_format = config.get("format")

    if quant_format == "asym_w4a8_int8":
        original_shape = (qdata.shape[0], qdata.shape[1] * 2)
        scale = _checkpoint_tensor(handle, f"{base_key}.weight_s_rel", device)
        if scale.dtype == torch.uint8:
            scale = scale.view(torch.float8_e4m3fn)
        params = AsymW4A8Int8Layout.Params(
            scale=scale,
            s_channel=_checkpoint_tensor(
                handle, f"{base_key}.weight_s_channel", device
            ),
            codebook=_checkpoint_tensor(handle, f"{base_key}.weight_codebook", device),
            orig_dtype=torch.bfloat16,
            orig_shape=original_shape,
            group_size=int(config.get("group_size", 16)),
            convrot_groupsize=int(config.get("convrot_groupsize", 256)),
        )
        layout = "AsymW4A8Int8Layout"
    elif quant_format == "int8_tensorwise":
        original_shape = tuple(qdata.shape)
        params = TensorWiseINT8Layout.Params(
            scale=_checkpoint_tensor(handle, f"{base_key}.weight_scale", device),
            orig_dtype=torch.bfloat16,
            orig_shape=original_shape,
            is_weight=True,
            convrot=bool(config.get("convrot", False)),
            convrot_groupsize=int(config.get("convrot_groupsize", 256)),
        )
        layout = "TensorWiseINT8Layout"
    else:
        raise ValueError(
            f"Unsupported MiniMax-H3 quantization format {quant_format!r} for {base_key}"
        )

    if original_shape != expected_shape:
        raise ValueError(
            f"{base_key}.weight has logical shape {original_shape}, expected {expected_shape}"
        )
    return QuantizedTensor(qdata, layout, params)


def _checkpoint_linear(
    handle: Any,
    base_key: str,
    device: torch.device,
    expected_shape: tuple[int, int],
    *,
    bias: bool,
) -> nn.Linear:
    marker_key = f"{base_key}.comfy_quant"
    if marker_key in handle.keys():
        weight = _quantized_checkpoint_weight(handle, base_key, device, expected_shape)
    else:
        weight = _checkpoint_tensor(handle, f"{base_key}.weight", device)
        if tuple(weight.shape) != expected_shape:
            raise ValueError(
                f"{base_key}.weight has shape {tuple(weight.shape)}, expected {expected_shape}"
            )

    if weight.dtype == torch.float8_e4m3fn:
        scale_key = f"{base_key}.weight_scale"
        if scale_key not in handle.keys():
            raise ValueError(f"{base_key}.weight is FP8 but has no {scale_key}")
        scale = _checkpoint_tensor(handle, scale_key, device)
        if (
            tuple(scale.shape) != (expected_shape[0],)
            or not scale.is_floating_point()
            or not torch.isfinite(scale).all().item()
            or not (scale > 0).all().item()
        ):
            raise ValueError(
                f"{scale_key} must contain {expected_shape[0]} finite positive row scales"
            )
        with torch.device("meta"):
            linear = MiniMaxH3Fp8Linear(
                expected_shape[1], expected_shape[0], bias=bias
            )
        linear._dtype_anchor = nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        linear.weight_scale = scale
    else:
        with torch.device("meta"):
            linear = nn.Linear(expected_shape[1], expected_shape[0], bias=bias)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    if bias:
        bias_tensor = _checkpoint_tensor(handle, f"{base_key}.bias", device)
        if tuple(bias_tensor.shape) != (expected_shape[0],):
            raise ValueError(
                f"{base_key}.bias has shape {tuple(bias_tensor.shape)}, expected {(expected_shape[0],)}"
            )
        linear.bias = nn.Parameter(bias_tensor, requires_grad=False)
    return linear


def _load_norm_weight(
    handle: Any, norm: nn.Module, key: str, device: torch.device
) -> None:
    weight = _checkpoint_tensor(handle, key, device)
    if tuple(weight.shape) != tuple(norm.weight.shape):
        raise ValueError(
            f"{key} has shape {tuple(weight.shape)}, expected {tuple(norm.weight.shape)}"
        )
    norm.weight = nn.Parameter(weight, requires_grad=False)


def _load_transformer_block(
    handle: Any,
    block: nn.Module,
    source_prefix: str,
    device: torch.device,
    *,
    compressed_adaln: bool,
) -> None:
    hidden_size = block.norm1.weight.shape[0]
    inner_dim = block.attn.inner_dim
    ffn_dim = block.ff.net[2].weight.shape[1]

    _load_norm_weight(handle, block.norm1, f"{source_prefix}.norm1.weight", device)
    _load_norm_weight(handle, block.norm2, f"{source_prefix}.norm2.weight", device)
    _load_norm_weight(
        handle, block.attn.norm_q, f"{source_prefix}.attn.q_norm.weight", device
    )
    _load_norm_weight(
        handle, block.attn.norm_k, f"{source_prefix}.attn.k_norm.weight", device
    )

    block.attn.to_qkv = _checkpoint_linear(
        handle,
        f"{source_prefix}.attn.qkv_proj",
        device,
        (3 * inner_dim, hidden_size),
        bias=False,
    )
    block.attn.to_q = None
    block.attn.to_k = None
    block.attn.to_v = None
    block.attn.fused_projections = True
    block.attn.to_out[0] = _checkpoint_linear(
        handle,
        f"{source_prefix}.attn.out_proj",
        device,
        (hidden_size, inner_dim),
        bias=False,
    )

    fc1 = _checkpoint_linear(
        handle,
        f"{source_prefix}.mlp.fc1",
        device,
        (2 * ffn_dim, hidden_size),
        bias=False,
    )
    block.ff.net[0] = MiniMaxH3GateValueSwiGLU(fc1)
    block.ff.net[2] = _checkpoint_linear(
        handle,
        f"{source_prefix}.mlp.fc2",
        device,
        (hidden_size, ffn_dim),
        bias=False,
    )

    if compressed_adaln:
        adaln_linear = _checkpoint_linear(
            handle,
            f"{source_prefix}.adaln_proj.linear",
            device,
            (6 * 3 * hidden_size, 8),
            bias=True,
        )
        block.adaln_proj = MiniMaxH3CompressedAdaLNModulation(adaln_linear, hidden_size)


def load_minimax_h3_transformer(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> nn.Module:
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MiniMaxH3RotaryPosEmbed,
        MiniMaxH3Transformer3DModel,
    )

    checkpoint = inspect_minimax_h3_checkpoint(path)
    if checkpoint.quantization not in ("convrot-w4a8-int8", "fp8-rowwise") or (
        checkpoint.quantization == "convrot-w4a8-int8"
        and not checkpoint.uses_adaln_basis
    ):
        raise ValueError(f"Unsupported MiniMax-H3 checkpoint layout: {checkpoint}")

    target_device = torch.device(device)
    with torch.device("meta"):
        model = MiniMaxH3Transformer3DModel()

    with safe_open(checkpoint.path, framework="pt", device="cpu") as handle:
        model.proj_in = _checkpoint_linear(
            handle,
            "video_patch_proj",
            target_device,
            tuple(model.proj_in.weight.shape),
            bias=True,
        )
        model.audio_proj_in = _checkpoint_linear(
            handle,
            "audio_patch_proj",
            target_device,
            tuple(model.audio_proj_in.weight.shape),
            bias=True,
        )
        model.context_embedder = _checkpoint_linear(
            handle,
            "condition_proj",
            target_device,
            tuple(model.context_embedder.weight.shape),
            bias=True,
        )

        table = _checkpoint_tensor(handle, "adaln_t_table", target_device)
        if tuple(table.shape) != (1025, 8):
            raise ValueError(
                f"adaln_t_table has shape {tuple(table.shape)}, expected (1025, 8)"
            )
        model.time_proj = nn.Identity()
        model.time_embedder = MiniMaxH3AdaLNTimestepTable(table).to(target_device)
        model.rope = MiniMaxH3RotaryPosEmbed(
            rope_freq_dim=model.config.rope_freq_dim,
            rope_theta=model.config.rope_theta,
        ).to(target_device)

        for index, block in enumerate(model.token_refiner.refiner_blocks):
            _load_transformer_block(
                handle,
                block,
                f"token_refiner.blocks.{index}",
                target_device,
                compressed_adaln=False,
            )
        _load_norm_weight(
            handle,
            model.token_refiner.final_norm,
            "token_refiner.final_norm.weight",
            target_device,
        )

        for index, block in enumerate(model.transformer_blocks):
            _load_transformer_block(
                handle,
                block,
                f"blocks.{index}",
                target_device,
                compressed_adaln=True,
            )

        final_norm = model.norm_out.norm
        _load_norm_weight(handle, final_norm, "final_layer.norm.weight", target_device)
        final_adaln = _checkpoint_linear(
            handle,
            "final_layer.adaln_proj.linear",
            target_device,
            (2 * model.config.hidden_size, 8),
            bias=True,
        )
        model.norm_out = MiniMaxH3CompressedAdaLNOut(final_norm, final_adaln)
        model.proj_out = _checkpoint_linear(
            handle,
            "final_layer.video_out",
            target_device,
            tuple(model.proj_out.weight.shape),
            bias=True,
        )
        model.audio_proj_out = _checkpoint_linear(
            handle,
            "final_layer.audio_out",
            target_device,
            tuple(model.audio_proj_out.weight.shape),
            bias=True,
        )

    meta_tensors = [
        name
        for name, tensor in (*model.named_parameters(), *model.named_buffers())
        if tensor.device.type == "meta"
    ]
    if meta_tensors:
        raise RuntimeError(
            f"MiniMax-H3 loader left tensors on the meta device: {meta_tensors[:5]}"
        )
    return model.eval()


def inspect_minimax_h3_checkpoint(
    path: str | Path,
) -> MiniMaxH3CheckpointInfo:
    checkpoint = Path(path).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"MiniMax-H3 checkpoint not found: {checkpoint}")

    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        metadata = handle.metadata() or {}
        dtypes = Counter(str(handle.get_slice(key).get_dtype()) for key in keys)

    blocks = {
        int(match.group(1))
        for key in keys
        if (match := re.match(r"^blocks\.(\d+)\.", key))
    }
    converted_from = metadata.get("converted_from", "")
    rowwise_h3 = (
        metadata.get("quantization_format") == _ROWWISE_FP8_FORMAT
        and {
            "adaln_t_table",
            "video_patch_proj.weight",
            "audio_patch_proj.weight",
            "condition_proj.weight",
            "final_layer.video_out.weight",
        }.issubset(keys)
    )
    if (
        ("MiniMax-H3 transformer" not in converted_from and not rowwise_h3)
        or blocks != set(range(50))
    ):
        raise ValueError(
            f"{checkpoint} is not a supported 50-block MiniMax-H3 transformer"
        )

    method = metadata.get("h3_w4a8_converter.method", "")
    if metadata.get("quantization_format") == _ROWWISE_FP8_FORMAT:
        quantization = "fp8-rowwise"
    elif method:
        quantization = "convrot-w4a8-int8"
    elif dtypes.get("F8_E4M3", 0):
        quantization = "fp8-e4m3"
    else:
        quantization = "unknown"

    return MiniMaxH3CheckpointInfo(
        path=checkpoint,
        size_bytes=checkpoint.stat().st_size,
        quantization=quantization,
        block_count=len(blocks),
        uses_adaln_basis={"adaln_basis", "adaln_mean", "adaln_t_table"}.issubset(keys),
        tensor_dtypes=dict(dtypes),
        converted_from=converted_from,
        description=metadata.get("description", ""),
    )
