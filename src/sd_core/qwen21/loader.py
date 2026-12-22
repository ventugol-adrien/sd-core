import re
from pathlib import Path
from typing import TYPE_CHECKING

from sd_models import Qwen21Settings

from sd_core.core.model_cache import cached_model
from sd_core.core.utils import resolve_model_path

if TYPE_CHECKING:
    import torch


def _transformer_keys(state: dict[str, "torch.Tensor"]) -> dict[str, "torch.Tensor"]:
    # ComfyUI stores SwiGLU gate rows before up rows; Diffusers separates them.
    for key in list(state):
        if not key.startswith("transformer_blocks.") or ".img_mlp.gate_up." not in key:
            continue
        tensor = state.pop(key)
        if key.endswith(".comfy_quant") or tensor.numel() == 1:
            gate = up = tensor
        else:
            gate, up = tensor.chunk(2, dim=0)
        state[key.replace(".gate_up.", ".gate_layer.")] = gate
        state[key.replace(".gate_up.", ".proj.")] = up
    return state


def _vae_key(key: str) -> str:
    if key.startswith(("conv1.", "conv2.")):
        return key.replace("conv1.", "quant_conv.").replace("conv2.", "post_quant_conv.")
    key = re.sub(
        r"\.(up|down)samples\.(\d+)\.\1samples\.(\d+)\.(\w+)",
        lambda m: f".{m[1]}_blocks.{m[2]}." + (
            f"{m[1]}sampler.{m[4]}" if m[4] in {"resample", "time_conv"}
            else f"resnets.{m[3]}.{m[4]}"
        ),
        key,
    )
    return (key.replace(".conv1.", ".conv_in.")
            .replace(".head.0.", ".norm_out.").replace(".head.2.", ".conv_out.")
            .replace(".middle.0.", ".mid_block.resnets.0.")
            .replace(".middle.1.", ".mid_block.attentions.0.")
            .replace(".middle.2.", ".mid_block.resnets.1.")
            .replace(".residual.0.", ".norm1.").replace(".residual.2.", ".conv1.")
            .replace(".residual.3.", ".norm2.").replace(".residual.6.", ".conv2.")
            .replace(".shortcut.", ".conv_shortcut."))


def _comfy_vae(config_dir: Path, checkpoint: Path):
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLQwenImage21
    from safetensors.torch import load_file

    config = AutoencoderKLQwenImage21.load_config(config_dir, local_files_only=True)
    with init_empty_weights():
        vae = AutoencoderKLQwenImage21.from_config(config)
    expected = vae.state_dict()
    state = {}
    for key, tensor in load_file(checkpoint).items():
        name = _vae_key(key)
        # Comfy stores spatial convolutions with a singleton temporal axis.
        if tensor.ndim == 5 and expected[name].ndim == 4:
            tensor = tensor.squeeze(2)
        state[name] = tensor
    vae.load_state_dict(state, strict=True, assign=True)
    return vae.to(dtype=torch.bfloat16).eval()


def _encoder_keys[T](state: dict[str, T]) -> dict[str, T]:
    if "model.embed_tokens.weight" not in state:
        return state
    prefixes = ("model.layers.", "model.embed_tokens.", "model.norm.")
    return {
        k.replace("model.", "model.language_model.", 1) if k.startswith(prefixes) else k: v
        for k, v in state.items()
    }


def _build(root: Path, model: Path, encoder: Path, vae_path: Path, tiling: bool):
    import torch
    from accelerate import init_empty_weights
    from diffusers import (
        AutoencoderKLQwenImage21,
        FlowMatchEulerDiscreteScheduler,
        QwenImage21Pipeline,
        QwenImage21Transformer2DModel,
    )
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    from sd_core.core.int8 import load_int8

    config = QwenImage21Transformer2DModel.load_config(root / "transformer", local_files_only=True)
    text_config = AutoConfig.from_pretrained(root / "text_encoder", local_files_only=True)
    with init_empty_weights():
        denoiser = QwenImage21Transformer2DModel.from_config(config)
        language_model = Qwen3VLForConditionalGeneration(text_config)
    if isinstance(denoiser, tuple):
        denoiser, _ = denoiser
    if vae_path.is_file():
        vae = _comfy_vae(root / "vae", vae_path)
    else:
        vae = AutoencoderKLQwenImage21.from_pretrained(
            vae_path, torch_dtype=torch.bfloat16, local_files_only=True,
        )
    pipe = QwenImage21Pipeline(
        processor=Qwen3VLProcessor.from_pretrained(root / "processor", local_files_only=True),
        transformer=load_int8(denoiser, model, remap=_transformer_keys),
        text_encoder=load_int8(language_model, encoder, remap=_encoder_keys),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            root / "scheduler", local_files_only=True,
        ),
        vae=vae,
    )
    if tiling:
        pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    return pipe


def load_pipeline(settings: Qwen21Settings):
    root = resolve_model_path(settings.components_path / "transformer/config.json").parents[1]
    model = resolve_model_path(settings.model_path)
    encoder = resolve_model_path(settings.encoder_path)
    vae_path = root / "vae"
    if settings.vae_path is not None:
        if settings.vae_path.suffix != ".safetensors":
            vae_path = resolve_model_path(settings.vae_path / "config.json").parent
        else:
            vae_path = resolve_model_path(settings.vae_path)
    return cached_model(
        settings.family,
        (settings.model, root, model, encoder, vae_path, settings.vae_tiling),
        lambda: _build(root, model, encoder, vae_path, settings.vae_tiling),
    )
