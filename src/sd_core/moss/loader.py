import json
from pathlib import Path
from typing import TYPE_CHECKING

from sd_models import MossSettings

from sd_core.core.model_cache import cached_model
from sd_core.core.runtime import (
    moss_encoder_cpu_offload, moss_full_residency, moss_llm_offload, moss_packed_qkv,
)
from sd_core.core.utils import resolve_model_path

if TYPE_CHECKING:
    import torch


def _transformer_keys(
    state: dict[str, "torch.Tensor"], path: Path, bands: "torch.Tensor",
    *, packed_model: "torch.nn.Module | None" = None,
) -> dict[str, "torch.Tensor"]:
    import torch
    from safetensors import safe_open

    prefix = "model.diffusion_model."
    if not any(key.startswith(prefix) for key in state):
        return state
    with safe_open(path, framework="pt") as checkpoint:
        metadata = checkpoint.metadata() or {}
    layers = json.loads(metadata.get("_quantization_metadata", "{}")).get("layers", {})
    converted = {
        key.removeprefix(prefix): value for key, value in state.items()
        if not key.endswith(".comfy_attention.config")
    }
    # Comfy omits the derived RoPE frequencies and may store ConvRot only in the header.
    converted.setdefault("rope.bands", bands)
    for name, quant in layers.items():
        marker = name.removeprefix(prefix) + ".comfy_quant"
        if marker not in converted:
            converted[marker] = torch.tensor(list(json.dumps(quant).encode()), dtype=torch.uint8)

    packed_prefixes = set()
    if packed_model is not None:
        for index, block in enumerate(packed_model.get_submodule("layers").children()):
            key = f"layers.{index}.proj.qkv.weight"
            if key not in converted or converted[key].dtype != torch.int8:
                continue
            proj = block.get_submodule("proj")
            if not isinstance(proj, torch.nn.ModuleDict) or not isinstance(proj["q"], torch.nn.Linear):
                raise TypeError(f"Unexpected projection module for {key}")
            query = proj["q"]
            proj["qkv"] = torch.nn.Linear(
                query.in_features, 3 * query.out_features, bias=False, device="meta",
            )
            for name in "qkv":
                del proj[name]
            packed_prefixes.add(key.removesuffix(".weight"))

    for key in list(converted):
        if not key.startswith("layers.") or ".proj.qkv." not in key:
            continue
        if key.partition(".qkv.")[0] + ".qkv" in packed_prefixes:
            continue
        tensor = converted.pop(key)
        if key.endswith(".comfy_quant") or tensor.numel() == 1:
            parts = (tensor, tensor, tensor)
        else:
            parts = tensor.chunk(3, dim=0)
        for projection, part in zip("qkv", parts, strict=True):
            converted[key.replace(".proj.qkv.", f".proj.{projection}.")] = part
    return converted


def _encoder_keys[T](state: dict[str, T]) -> dict[str, T]:
    if "model.language_model.embed_tokens.weight" not in state:
        return state
    # Qwen3_5Model returns hidden states and has no language generation head.
    return {k.removeprefix("model."): v for k, v in state.items() if k != "lm_head.weight"}


def _build(root: Path, model: Path, encoder: Path | str, vae_path: Path, tiling: bool,
           resident: bool, packed: bool, offload_encoder: bool):
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5Model

    from sd_core.core.int8 import load_int8
    from sd_core.moss.pipeline_moss_image import (
        MOSSImagePipeline,
        MOSSImageScheduler,
        MOSSImageTransformer,
    )

    config = MOSSImageTransformer.load_config(root / "transformer", local_files_only=True)
    with init_empty_weights():
        denoiser = MOSSImageTransformer.from_config(config)
    text_encoder = None
    if isinstance(encoder, Path):
        text_config = AutoConfig.from_pretrained(root / "text_encoder", local_files_only=True)
        with init_empty_weights():
            language_model = Qwen3_5Model(text_config)
        text_encoder = load_int8(language_model, encoder, remap=_encoder_keys)
    pipe = MOSSImagePipeline(
        tokenizer=AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True),
        transformer=load_int8(
            denoiser, model, remap=lambda state: _transformer_keys(
                state, model, denoiser.rope.bands, packed_model=denoiser if packed else None,
            )
        ),
        text_encoder=text_encoder,
        scheduler=MOSSImageScheduler.from_pretrained(root / "scheduler", local_files_only=True),
        vae=AutoencoderKLFlux2.from_pretrained(
            vae_path, torch_dtype=torch.float32, local_files_only=True,
        ),
    )
    if isinstance(encoder, str):
        pipe.llm_model = encoder
    if tiling:
        pipe.vae.enable_tiling()
    if offload_encoder:
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        pipe.offload_encoder = True
    elif resident:
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    return pipe


def load_pipeline(settings: MossSettings):
    offload = moss_llm_offload() if settings.llm_offload is None else settings.llm_offload
    if offload:
        encoder = settings.llm_model.strip()
        if not encoder:
            raise ValueError("MOSS llm_offload requires a nonempty llm_model")
    else:
        if settings.encoder_path is None:
            raise ValueError("MOSS requires encoder_path when llm_offload is disabled")
        encoder = resolve_model_path(settings.encoder_path)
    root = resolve_model_path(settings.components_path / "transformer/config.json").parents[1]
    model = resolve_model_path(settings.model_path)
    vae_path = root / "vae"
    if settings.vae_path is not None:
        vae_path = resolve_model_path(settings.vae_path / "config.json").parent
    resident = moss_full_residency()
    offload_encoder = resident and not offload and moss_encoder_cpu_offload()
    packed = moss_packed_qkv()
    return cached_model(
        settings.family,
        (settings.model, root, model, encoder, vae_path, settings.vae_tiling, resident, packed, offload_encoder),
        lambda: _build(root, model, encoder, vae_path, settings.vae_tiling, resident, packed, offload_encoder),
    )
