from pathlib import Path

from sd_models import MossSettings

from sd_core.core.model_cache import cached_model
from sd_core.core.utils import resolve_model_path


def _encoder_keys[T](state: dict[str, T]) -> dict[str, T]:
    if "model.language_model.embed_tokens.weight" not in state:
        return state
    # Qwen3_5Model returns hidden states and has no language generation head.
    return {k.removeprefix("model."): v for k, v in state.items() if k != "lm_head.weight"}


def _build(root: Path, model: Path, encoder: Path, vae_path: Path, tiling: bool):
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
    text_config = AutoConfig.from_pretrained(root / "text_encoder", local_files_only=True)
    with init_empty_weights():
        denoiser = MOSSImageTransformer.from_config(config)
        language_model = Qwen3_5Model(text_config)
    pipe = MOSSImagePipeline(
        tokenizer=AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True),
        transformer=load_int8(denoiser, model),
        text_encoder=load_int8(language_model, encoder, remap=_encoder_keys),
        scheduler=MOSSImageScheduler.from_pretrained(root / "scheduler", local_files_only=True),
        vae=AutoencoderKLFlux2.from_pretrained(
            vae_path, torch_dtype=torch.float32, local_files_only=True,
        ),
    )
    if tiling:
        pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    return pipe


def load_pipeline(settings: MossSettings):
    root = resolve_model_path(settings.components_path / "transformer/config.json").parents[1]
    model = resolve_model_path(settings.model_path)
    encoder = resolve_model_path(settings.encoder_path)
    vae_path = root / "vae"
    if settings.vae_path is not None:
        vae_path = resolve_model_path(settings.vae_path / "config.json").parent
    return cached_model(
        settings.family,
        (settings.model, root, model, encoder, vae_path, settings.vae_tiling),
        lambda: _build(root, model, encoder, vae_path, settings.vae_tiling),
    )
