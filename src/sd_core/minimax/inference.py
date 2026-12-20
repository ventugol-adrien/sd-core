from pathlib import Path

import torch
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3VideoDecodeStep
from diffusers.modular_pipelines.minimax_h3.encoders import (
    MiniMaxH3FL2VATextEncoderStep,
    MiniMaxH3KeyframeVaeEncoderStep,
    MiniMaxH3TextEncoderStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3CoreDenoiseStep,
    MiniMaxH3FL2VACoreDenoiseStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from huggingface_hub import hf_hub_download
from PIL import Image
from sd_models import MiniMaxSettings
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from sd_core.core.utils import attention_context, inference_scope, resolve_model_path, resolve_seed
from sd_core.core.model_cache import cached_model
from sd_core.minimax.clipproj import MiniMaxH3ClipProjEncoderPipeline, load_clip_projection
from sd_core.minimax.loader import load_minimax_h3_transformer
from sd_core.minimax.state import MiniMaxContext


def _components(settings: MiniMaxSettings) -> tuple[Path, Path]:
    if not torch.cuda.is_available():
        raise RuntimeError("MiniMax-H3 requires a CUDA or ROCm GPU")
    checkpoint = resolve_model_path(settings.model_path)
    def component(filename: str) -> Path:
        return Path(hf_hub_download(
            "MiniMaxAI/MiniMax-H3", filename,
            revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
        ))

    base = component("scheduler/scheduler_config.json").parents[1]
    component("audio_scheduler/scheduler_config.json")
    component("vae/config.json")
    component("vae/diffusion_pytorch_model.safetensors.index.json")
    for shard in range(1, 4):
        component(f"vae/diffusion_pytorch_model-{shard:05d}-of-00003.safetensors")
    return checkpoint, base


@inference_scope()
def _encode(
    settings: MiniMaxSettings, prompt: str,
    block: MiniMaxH3TextEncoderStep | MiniMaxH3FL2VATextEncoderStep,
    **inputs,
) -> PipelineState:
    path = resolve_model_path(settings.encoder_path / "config.json").parent
    projection_path = (
        resolve_model_path(settings.clipproj_path) if settings.clipproj_path else None
    )
    projection_key = str(projection_path) if projection_path else "default"
    projection = cached_model(
        "minimax", ("clipproj", projection_key),
        lambda: load_clip_projection(projection_path),
    ).to("cuda")

    def load_encoder():
        processor = Qwen3VLProcessor.from_pretrained(path, local_files_only=True)
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        return encoder, processor

    encoder, processor = cached_model(
        "minimax", ("encoder", path), load_encoder
    )
    encoder.to("cuda")
    try:
        pipe = MiniMaxH3ClipProjEncoderPipeline(blocks=block)
        pipe._clipproj_tap = projection.tap
        pipe.update_components(
            text_encoder=encoder, tokenizer=processor.tokenizer, processor=processor
        )
        state = pipe(prompt=prompt, **inputs)
        state.set(
            "prompt_embeds", projection(state.get("prompt_embeds")).to(torch.bfloat16)
        )
        return state
    finally:
        encoder.to("cpu")
        projection.to("cpu")
        torch.cuda.empty_cache()


def _vae(base: Path) -> AutoencoderKLMiniMaxH3:
    return cached_model(
        "minimax", ("vae", base),
        lambda: AutoencoderKLMiniMaxH3.from_pretrained(
            base / "vae", local_files_only=True, torch_dtype=torch.bfloat16
        ).eval(),
    )


@inference_scope()
def _keyframe(base: Path, image: Image.Image) -> list[torch.Tensor]:
    pipe = MiniMaxH3ModularPipeline(blocks=MiniMaxH3KeyframeVaeEncoderStep())
    vae = _vae(base).to("cuda")
    pipe.update_components(vae=vae)
    try:
        return pipe(keyframes=[image], output="condition_latents")
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()


@inference_scope()
def _denoise(
    context: MiniMaxContext, checkpoint: Path, base: Path, state: PipelineState,
    block: MiniMaxH3CoreDenoiseStep | MiniMaxH3FL2VACoreDenoiseStep,
    **inputs,
) -> torch.Tensor:
    settings = context.settings
    pipe = MiniMaxH3ModularPipeline(blocks=block)
    # Both streams share one transformer pass even when only the video is decoded.
    transformer = cached_model(
        "minimax", ("transformer", checkpoint),
        lambda: load_minimax_h3_transformer(checkpoint, device="cpu"),
    ).to("cuda")
    pipe.update_components(
        transformer=transformer,
        scheduler=MiniMaxH3Scheduler.from_pretrained(base / "scheduler", local_files_only=True),
        audio_scheduler=MiniMaxH3Scheduler.from_pretrained(base / "audio_scheduler", local_files_only=True),
    )
    generator = torch.Generator(device="cuda").manual_seed(resolve_seed(context.seed))
    try:
        with attention_context():
            latents = pipe(
                prompt_embeds=state.get("prompt_embeds"), text_token_tags=state.get("text_token_tags"),
                height=settings.height, width=settings.width, num_frames=settings.frames,
                num_inference_steps=settings.steps, generator=generator, output="latents", **inputs,
            )
    finally:
        transformer.to("cpu")
        torch.cuda.empty_cache()
    if not torch.isfinite(latents).all():
        raise RuntimeError("MiniMax-H3 generated non-finite video latents")
    return latents


@inference_scope()
def _decode(base: Path, latents: torch.Tensor, settings: MiniMaxSettings) -> list[Image.Image]:
    pipe = MiniMaxH3ModularPipeline(blocks=MiniMaxH3VideoDecodeStep())
    vae = _vae(base).to("cuda")
    pipe.update_components(vae=vae)
    try:
        video = pipe(latents=latents, output_type="pt", output="videos")[0]
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()
    if video.shape != (settings.frames, 3, settings.height, settings.width):
        raise RuntimeError(f"Unexpected MiniMax-H3 output shape: {tuple(video.shape)}")
    if not torch.isfinite(video).all():
        raise RuntimeError("MiniMax-H3 decoded non-finite video frames")
    pixels = video.mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(frame) for frame in pixels]


def run_t2v(context: MiniMaxContext, prompt: str) -> list[Image.Image]:
    checkpoint, base = _components(context.settings)
    state = _encode(context.settings, prompt, MiniMaxH3TextEncoderStep())
    latents = _denoise(context, checkpoint, base, state, MiniMaxH3CoreDenoiseStep())
    return _decode(base, latents, context.settings)


def run_i2v(context: MiniMaxContext, prompt: str, image: Image.Image) -> list[Image.Image]:
    settings = context.settings
    checkpoint, base = _components(settings)
    frame = image.resize((settings.width, settings.height), Image.Resampling.LANCZOS)
    state = _encode(settings, prompt, MiniMaxH3FL2VATextEncoderStep(), keyframes=[frame])
    latents = _denoise(
        context, checkpoint, base, state, MiniMaxH3FL2VACoreDenoiseStep(),
        keyframe_anchors=("first",), condition_latents=_keyframe(base, frame),
    )
    return _decode(base, latents, settings)
