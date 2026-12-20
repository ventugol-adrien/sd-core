from pathlib import Path

import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, Krea2Pipeline
from PIL import Image
from sd_models import KreaSettings

from sd_core.core.utils import (
    attention_context, inference_scope, partial_flow_schedule, prepare_image,
    resolve_model_path, resolve_seed,
)
from sd_core.krea.loader import encode_references, encoder_pipeline, load_transformer, load_vae
from sd_core.krea.state import KreaContext


def _prepare(context: KreaContext):
    if not torch.cuda.is_available():
        raise RuntimeError("Krea 2 requires a CUDA or ROCm GPU")
    settings = context.settings
    base = resolve_model_path(settings.components_path / "transformer/config.json").parents[1]
    checkpoint = resolve_model_path(settings.model_path)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        base / "scheduler", local_files_only=True
    )
    generator = torch.Generator(device="cuda").manual_seed(resolve_seed(context.seed))
    return base, checkpoint, scheduler, generator


def _stats(vae: AutoencoderKLQwenImage) -> tuple[torch.Tensor, torch.Tensor]:
    def channels(values):
        return torch.tensor(values, device=vae.device, dtype=vae.dtype).view(1, -1, 1, 1, 1)

    return channels(vae.config.latents_mean), channels(vae.config.latents_std)


@inference_scope()
def _canvas(
    base: Path, settings: KreaSettings, scheduler: FlowMatchEulerDiscreteScheduler,
    generator: torch.Generator, image: Image.Image,
) -> tuple[torch.Tensor, list[float]]:
    vae = load_vae(base, settings)
    vae.to("cuda")
    pipe = Krea2Pipeline(
        scheduler=scheduler, vae=vae, transformer=None, tokenizer=None,
        text_encoder=None, is_distilled=True,
    )
    try:
        canvas = prepare_image(image, (settings.width, settings.height))
        pixels = pipe.image_processor.preprocess(canvas).unsqueeze(2).to(vae.device, vae.dtype)
        mean, std = _stats(vae)
        encoded = (vae.encode(pixels).latent_dist.mode() - mean) / std
        packed = pipe._pack_latents(
            encoded, 1, vae.config.z_dim, encoded.shape[-2], encoded.shape[-1]
        ).repeat_interleave(settings.batch_size, dim=0)
        shifted, tail = partial_flow_schedule(
            scheduler, packed.device, settings.strength, settings.steps, mu=1.15
        )
        sigma = shifted.to(packed)
        noise = torch.randn(
            packed.shape, generator=generator, device=packed.device, dtype=packed.dtype
        )
        return (1 - sigma) * packed + sigma * noise, tail
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()


type Embeddings = tuple[torch.Tensor, torch.Tensor]


@inference_scope()
def _encode(
    settings: KreaSettings, scheduler: FlowMatchEulerDiscreteScheduler,
    prompt: str, references: list[Image.Image] | None = None,
) -> tuple[Embeddings, Embeddings | None]:
    pipe = encoder_pipeline(settings, scheduler)
    cpu = torch.device("cpu")
    positive = (
        encode_references(pipe, prompt, references)
        if references else pipe.encode_prompt(prompt=prompt, device=cpu)
    )
    negative = pipe.encode_prompt(prompt="", device=cpu) if settings.cfg > 0 else None
    return positive, negative


@inference_scope()
def _denoise(
    base: Path, checkpoint: Path, settings: KreaSettings,
    scheduler: FlowMatchEulerDiscreteScheduler, generator: torch.Generator,
    conditioning: tuple[Embeddings, Embeddings | None],
    latents: torch.Tensor | None = None, sigmas: list[float] | None = None,
) -> torch.Tensor:
    transformer = load_transformer(base, checkpoint).to("cuda")
    pipe = Krea2Pipeline(
        scheduler=scheduler, vae=None, text_encoder=None, tokenizer=None,
        transformer=transformer, is_distilled=True,
    )
    (embeds, mask), negative = conditioning
    try:
        with attention_context():
            return pipe(
                prompt_embeds=embeds.cuda(), prompt_embeds_mask=mask.cuda(),
                negative_prompt_embeds=negative[0].cuda() if negative else None,
                negative_prompt_embeds_mask=negative[1].cuda() if negative else None,
                width=settings.width, height=settings.height, guidance_scale=settings.cfg,
                num_images_per_prompt=settings.batch_size, generator=generator,
                num_inference_steps=len(sigmas) if sigmas else settings.steps,
                latents=latents, sigmas=sigmas, output_type="latent",
            ).images.cpu()
    finally:
        transformer.to("cpu")
        torch.cuda.empty_cache()


@inference_scope()
def _decode(
    base: Path, settings: KreaSettings, scheduler: FlowMatchEulerDiscreteScheduler,
    packed: torch.Tensor,
) -> list[Image.Image]:
    vae = load_vae(base, settings)
    vae.to("cuda")
    pipe = Krea2Pipeline(
        scheduler=scheduler, vae=vae, transformer=None, tokenizer=None,
        text_encoder=None, is_distilled=True,
    )
    try:
        latents = pipe._unpack_latents(
            packed.to(vae.device, vae.dtype), settings.height, settings.width
        )
        mean, std = _stats(vae)
        pixels = vae.decode(latents * std + mean).sample[:, :, 0]
        return pipe.image_processor.postprocess(pixels, output_type="pil")
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()


def run_t2i(context: KreaContext, prompt: str) -> list[Image.Image]:
    settings = context.settings
    base, checkpoint, scheduler, generator = _prepare(context)
    conditioning = _encode(settings, scheduler, prompt)
    packed = _denoise(base, checkpoint, settings, scheduler, generator, conditioning)
    return _decode(base, settings, scheduler, packed)


def run_i2i(context: KreaContext, prompt: str, images: list[Image.Image]) -> list[Image.Image]:
    settings = context.settings
    base, checkpoint, scheduler, generator = _prepare(context)
    conditioning = _encode(settings, scheduler, prompt, images)
    latents, sigmas = None, None
    if settings.strength < 1:
        latents, sigmas = _canvas(base, settings, scheduler, generator, images[0])
    packed = _denoise(base, checkpoint, settings, scheduler, generator, conditioning, latents, sigmas)
    return _decode(base, settings, scheduler, packed)
