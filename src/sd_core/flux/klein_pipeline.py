import gc
import os
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
from sd_models import FluxSettings

from sd_core.core.utils import attention_context, inference_scope, resolve_model_path, resolve_seed
from sd_core.flux import loader
from sd_core.flux.state import FluxContext
from sd_core.flux.tasks import partial_denoise


def _prepare[P: Flux2KleinPipeline](
    context: FluxContext, prompt: str, pipeline_type: type[P], generator_device: str
):
    settings = context.settings
    checkpoint = resolve_model_path(settings.model_path)
    base = Path("flux_models") / os.environ.get("SD_FLUX_BASE_DIR", "flux")
    components = resolve_model_path(base / "model_index.json").parent
    if not torch.cuda.is_available():
        raise RuntimeError("Flux FP8 requires a CUDA or ROCm GPU")
    seed = resolve_seed(context.seed)
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    embeddings = loader.encode_prompt(components, prompt)
    # Collect prompt-encoding activations before mapping the FP8 checkpoint.
    gc.collect()
    pipe = loader.load_pipeline(components, checkpoint, settings.vae_tiling, pipeline_type)
    return pipe, dict(
        prompt_embeds=embeddings.to("cuda"),
        generator=generator,
        width=settings.width,
        height=settings.height,
        num_inference_steps=settings.steps,
        guidance_scale=settings.cfg,
        num_images_per_prompt=settings.batch_size,
    )


@inference_scope()
def run_t2i(context: FluxContext, prompt: str) -> list[Image.Image]:
    pipe, options = _prepare(context, prompt, SequentialKleinPipeline, "cpu")
    pipe.to("cuda")
    with attention_context():
        return pipe(output_type="pil", **options).images


@inference_scope()
def run_i2i(
    context: FluxContext, prompt: str, images: list[Image.Image]
) -> list[Image.Image]:
    pipe, options = _prepare(context, prompt, SequentialKleinPipeline, "cuda")
    pipe.vae.to("cuda")
    with attention_context():
        return pipe.edit(images, context.settings, **options)


class SequentialKleinPipeline(Flux2KleinPipeline):
    """Stage the VAE and FP8 transformer separately for image editing."""

    _seed_image: torch.Tensor | None = None
    _seed_latents: torch.Tensor | None = None

    @property
    def _execution_device(self) -> torch.device:
        # Diffusers otherwise infers a device from an arbitrary resident component.
        return torch.device("cuda")

    def _encode_vae_image(self, image, generator):
        # Klein encodes the first reference again for conditioning, sometimes
        # downscaled to 1 MP. Only reuse the canvas encoding for identical pixels.
        if self._seed_image is not None and torch.equal(self._seed_image, image):
            return self._seed_latents
        return super()._encode_vae_image(image, generator)

    def prepare_image_latents(self, *args, **kwargs):
        conditioning = super().prepare_image_latents(*args, **kwargs)
        self._seed_image = self._seed_latents = None
        self.vae.to("cpu")
        torch.cuda.empty_cache()
        self.transformer.to("cuda")
        return conditioning

    def edit(
        self,
        images: list[Image.Image],
        settings: FluxSettings,
        generator: torch.Generator,
        **kwargs,
    ) -> list[Image.Image]:
        if settings.strength < 1:
            self._seed_image = self.image_processor.preprocess(
                images[0], height=settings.height, width=settings.width, resize_mode="crop"
            ).to(device=self.vae.device, dtype=self.vae.dtype)
            self._seed_latents = super()._encode_vae_image(self._seed_image, generator)
            canvas = self._seed_latents.expand(settings.batch_size, -1, -1, -1)
            kwargs["latents"], kwargs["sigmas"] = partial_denoise(
                self.scheduler, canvas, settings.strength, settings.steps, generator
            )
        transformer = self.transformer
        try:
            latents = self(
                image=images, generator=generator, output_type="latent", **kwargs
            ).images
        finally:
            transformer.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            self.vae.to("cuda")
        decoded = self.vae.decode(latents, return_dict=False)[0]
        return self.image_processor.postprocess(decoded, output_type="pil")
