from copy import copy

from PIL import Image
from sd_models import ImageToImageRequest, MossSettings, TextToImageRequest
from sd_models.models import ImageSource

from sd_core.core.pipeline import ImagePipeline
from sd_core.core.runtime import profile_generation
from sd_core.core.utils import inference_scope, prepare_image, resolve_seed
from sd_core.moss.loader import load_pipeline


def _moss_edit(pipe, image: Image.Image, settings: MossSettings, generator):
    import torch

    # MOSS resets its schedule in __call__. Keep the shortened schedule local
    # to this edit and use the same shifted sigma for noise and denoising.
    class EditScheduler(type(pipe.scheduler)):
        def set_timesteps(self, num_inference_steps=50, device=None):
            super().set_timesteps(num_inference_steps, device=device)
            count = len(self.timesteps)
            start = min(round((1 - settings.strength) * count), count - 1)
            self.timesteps = self.timesteps[start:]
            self.sigmas = self.sigmas[start:]

    edit = copy(pipe)
    edit.scheduler = EditScheduler.from_config(pipe.scheduler.config)
    edit.scheduler.set_timesteps(settings.steps)
    vae = edit.vae
    pixels = edit.image_processor.preprocess(image).to(edit._execution_device, vae.dtype)
    z = vae.encode(pixels).latent_dist.mode()
    b, c, h, w = z.shape
    z = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    z = z.reshape(b, c * 4, h // 2, w // 2)
    mean = vae.bn.running_mean.to(z).view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().to(z).view(1, -1, 1, 1)
    z = (z - mean) / std
    noise = torch.randn((settings.batch_size, *z.shape[1:]), generator=generator).to(z)
    return edit, torch.lerp(z, noise, edit.scheduler.sigmas[0].to(z))


class MossPipeline(ImagePipeline[MossSettings]):
    settings_type = MossSettings

    def t2i(self, prompt: str, seed: int = -1, **overrides) -> list[Image.Image]:
        return self.execute(TextToImageRequest(prompt=prompt, seed=seed, **overrides))

    def i2i(
        self, prompt: str, init_image: str | ImageSource | list[str | ImageSource],
        seed: int = -1, **overrides,
    ) -> list[Image.Image]:
        return self.execute(ImageToImageRequest(
            prompt=prompt, init_image=init_image, seed=seed, **overrides
        ))

    def execute(self, request: TextToImageRequest) -> list[Image.Image]:
        import torch

        if not isinstance(request, TextToImageRequest):
            raise TypeError("Expected an image generation request")
        settings = self._resolve(request)
        initial = None
        if isinstance(request, ImageToImageRequest):
            source = request.init_image
            sources = source if isinstance(source, list) else [source]
            if len(sources) != 1:
                raise ValueError("MOSS requires exactly one initial image")
            initial = prepare_image(sources[0], (settings.width, settings.height))
            if settings.strength == 0:
                return self._finish([initial.copy() for _ in range(settings.batch_size)], settings)
        with inference_scope():
            pipe = load_pipeline(settings)
            generator = torch.Generator("cpu").manual_seed(resolve_seed(request.seed))
            latents = None
            if initial is not None and settings.strength < 1:
                pipe, latents = _moss_edit(pipe, initial, settings, generator)
            with profile_generation("moss"):
                result = pipe(
                    prompt=request.prompt,
                    negative_prompt=settings.negative_prompt,
                    width=settings.width,
                    height=settings.height,
                    num_inference_steps=settings.steps,
                    num_images_per_prompt=settings.batch_size,
                    generator=generator,
                    latents=latents,
                    guidance_scale=settings.cfg,
                    sampler=settings.sampler,
                    uncond_skip_layers=[22],
                )
        return self._finish(result.images, settings)
