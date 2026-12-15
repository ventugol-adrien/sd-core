import os
from math import nextafter

from PIL import Image

from sd_core.core.task import Task
from sd_core.core.utils import attention_context, inference_scope, prepare_image, resolve_seed
from sd_core.sdxl.state import SdxlContext, SdxlI2IState, SdxlT2IState


def _compel_enabled() -> bool:
    value = os.getenv("SD_SDXL_COMPEL", "1").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid SD_SDXL_COMPEL value: {value!r}; use 1 or 0")


def _prepare() -> tuple[bool, bool]:
    import torch

    from sd_core.sdxl.loader import needs_cpu_vae

    use_compel = _compel_enabled()
    if not torch.cuda.is_available():
        raise RuntimeError("SDXL requires a CUDA or ROCm GPU")
    return use_compel, needs_cpu_vae()


def _generate(
    pipe, context: SdxlContext, state: SdxlT2IState | SdxlI2IState,
    use_compel: bool, cpu_vae: bool, **inputs,
) -> list[Image.Image]:
    import torch

    settings = context.settings
    generator = torch.Generator(device="cuda").manual_seed(resolve_seed(context.seed))
    with attention_context():
        if use_compel:
            from compel import CompelForSDXL

            conditioning = CompelForSDXL(pipe=pipe, device="cuda")(
                state.prompt, negative_prompt=state.negative_prompt
            )
            prompts = {
                "prompt_embeds": conditioning.embeds,
                "pooled_prompt_embeds": conditioning.pooled_embeds,
                "negative_prompt_embeds": conditioning.negative_embeds,
                "negative_pooled_prompt_embeds": conditioning.negative_pooled_embeds,
            }
        else:
            prompts = {"prompt": state.prompt, "negative_prompt": state.negative_prompt}
        output = pipe(
            **prompts, **inputs,
            generator=generator,
            num_inference_steps=settings.steps,
            guidance_scale=settings.cfg,
            num_images_per_prompt=settings.batch_size,
            output_type="latent" if cpu_vae else "pil",
        ).images
    if not cpu_vae:
        return output

    pipe.vae.to(device="cpu", dtype=torch.float32)
    latents = output.to(device="cpu", dtype=torch.float32) / pipe.vae.config.scaling_factor
    decoded = pipe.vae.decode(latents, return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")


class SdxlT2I(Task[SdxlContext, SdxlT2IState, list[Image.Image]]):
    @inference_scope()
    def run(self, context: SdxlContext) -> list[Image.Image]:
        from sd_core.sdxl.loader import load_pipeline

        use_compel, cpu_vae = _prepare()
        settings = context.settings
        return _generate(
            load_pipeline(settings), context, self._state, use_compel, cpu_vae,
            width=settings.width, height=settings.height,
        )


class SdxlI2I(Task[SdxlContext, SdxlI2IState, list[Image.Image]]):
    def run(self, context: SdxlContext) -> list[Image.Image]:
        settings = context.settings
        image = prepare_image(self._state.source, (settings.width, settings.height))
        if settings.strength == 0:
            return [image.copy() for _ in range(settings.batch_size)]
        return self._edit(context, image)

    @inference_scope()
    def _edit(self, context: SdxlContext, image: Image.Image) -> list[Image.Image]:
        import torch

        from sd_core.sdxl.loader import load_i2i_pipeline

        use_compel, cpu_vae = _prepare()
        settings = context.settings
        pipe = load_i2i_pipeline(settings)
        if cpu_vae:
            # Supply scaled latents so Diffusers skips the problematic ROCm VAE encode.
            pixels = pipe.image_processor.preprocess(image).float()
            pipe.vae.to(device="cpu", dtype=torch.float32)
            latents = pipe.vae.encode(pixels).latent_dist.mean * pipe.vae.config.scaling_factor
            pipe.vae.to(device="cuda", dtype=torch.float16)
            image_input = latents.to(device="cuda", dtype=torch.float16)
        else:
            image_input = image
        # Diffusers truncates steps * strength, which can leave no timesteps.
        strength = max(settings.strength, nextafter(1 / settings.steps, 1.0))
        return _generate(
            pipe, context, self._state, use_compel, cpu_vae,
            image=image_input, strength=strength,
        )
