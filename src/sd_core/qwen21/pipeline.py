from PIL import Image
from sd_models import ImageToImageRequest, Qwen21Settings, TextToImageRequest
from sd_models.models import ImageSource

from sd_core.core.pipeline import ImagePipeline
from sd_core.core.utils import inference_scope, read_image, resolve_seed
from sd_core.qwen21.loader import load_pipeline


class Qwen21Pipeline(ImagePipeline[Qwen21Settings]):
    settings_type = Qwen21Settings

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
        images = None
        if isinstance(request, ImageToImageRequest):
            if request.strength is not None:
                raise ValueError("Qwen editing uses references, not denoising strength")
            source = request.init_image
            sources = source if isinstance(source, list) else [source]
            if len(sources) > 10:
                raise ValueError("Qwen accepts at most 10 references")
            images = [read_image(item) for item in sources]
        with inference_scope():
            pipe = load_pipeline(settings)
            result = pipe(
                prompt=request.prompt,
                image=images,
                negative_prompt=settings.negative_prompt,
                true_cfg_scale=settings.cfg,
                width=settings.width,
                height=settings.height,
                num_inference_steps=settings.steps,
                num_images_per_prompt=settings.batch_size,
                generator=torch.Generator("cpu").manual_seed(resolve_seed(request.seed)),
            )
        return self._finish(result.images, settings)
