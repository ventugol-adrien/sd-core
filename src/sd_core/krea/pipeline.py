from PIL import Image
from sd_models import ImageToImageRequest, KreaSettings, TextToImageRequest
from sd_models.models import ImageSource

from sd_core.core.pipeline import ImagePipeline
from sd_core.krea.state import KreaContext, KreaI2IState, KreaT2IState
from sd_core.krea.tasks import KreaI2I, KreaT2I


class KreaPipeline(ImagePipeline[KreaSettings]):
    settings_type = KreaSettings

    def t2i(self, prompt: str, seed: int = -1, **overrides) -> list[Image.Image]:
        return self._generate(TextToImageRequest(prompt=prompt, seed=seed, **overrides))

    def _generate(self, request: TextToImageRequest) -> list[Image.Image]:
        settings = self._resolve(request)
        images = KreaT2I(KreaT2IState(request.prompt)).run(KreaContext(settings, request.seed))
        return self._finish(images, settings)

    def i2i(
        self,
        prompt: str,
        init_image: str | ImageSource | list[str | ImageSource],
        seed: int = -1,
        strength: float | None = None,
        **overrides,
    ) -> list[Image.Image]:
        return self._edit(ImageToImageRequest(
            prompt=prompt, init_image=init_image, seed=seed, strength=strength, **overrides
        ))

    def _edit(self, request: ImageToImageRequest) -> list[Image.Image]:
        settings = self._resolve(request)
        source = request.init_image
        sources = tuple(source) if isinstance(source, list) else (source,)
        task = KreaI2I(KreaI2IState(request.prompt, sources))
        return self._finish(task.run(KreaContext(settings, request.seed)), settings)

    def execute(self, request: TextToImageRequest) -> list[Image.Image]:
        if isinstance(request, ImageToImageRequest):
            return self._edit(request)
        if not isinstance(request, TextToImageRequest):
            raise TypeError("Krea requires a TextToImageRequest or ImageToImageRequest")
        return self._generate(request)
