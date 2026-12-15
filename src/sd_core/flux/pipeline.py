from PIL import Image
from sd_models import FluxSettings, ImageToImageRequest, TextToImageRequest
from sd_models.models import ImageSource

from sd_core.core.pipeline import ImagePipeline
from sd_core.flux.state import FluxContext, FluxI2IState, FluxT2IState
from sd_core.flux.tasks import FluxI2I, FluxT2I


class FluxPipeline(ImagePipeline[FluxSettings]):
    settings_type = FluxSettings

    def _context(self, request: TextToImageRequest) -> FluxContext:
        return FluxContext(self._resolve(request), request.seed)

    def t2i(self, prompt: str, seed: int = -1, **overrides) -> list[Image.Image]:
        request = TextToImageRequest(prompt=prompt, seed=seed, **overrides)
        return self._generate(request)

    def _generate(self, request: TextToImageRequest) -> list[Image.Image]:
        context = self._context(request)
        images = FluxT2I(FluxT2IState(request.prompt)).run(context)
        return self._finish(images, context.settings)

    def i2i(
        self,
        prompt: str,
        init_image: str | ImageSource | list[str | ImageSource],
        seed: int = -1,
        strength: float | None = None,
        **overrides,
    ) -> list[Image.Image]:
        request = ImageToImageRequest(
            prompt=prompt, seed=seed, init_image=init_image, strength=strength, **overrides
        )
        return self._edit(request)

    def _edit(self, request: ImageToImageRequest) -> list[Image.Image]:
        source = request.init_image
        sources = tuple(source) if isinstance(source, list) else (source,)
        context = self._context(request)
        images = FluxI2I(FluxI2IState(request.prompt, sources)).run(context)
        return self._finish(images, context.settings)

    def run(self, prompt: str, seed: int = -1, **overrides) -> list[Image.Image]:
        if "init_image" in overrides:
            return self.i2i(prompt, seed=seed, **overrides)
        return self.t2i(prompt, seed=seed, **overrides)

    def execute(self, request: TextToImageRequest) -> list[Image.Image]:
        if isinstance(request, ImageToImageRequest):
            return self._edit(request)
        return self._generate(request)
