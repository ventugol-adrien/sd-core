from PIL import Image
from sd_models import SdxlI2IRequest, SdxlSettings, SdxlT2IRequest
from sd_models.models import ImageSource

from sd_core.core.pipeline import ImagePipeline
from sd_core.sdxl.state import SdxlContext, SdxlI2IState, SdxlT2IState
from sd_core.sdxl.tasks import SdxlI2I, SdxlT2I


class SdxlPipeline(ImagePipeline[SdxlSettings]):
    settings_type = SdxlSettings

    def t2i(
        self, prompt: str, seed: int = -1, negative_prompt: str | None = None, **overrides
    ) -> list[Image.Image]:
        return self._generate(SdxlT2IRequest(
            prompt=prompt, seed=seed, negative_prompt=negative_prompt, **overrides
        ))

    def _generate(self, request: SdxlT2IRequest) -> list[Image.Image]:
        settings = self._resolve(request)
        state = SdxlT2IState(request.prompt, settings.negative_prompt)
        images = SdxlT2I(state).run(SdxlContext(settings, request.seed))
        return self._finish(images, settings)

    def i2i(
        self, prompt: str, init_image: str | ImageSource, seed: int = -1,
        strength: float | None = None, negative_prompt: str | None = None, **overrides,
    ) -> list[Image.Image]:
        return self._edit(SdxlI2IRequest(
            prompt=prompt, init_image=init_image, seed=seed, strength=strength,
            negative_prompt=negative_prompt, **overrides,
        ))

    def _edit(self, request: SdxlI2IRequest) -> list[Image.Image]:
        settings = self._resolve(request)
        state = SdxlI2IState(request.prompt, settings.negative_prompt, request.init_image)
        images = SdxlI2I(state).run(SdxlContext(settings, request.seed))
        return self._finish(images, settings)

    def execute(self, request: SdxlT2IRequest) -> list[Image.Image]:
        if isinstance(request, SdxlI2IRequest):
            return self._edit(request)
        if not isinstance(request, SdxlT2IRequest):
            raise TypeError("SDXL requires an SdxlT2IRequest or SdxlI2IRequest")
        return self._generate(request)
