from PIL import Image
from sd_models import MiniMaxI2VRequest, MiniMaxSettings, MiniMaxT2VRequest
from sd_models.models import ImageSource

from sd_core.core.pipeline import Pipeline
from sd_core.minimax.state import MiniMaxContext, MiniMaxI2VState, MiniMaxT2VState
from sd_core.minimax.tasks import MiniMaxI2V, MiniMaxT2V


class MiniMaxPipeline(Pipeline[MiniMaxSettings]):
    settings_type = MiniMaxSettings

    def t2v(self, prompt: str, seed: int = -1, **overrides) -> list[Image.Image]:
        return self._generate(MiniMaxT2VRequest(prompt=prompt, seed=seed, **overrides))

    def i2v(
        self, prompt: str, init_image: str | ImageSource, seed: int = -1, **overrides
    ) -> list[Image.Image]:
        return self._animate(MiniMaxI2VRequest(
            prompt=prompt, init_image=init_image, seed=seed, **overrides
        ))

    def _generate(self, request: MiniMaxT2VRequest) -> list[Image.Image]:
        context = MiniMaxContext(self._resolve(request), request.seed)
        return MiniMaxT2V(MiniMaxT2VState(request.prompt)).run(context)

    def _animate(self, request: MiniMaxI2VRequest) -> list[Image.Image]:
        context = MiniMaxContext(self._resolve(request), request.seed)
        return MiniMaxI2V(MiniMaxI2VState(request.prompt, request.init_image)).run(context)

    def execute(self, request: MiniMaxT2VRequest) -> list[Image.Image]:
        if isinstance(request, MiniMaxI2VRequest):
            return self._animate(request)
        if not isinstance(request, MiniMaxT2VRequest):
            raise TypeError("MiniMax requires a MiniMaxT2VRequest or MiniMaxI2VRequest")
        return self._generate(request)
