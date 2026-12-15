from PIL import Image

from sd_core.core.task import Task
from sd_core.core.utils import prepare_image, read_image
from sd_core.krea.state import KreaContext, KreaI2IState, KreaT2IState


class KreaT2I(Task[KreaContext, KreaT2IState, list[Image.Image]]):
    def run(self, context: KreaContext) -> list[Image.Image]:
        from sd_core.krea.inference import run_t2i

        return run_t2i(context, self._state.prompt)


class KreaI2I(Task[KreaContext, KreaI2IState, list[Image.Image]]):
    def run(self, context: KreaContext) -> list[Image.Image]:
        settings = context.settings
        if settings.strength == 0:
            canvas = prepare_image(self._state.sources[0], (settings.width, settings.height))
            return [canvas.copy() for _ in range(settings.batch_size)]

        from sd_core.krea.inference import run_i2i

        references = [read_image(item) for item in self._state.sources]
        return run_i2i(context, self._state.prompt, references)
