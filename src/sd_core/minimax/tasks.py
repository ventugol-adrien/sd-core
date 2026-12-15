from PIL import Image

from sd_core.core.task import Task
from sd_core.core.utils import read_image
from sd_core.minimax.state import MiniMaxContext, MiniMaxI2VState, MiniMaxT2VState


class MiniMaxT2V(Task[MiniMaxContext, MiniMaxT2VState, list[Image.Image]]):
    def run(self, context: MiniMaxContext) -> list[Image.Image]:
        from sd_core.minimax.inference import run_t2v

        return run_t2v(context, self._state.prompt)


class MiniMaxI2V(Task[MiniMaxContext, MiniMaxI2VState, list[Image.Image]]):
    def run(self, context: MiniMaxContext) -> list[Image.Image]:
        from sd_core.minimax.inference import run_i2v

        return run_i2v(context, self._state.prompt, read_image(self._state.source))
