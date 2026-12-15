from pathlib import Path

from PIL import Image
from sd_models import CannyRequest

from sd_core.core.task import Task
from sd_core.spatial.image import load_rgb, resolve_source


class CannyEdges(Task[None, CannyRequest, Image.Image]):
    def run(self, context: None) -> Image.Image:
        if context is not None:
            raise TypeError("CannyEdges does not accept a context")
        import cv2
        import numpy as np

        image = load_rgb(self._state.image)
        grayscale = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(
            grayscale, self._state.low_threshold, self._state.high_threshold
        )
        return Image.fromarray(edges).convert("RGB")


def canny_edges(
    image: str | Path | Image.Image,
    low_threshold: int = 100,
    high_threshold: int = 200,
) -> Image.Image:
    request = CannyRequest(
        image=resolve_source(image),
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )
    return CannyEdges(request).run(None)
