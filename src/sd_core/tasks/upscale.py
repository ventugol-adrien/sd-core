from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps
from sd_models import UpscaleRequest
from sd_models.models import DEFAULT_UPSCALER, ImageSource

from sd_core.core.task import Task
from sd_core.core.utils import inference_scope, resolve_model_path


class Upscale(Task[Path, UpscaleRequest, list[Image.Image]]):
    @inference_scope()
    def run(self, context: Path) -> list[Image.Image]:
        from sd_core.tasks.realesrgan import enhance, load_model

        model = load_model(context)
        results = []
        for source in self._state.images:
            if isinstance(source, Path):
                with Image.open(source.expanduser()) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
            else:
                rgb = ImageOps.exif_transpose(source).convert("RGB")
            results.append(enhance(model, rgb, self._state.scale))
        return results


def upscale(
    images: str | ImageSource | Sequence[str | ImageSource],
    scale: float = 4,
    model_path: str | Path = DEFAULT_UPSCALER,
) -> list[Image.Image]:
    sources = [images] if isinstance(images, (str, Path, Image.Image)) else list(images)
    request = UpscaleRequest(
        images=[Path(item) if isinstance(item, str) else item for item in sources],
        scale=scale,
        model_path=Path(model_path),
    )
    return Upscale(request).run(resolve_model_path(request.model_path))
