from pathlib import Path

from PIL import Image, ImageOps
from sd_models.models import ImageSource


def load_rgb(source: ImageSource) -> Image.Image:
    if isinstance(source, Path):
        with Image.open(source.expanduser()) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.exif_transpose(source).convert("RGB")


def resolve_source(image: str | Path | Image.Image) -> ImageSource:
    return Path(image).expanduser() if isinstance(image, str) else image
