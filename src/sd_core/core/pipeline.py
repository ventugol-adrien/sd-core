import os
from configparser import ConfigParser
from pathlib import Path
from typing import Self

from PIL import Image
from pydantic import BaseModel
from sd_models import Preset
from sd_models.models import ImageSettings

from sd_core.tasks.upscale import upscale

DEFAULT_CONFIG = Path(os.environ.get(
    "SD_PRESETS", Path(__file__).resolve().parents[3] / ".config" / "presets.ini"
))


class Pipeline[S: BaseModel]:
    settings_type: type[S]

    def __init__(self, preset: Preset):
        self._settings = self.settings_type.model_validate(preset)

    @classmethod
    def from_preset(
        cls, name: str, config: str | Path = DEFAULT_CONFIG, **overrides: str
    ) -> Self:
        parser = ConfigParser(interpolation=None)
        with Path(config).open(encoding="utf-8") as source:
            parser.read_file(source)
        if not parser.has_section(name):
            raise ValueError(f"Unknown preset {name!r} in {config}")
        return cls(dict(parser[name]) | overrides)

    def _resolve(self, request: BaseModel) -> S:
        options = request.model_dump(
            include=set(self.settings_type.model_fields), exclude_none=True
        )
        return self._settings.model_copy(update=options)


class ImagePipeline[S: ImageSettings](Pipeline[S]):
    def _finish(self, images: list[Image.Image], settings: S) -> list[Image.Image]:
        if settings.upscale == 1:
            return images
        return upscale(images, scale=settings.upscale, model_path=settings.upscale_model_path)
