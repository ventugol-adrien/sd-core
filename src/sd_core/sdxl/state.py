from dataclasses import dataclass

from sd_models import SdxlSettings
from sd_models.models import ImageSource


@dataclass(frozen=True, slots=True)
class SdxlContext:
    settings: SdxlSettings
    seed: int


@dataclass(frozen=True, slots=True)
class SdxlT2IState:
    prompt: str
    negative_prompt: str


@dataclass(frozen=True, slots=True)
class SdxlI2IState:
    prompt: str
    negative_prompt: str
    source: ImageSource
