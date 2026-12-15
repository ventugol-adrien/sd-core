from dataclasses import dataclass

from sd_models import FluxSettings
from sd_models.models import ImageSource


@dataclass(frozen=True, slots=True)
class FluxContext:
    settings: FluxSettings
    seed: int


@dataclass(frozen=True, slots=True)
class FluxT2IState:
    prompt: str


@dataclass(frozen=True, slots=True)
class FluxI2IState:
    prompt: str
    sources: tuple[ImageSource, ...]
