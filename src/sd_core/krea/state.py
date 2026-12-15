from dataclasses import dataclass

from sd_models import KreaSettings
from sd_models.models import ImageSource


@dataclass(frozen=True, slots=True)
class KreaContext:
    settings: KreaSettings
    seed: int


@dataclass(frozen=True, slots=True)
class KreaT2IState:
    prompt: str


@dataclass(frozen=True, slots=True)
class KreaI2IState:
    prompt: str
    sources: tuple[ImageSource, ...]
