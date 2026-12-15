from dataclasses import dataclass

from sd_models import MiniMaxSettings
from sd_models.models import ImageSource


@dataclass(frozen=True, slots=True)
class MiniMaxContext:
    settings: MiniMaxSettings
    seed: int


@dataclass(frozen=True, slots=True)
class MiniMaxT2VState:
    prompt: str


@dataclass(frozen=True, slots=True)
class MiniMaxI2VState:
    prompt: str
    source: ImageSource
