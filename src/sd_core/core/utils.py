import gc
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from secrets import randbits
from typing import TYPE_CHECKING

from PIL import Image, ImageOps
from sd_models.models import ImageSource

from sd_core.core.runtime import initialize_runtime

if TYPE_CHECKING:
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler


def partial_flow_schedule(
    scheduler: "FlowMatchEulerDiscreteScheduler",
    device: "torch.device",
    strength: float,
    steps: int,
    mu: float,
) -> tuple["torch.Tensor", list[float]]:
    # Mix at the shifted sigma but pass the linear tail so Diffusers shifts it only once.
    schedule = [i / steps for i in range(steps, 0, -1)]
    scheduler.set_timesteps(sigmas=schedule, mu=mu, device=device)
    start = min(round((1 - strength) * steps), steps - 1)
    return scheduler.sigmas[start], schedule[start:]


def read_image(source: ImageSource) -> Image.Image:
    if isinstance(source, Path):
        with Image.open(source.expanduser()) as image:
            return image.convert("RGB")
    return source.convert("RGB")


def prepare_image(source: ImageSource, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(read_image(source), size, method=Image.Resampling.LANCZOS)


def resolve_model_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        candidates = (path,)
    else:
        home = Path.home()
        candidates = (home / ".local/share" / path, home / path, Path("/") / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Model file not found. Checked: " + ", ".join(map(str, candidates)))


def resolve_seed(seed: int) -> int:
    return randbits(32) if seed == -1 else seed


@contextmanager
def inference_scope():
    import torch

    initialize_runtime()
    try:
        with torch.no_grad():
            yield
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def attention_context():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = os.environ.get("SD_SDPA_BACKEND", "auto").strip().lower()
    backends = {
        "math": SDPBackend.MATH,
        "flash": SDPBackend.FLASH_ATTENTION,
        "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
    }
    if backend not in ("", "auto") and backend not in backends:
        raise ValueError(f"Unknown SD_SDPA_BACKEND: {backend!r}")
    return sdpa_kernel(backends[backend]) if backend in backends else nullcontext()
