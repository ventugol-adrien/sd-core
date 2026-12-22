import gc
import traceback
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Literal

from PIL import Image
from sd_models import ImageMapRequest

from sd_core.core.task import Task
from sd_core.core.utils import inference_scope
from sd_core.spatial.image import load_rgb, resolve_source

_DA3_MODEL = "depth-anything/DA3-LARGE"
_V2_MODEL = "depth-anything/Depth-Anything-V2-Large-hf"
_V2_CACHE = Path.home() / ".local/share/sd/spatial/depth"

DepthDevice = Literal["auto", "cpu", "gpu"]


class DepthRequest(ImageMapRequest):
    device: DepthDevice = "auto"


def _da3_depth_image(model, image: Image.Image) -> Image.Image:
    import numpy as np

    prediction = model.inference([image], export_dir=None)
    depth = np.asarray(prediction.depth)[0].astype("float32")
    low, high = float(depth.min()), float(depth.max())
    if high - low < 1e-8:
        normalized = np.zeros(depth.shape, dtype="uint8")
    else:
        normalized = ((high - depth) / (high - low) * 255).round().astype("uint8")
    return Image.fromarray(normalized).resize(image.size, Image.Resampling.BILINEAR)


def _load_da3_estimator(device: str) -> Callable[[Image.Image], Image.Image]:
    depth_anything_3 = import_module("depth_anything_3.api")
    model = depth_anything_3.DepthAnything3.from_pretrained(_DA3_MODEL).to(device).eval()
    print(f"Loaded Depth Anything 3 model {_DA3_MODEL} on {device}")

    def estimate(image: Image.Image) -> Image.Image:
        return _da3_depth_image(model, image)

    return estimate


def _load_v2_estimator(device: str) -> Callable[[Image.Image], Image.Image]:
    import torch
    from transformers import pipeline

    depth_pipeline = pipeline(
        task="depth-estimation",
        model=_V2_MODEL,
        device=device,
        model_kwargs={
            "cache_dir": str(_V2_CACHE),
            "dtype": torch.float16 if device == "cuda" else torch.float32,
        },
    )

    def estimate(image: Image.Image) -> Image.Image:
        return depth_pipeline(image)["depth"]

    return estimate


def _load_depth_estimator(device: DepthDevice = "auto") -> Callable[[Image.Image], Image.Image]:
    import torch

    use_gpu = device != "cpu" and torch.cuda.is_available()
    if device == "gpu" and not use_gpu:
        raise ValueError("GPU depth estimation requires a CUDA or ROCm device")
    target = "cuda" if use_gpu else "cpu"
    try:
        return _load_da3_estimator(target)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(
            f"Depth Anything 3 unavailable ({exc}); "
            "falling back to Depth Anything V2 Large."
        )
        return _load_v2_estimator(target)


class DepthMap(Task[None, DepthRequest, Image.Image]):
    def run(self, context: None) -> Image.Image:
        import torch

        if context is not None:
            raise TypeError("DepthMap does not accept a context")
        image = load_rgb(self._state.image)
        if self._state.device == "cpu":
            with torch.no_grad():
                try:
                    depth = _load_depth_estimator("cpu")(image).convert("L")
                except Exception as exc:
                    # Failed inference frames can retain the entire model.
                    if exc.__traceback__ is not None:
                        traceback.clear_frames(exc.__traceback__)
                    raise
                finally:
                    # Collect model reference cycles without touching the GPU cache.
                    gc.collect()
        else:
            with inference_scope():
                depth = _load_depth_estimator(self._state.device)(image).convert("L")
        if depth.size != image.size:
            depth = depth.resize(image.size, Image.Resampling.BILINEAR)
        return depth


def depth_map(image: str | Path | Image.Image, *, device: DepthDevice = "auto") -> Image.Image:
    return DepthMap(DepthRequest(image=resolve_source(image), device=device)).run(None)
