from collections.abc import Callable
from importlib import import_module
from pathlib import Path

from PIL import Image
from sd_models import ImageMapRequest

from sd_core.core.task import Task
from sd_core.core.utils import inference_scope
from sd_core.spatial.image import load_rgb, resolve_source

_DA3_MODEL = "depth-anything/DA3-LARGE"
_V2_MODEL = "depth-anything/Depth-Anything-V2-Large-hf"
_V2_CACHE = Path.home() / ".local/share/sd/spatial/depth"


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


def _load_da3_estimator() -> Callable[[Image.Image], Image.Image]:
    import torch

    depth_anything_3 = import_module("depth_anything_3.api")
    on_gpu = torch.cuda.is_available()
    device = "cuda" if on_gpu else "cpu"
    model = depth_anything_3.DepthAnything3.from_pretrained(_DA3_MODEL).to(device).eval()
    print(f"Loaded Depth Anything 3 model {_DA3_MODEL} on {device}")

    def estimate(image: Image.Image) -> Image.Image:
        return _da3_depth_image(model, image)

    return estimate


def _load_v2_estimator() -> Callable[[Image.Image], Image.Image]:
    import torch
    from transformers import pipeline

    on_gpu = torch.cuda.is_available()
    depth_pipeline = pipeline(
        task="depth-estimation",
        model=_V2_MODEL,
        device=0 if on_gpu else -1,
        model_kwargs={
            "cache_dir": str(_V2_CACHE),
            "dtype": torch.float16 if on_gpu else torch.float32,
        },
    )

    def estimate(image: Image.Image) -> Image.Image:
        return depth_pipeline(image)["depth"]

    return estimate


def _load_depth_estimator() -> Callable[[Image.Image], Image.Image]:
    try:
        return _load_da3_estimator()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(
            f"Depth Anything 3 unavailable ({exc}); "
            "falling back to Depth Anything V2 Large."
        )
        return _load_v2_estimator()


class DepthMap(Task[None, ImageMapRequest, Image.Image]):
    @inference_scope()
    def run(self, context: None) -> Image.Image:
        if context is not None:
            raise TypeError("DepthMap does not accept a context")
        image = load_rgb(self._state.image)
        depth = _load_depth_estimator()(image).convert("L")
        if depth.size != image.size:
            depth = depth.resize(image.size, Image.Resampling.BILINEAR)
        return depth


def depth_map(image: str | Path | Image.Image) -> Image.Image:
    return DepthMap(ImageMapRequest(image=resolve_source(image))).run(None)
