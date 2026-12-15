from pathlib import Path

from PIL import Image
from sd_models import ImageMapRequest

from sd_core.core.task import Task
from sd_core.core.utils import inference_scope
from sd_core.spatial.image import load_rgb, resolve_source

_POSE_MODEL = "lllyasviel/Annotators"
_MODEL_CACHE = Path.home() / "sd_annotators"
_DETECT_RESOLUTION = 1024


def _load_pose_detector():
    import torch
    from controlnet_aux import OpenposeDetector

    detector = OpenposeDetector.from_pretrained(
        _POSE_MODEL, cache_dir=str(_MODEL_CACHE)
    )
    if torch.cuda.is_available():
        detector = detector.to("cuda")
    return detector


class PoseMap(Task[None, ImageMapRequest, Image.Image]):
    @inference_scope()
    def run(self, context: None) -> Image.Image:
        if context is not None:
            raise TypeError("PoseMap does not accept a context")
        image = load_rgb(self._state.image)
        pose = _load_pose_detector()(
            image,
            hand_and_face=True,
            detect_resolution=_DETECT_RESOLUTION,
            image_resolution=_DETECT_RESOLUTION,
        ).convert("RGB")
        if pose.size != image.size:
            pose = pose.resize(image.size, Image.Resampling.LANCZOS)
        return pose


def pose_map(image: str | Path | Image.Image) -> Image.Image:
    return PoseMap(ImageMapRequest(image=resolve_source(image))).run(None)
