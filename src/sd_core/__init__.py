from sd_core.flux.pipeline import FluxPipeline
from sd_core.krea.pipeline import KreaPipeline
from sd_core.minimax.pipeline import MiniMaxPipeline
from sd_core.moss.pipeline import MossPipeline
from sd_core.qwen21.pipeline import Qwen21Pipeline
from sd_core.sdxl.pipeline import SdxlPipeline
from sd_core.spatial import canny_edges, depth_map, pose_map
from sd_core.tasks.upscale import upscale

Pipeline = FluxPipeline

__all__ = [
    "MossPipeline", "Qwen21Pipeline",
    "FluxPipeline", "KreaPipeline", "MiniMaxPipeline", "Pipeline", "SdxlPipeline",
    "canny_edges", "depth_map", "pose_map", "upscale",
]
