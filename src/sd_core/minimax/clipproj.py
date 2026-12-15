"""MiniMax-H3 conditioning with NicoLab28's trained ClipProj ridge adapter.

Checkpoint contract: https://github.com/nicolab28/ComfyUI-ClipProj
The projection approximates the teacher's conditioning, not its full capabilities.
"""

from pathlib import Path

import torch
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MiniMaxH3ModularPipeline,
)
from safetensors import safe_open
from torch import nn

CLIPPROJ_REPO = "NicoLab28/ClipProj-MiniMax-H3"
CLIPPROJ_REVISION = "2ebdbcdc27a29a9607efdb221a9afcb9a0cdd808"
CLIPPROJ_FILE = "mmh3-4b-ClipProj-v3.1.safetensors"


class MiniMaxH3ClipProjection(nn.Module):
    """Apply a trained ridge map in standardized float32 activation space."""

    def __init__(self, path: str | Path):
        super().__init__()
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            keys = set(handle.keys())
            required = {"W", "mean_in", "std_in", "mean_out", "std_out", "sink_out"}
            if any(key.startswith("mlp.") for key in keys):
                raise ValueError(
                    "Use a ridge ClipProj checkpoint, not an -mlp checkpoint."
                )
            if not required.issubset(keys) or "tap" not in metadata:
                raise ValueError(
                    "Incomplete ClipProj ridge checkpoint: tensors or tap missing."
                )
            self.tap = int(metadata["tap"])
            if not 0 <= self.tap < 36:
                raise ValueError(
                    "ClipProj tap must select a pre-norm Qwen3-VL-4B hidden state."
                )
            shapes = {
                "W": (2560, 5120),
                "mean_in": (2560,),
                "std_in": (2560,),
                "mean_out": (5120,),
                "std_out": (5120,),
                "sink_out": (5120,),
            }
            for name, shape in shapes.items():
                tensor = handle.get_tensor(name).float()
                if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
                    raise ValueError(
                        f"Invalid ClipProj {name}: expected finite tensor {shape}."
                    )
                if name.startswith("std_") and not (tensor > 0).all():
                    raise ValueError(f"ClipProj {name} must be strictly positive.")
                self.register_buffer(name, tensor)

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != 2560:
            raise ValueError(
                "ClipProj expects hidden states shaped (batch, tokens, 2560)."
            )
        normalized = (hidden_states.float() - self.mean_in) / self.std_in
        projected = (normalized @ self.W) * self.std_out + self.mean_out
        if projected.shape[1]:
            projected[:, 0] = self.sink_out
        if not torch.isfinite(projected).all():
            raise ValueError("ClipProj produced non-finite conditioning.")
        return projected


def load_clip_projection(path: str | Path | None = None) -> MiniMaxH3ClipProjection:
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(CLIPPROJ_REPO, CLIPPROJ_FILE, revision=CLIPPROJ_REVISION)
    return MiniMaxH3ClipProjection(path).eval()


class MiniMaxH3ClipProjEncoderPipeline(MiniMaxH3ModularPipeline):
    @property
    def text_encoder_layer(self):
        return self._clipproj_tap

    def __call__(self, *args, **kwargs):
        if torch.version.hip is not None:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.MATH]):
                return super().__call__(*args, **kwargs)
        return super().__call__(*args, **kwargs)
