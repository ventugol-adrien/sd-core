from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image

from sd_core.core.task import Task
from sd_core.core.utils import partial_flow_schedule, prepare_image
from sd_core.flux.state import FluxContext, FluxI2IState, FluxT2IState

if TYPE_CHECKING:
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler


def partial_denoise(
    scheduler: FlowMatchEulerDiscreteScheduler,
    canvas: torch.Tensor,
    strength: float,
    steps: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, list[float]]:
    import torch
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    mu = compute_empirical_mu(canvas.shape[-2] * canvas.shape[-1], steps)
    shifted, tail = partial_flow_schedule(scheduler, canvas.device, strength, steps, mu)
    sigma = float(shifted)
    noise = torch.randn(
        canvas.shape, generator=generator, device=canvas.device, dtype=canvas.dtype
    )
    return (1 - sigma) * canvas + sigma * noise, tail


class FluxT2I(Task[FluxContext, FluxT2IState, list[Image.Image]]):
    def run(self, context: FluxContext) -> list[Image.Image]:
        from sd_core.flux.klein_pipeline import run_t2i

        return run_t2i(context, self._state.prompt)


class FluxI2I(Task[FluxContext, FluxI2IState, list[Image.Image]]):
    def run(self, context: FluxContext) -> list[Image.Image]:
        settings = context.settings
        if not self._state.sources:
            raise ValueError("Image-to-image requires an input image")
        size = (settings.width, settings.height)
        images = [prepare_image(source, size) for source in self._state.sources]
        if settings.strength == 0:
            return [images[0].copy() for _ in range(settings.batch_size)]

        from sd_core.flux.klein_pipeline import run_i2i

        return run_i2i(context, self._state.prompt, images)


