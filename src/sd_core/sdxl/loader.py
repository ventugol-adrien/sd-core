import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
)
from sd_models import SdxlSettings

from sd_core.core.utils import resolve_model_path
from sd_core.core.model_cache import cached_model


def needs_cpu_vae() -> bool:
    if not torch.version.hip:
        return False
    gpu = torch.cuda.get_device_properties(0)
    if os.getenv("SD_FORCE_CPU_VAE") == "1" or gpu.total_memory < 24 * 2**30:
        return True
    profile = os.getenv("SD_ROCM_PROFILE", "auto").strip().lower()
    if profile in {"w7800", "native", "optimized"}:
        return False
    arch = getattr(gpu, "gcnArchName", "").split(":")[0]
    return profile != "auto" or not (arch == "gfx1100" or "w7800" in gpu.name.lower())


def _cache_path(checkpoint: Path) -> Path:
    stat = checkpoint.stat()
    identity = f"{checkpoint.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    key = sha256(identity.encode()).hexdigest()[:16]
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "sd-core" / "sdxl" / f"{checkpoint.stem}-{key}"


def _load_checkpoint(
    checkpoint: Path, save_pipeline: bool
) -> StableDiffusionXLPipeline:
    cache = _cache_path(checkpoint) if save_pipeline else None
    if cache is not None and (cache / "model_index.json").is_file():
        return StableDiffusionXLPipeline.from_pretrained(
            cache, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
        )

    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16
    )
    pipe = StableDiffusionXLPipeline.from_single_file(
        str(checkpoint), vae=vae, torch_dtype=torch.float16, use_safetensors=True
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as staging:
            pipe.save_pretrained(staging, safe_serialization=True)
            Path(staging).rename(cache)
    return pipe


def load_pipeline(settings: SdxlSettings) -> StableDiffusionXLPipeline:
    checkpoint = resolve_model_path(settings.model_path)
    pipe = cached_model(
        "sdxl",
        ("checkpoint", checkpoint, settings.save_pipeline),
        lambda: _load_checkpoint(checkpoint, settings.save_pipeline),
    )
    options: dict[str, str | bool] = {"prediction_type": settings.prediction_type}
    if settings.prediction_type == "v_prediction":
        options.update(rescale_betas_zero_snr=True, timestep_spacing="trailing")
    if settings.scheduler == "euler":
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, **options)
    else:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2,
            use_karras_sigmas=True, **options
        )
    if settings.vae_tiling:
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
        pipe.vae.tile_sample_min_size = 1536
        pipe.vae.tile_latent_min_size = 1536 // pipe.vae_scale_factor
        pipe.vae.tile_overlap_factor = 0.375
    else:
        pipe.vae.disable_tiling()
        pipe.vae.disable_slicing()
    return pipe.to("cuda")


def load_i2i_pipeline(settings: SdxlSettings) -> StableDiffusionXLImg2ImgPipeline:
    return StableDiffusionXLImg2ImgPipeline.from_pipe(load_pipeline(settings))
