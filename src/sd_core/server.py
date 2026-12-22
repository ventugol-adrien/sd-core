import shutil
import subprocess
from configparser import Error as ConfigError
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import ValidationError

from sd_models.api import (
    CannyForm,
    GenerationForm,
    ImageOutputForm,
    InitImages,
    SingleImageUpload,
    UpscaleImages,
    UpscaleForm,
    canny_form,
    depth_form,
    flux_options,
    generation_form,
    image_options,
    image_to_image_options,
    image_response,
    int8_options,
    map_response,
    minimax_options,
    overrides,
    pose_form,
    read_upload,
    safe_filename,
    sdxl_options,
    stream_file,
    upscale_form,
    validate_call,
)

from sd_core.core.pipeline import DEFAULT_CONFIG, Pipeline
from sd_core.core.model_cache import activate_family, clear_model_cache
from sd_core.flux.pipeline import FluxPipeline
from sd_core.krea.pipeline import KreaPipeline
from sd_core.minimax.pipeline import MiniMaxPipeline
from sd_core.moss.pipeline import MossPipeline
from sd_core.qwen21.pipeline import Qwen21Pipeline
from sd_core.spatial import canny_edges as generate_canny_edges
from sd_core.spatial import depth_map as generate_depth_map
from sd_core.spatial import pose_map as generate_pose_map
from sd_core.spatial.depth import DepthDevice
from sd_core.sdxl.pipeline import SdxlPipeline
from sd_core.tasks.upscale import upscale as upscale_images

router = APIRouter(tags=["sd-core"])


@router.post("/cleanup")
def cleanup() -> dict[str, str]:
    clear_model_cache()
    return {"status": "cleaned"}


def _load_pipeline(
    family: type[Pipeline], form: GenerationForm, options: dict[str, str]
) -> Pipeline:
    try:
        return family.from_preset(
            form.preset or _DEFAULT_PRESETS[family],
            form.config or DEFAULT_CONFIG,
            **options,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_context=False)) from exc
    except (ConfigError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_DEFAULT_PRESETS: dict[type[Pipeline], str] = {
    FluxPipeline: "flux_fp8",
    MossPipeline: "moss_int8",
    Qwen21Pipeline: "qwen21_int8",
    KreaPipeline: "krea2_fp8",
    MiniMaxPipeline: "minimax_fp8",
    SdxlPipeline: "sdxl_juggernaut",
}


@router.post("/flux_fp8_t2i")
def flux_fp8_t2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    image_options_: Annotated[dict[str, object], Depends(image_options)],
    flux_options_: Annotated[dict[str, object], Depends(flux_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(
        FluxPipeline, form, overrides(form.overrides(), image_options_, flux_options_)
    )
    images = validate_call(lambda: pipeline.t2i(form.prompt, seed=form.seed))
    return image_response(images, form.output or "flux_fp8.png")


@router.post("/flux_fp8_i2i")
def flux_fp8_i2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    init_images: InitImages,
    image_options_: Annotated[dict[str, object], Depends(image_to_image_options)],
    flux_options_: Annotated[dict[str, object], Depends(flux_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(
        FluxPipeline,
        form,
        overrides(form.overrides(), image_options_, flux_options_),
    )
    images = [read_upload(upload) for upload in init_images]
    result = validate_call(
        lambda: pipeline.i2i(form.prompt, init_image=images, seed=form.seed)
    )
    return image_response(result, form.output or "flux_fp8.png")


@router.post("/moss_int8_t2i")
def moss_int8_t2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    options: Annotated[dict[str, object], Depends(int8_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(MossPipeline, form, overrides(form.overrides(), options))
    images = validate_call(lambda: pipeline.t2i(form.prompt, seed=form.seed))
    return image_response(images, form.output or "moss_int8.png")


@router.post("/moss_int8_i2i")
def moss_int8_i2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    init_images: InitImages,
    options: Annotated[dict[str, object], Depends(int8_options)],
    strength: Annotated[float | None, Form()] = None,
) -> StreamingResponse:
    pipeline = _load_pipeline(
        MossPipeline, form, overrides(form.overrides(), options, {"strength": strength})
    )
    images = [read_upload(upload) for upload in init_images]
    result = validate_call(lambda: pipeline.i2i(form.prompt, init_image=images, seed=form.seed))
    return image_response(result, form.output or "moss_int8.png")


@router.post("/qwen21_int8_t2i")
def qwen21_int8_t2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    options: Annotated[dict[str, object], Depends(int8_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(Qwen21Pipeline, form, overrides(form.overrides(), options))
    images = validate_call(lambda: pipeline.t2i(form.prompt, seed=form.seed))
    return image_response(images, form.output or "qwen21_int8.png")


@router.post("/qwen21_int8_i2i")
def qwen21_int8_i2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    init_images: InitImages,
    options: Annotated[dict[str, object], Depends(int8_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(Qwen21Pipeline, form, overrides(form.overrides(), options))
    images = [read_upload(upload) for upload in init_images]
    result = validate_call(lambda: pipeline.i2i(form.prompt, init_image=images, seed=form.seed))
    return image_response(result, form.output or "qwen21_int8.png")


@router.post("/krea2_fp8_t2i")
def krea2_fp8_t2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    image_options_: Annotated[dict[str, object], Depends(image_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(
        KreaPipeline, form, overrides(form.overrides(), image_options_)
    )
    images = validate_call(lambda: pipeline.t2i(form.prompt, seed=form.seed))
    return image_response(images, form.output or "krea2_fp8.png")


@router.post("/krea2_fp8_i2i")
def krea2_fp8_i2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    init_images: InitImages,
    image_options_: Annotated[dict[str, object], Depends(image_to_image_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(
        KreaPipeline, form, overrides(form.overrides(), image_options_)
    )
    images = [read_upload(upload) for upload in init_images]
    result = validate_call(
        lambda: pipeline.i2i(form.prompt, init_image=images, seed=form.seed)
    )
    return image_response(result, form.output or "krea2_fp8.png")


@router.post("/sdxl_t2i")
def sdxl_t2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    image_options_: Annotated[dict[str, object], Depends(image_options)],
    sdxl_options_: Annotated[dict[str, object], Depends(sdxl_options)],
) -> StreamingResponse:
    pipeline = _load_pipeline(
        SdxlPipeline, form, overrides(form.overrides(), image_options_, sdxl_options_)
    )
    images = validate_call(lambda: pipeline.t2i(form.prompt, seed=form.seed))
    return image_response(images, form.output or "sdxl_juggernaut.png")


@router.post("/sdxl_i2i")
def sdxl_i2i(
    form: Annotated[GenerationForm, Depends(generation_form)],
    init_images: InitImages,
    image_options_: Annotated[dict[str, object], Depends(image_to_image_options)],
    sdxl_options_: Annotated[dict[str, object], Depends(sdxl_options)],
) -> StreamingResponse:
    if len(init_images) != 1:
        raise HTTPException(status_code=422, detail="SDXL requires exactly one init-image")
    pipeline = _load_pipeline(
        SdxlPipeline,
        form,
        overrides(form.overrides(), image_options_, sdxl_options_),
    )
    image = read_upload(init_images[0])
    result = validate_call(
        lambda: pipeline.i2i(form.prompt, init_image=image, seed=form.seed)
    )
    return image_response(result, form.output or "sdxl_juggernaut.png")


def _encode_video(frames: list[Image.Image], output: Path) -> None:
    if not shutil.which("ffmpeg"):
        raise HTTPException(
            status_code=503,
            detail="MiniMax MP4 export requires ffmpeg with libx264 on PATH",
        )
    if not frames:
        raise HTTPException(status_code=500, detail="Video generation returned no frames")
    width, height = frames[0].size
    command = [
        "ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-framerate", "24", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        if encoder.stdin is None:
            raise RuntimeError("Could not open ffmpeg input stream")
        with encoder.stdin:
            for frame in frames:
                encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def _video_filename(output: str) -> str:
    filename = safe_filename(output, "video.mp4")
    if Path(filename).suffix.lower() != ".mp4":
        raise HTTPException(status_code=422, detail="output must have an .mp4 extension")
    return filename


def _require_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise HTTPException(
            status_code=503,
            detail="MiniMax MP4 export requires ffmpeg with libx264 on PATH",
        )


def _video_response(frames: list[Image.Image], filename: str) -> StreamingResponse:
    temporary = TemporaryDirectory()
    path = Path(temporary.name) / filename
    _encode_video(frames, path)
    return stream_file(path, filename, temporary, "video/mp4")


@router.post("/minimax_fp8_t2v")
def minimax_fp8_t2v(
    form: Annotated[GenerationForm, Depends(generation_form)],
    options: Annotated[dict[str, object], Depends(minimax_options)],
) -> StreamingResponse:
    filename = _video_filename(form.output or "minimax_t2v.mp4")
    _require_ffmpeg()
    pipeline = _load_pipeline(
        MiniMaxPipeline, form, overrides(form.overrides(), options)
    )
    frames = validate_call(lambda: pipeline.t2v(form.prompt, seed=form.seed))
    return _video_response(frames, filename)


@router.post("/minimax_fp8_i2v")
def minimax_fp8_i2v(
    form: Annotated[GenerationForm, Depends(generation_form)],
    init_images: InitImages,
    options: Annotated[dict[str, object], Depends(minimax_options)],
) -> StreamingResponse:
    if len(init_images) != 1:
        raise HTTPException(status_code=422, detail="MiniMax-H3 requires exactly one init-image")
    filename = _video_filename(form.output or "minimax_i2v.mp4")
    _require_ffmpeg()
    pipeline = _load_pipeline(
        MiniMaxPipeline, form, overrides(form.overrides(), options)
    )
    image = read_upload(init_images[0])
    frames = validate_call(
        lambda: pipeline.i2v(form.prompt, init_image=image, seed=form.seed)
    )
    return _video_response(frames, filename)


@router.post("/upscale")
def upscale(
    images: UpscaleImages,
    form: Annotated[UpscaleForm, Depends(upscale_form)],
) -> StreamingResponse:
    activate_family("upscale")
    sources = [read_upload(upload) for upload in images]
    result = validate_call(
        lambda: upscale_images(
            sources, scale=form.scale, model_path=form.model_path
        )
    )
    return image_response(result, form.output)


@router.post("/depth_map")
def depth_map(
    image: SingleImageUpload,
    form: Annotated[ImageOutputForm, Depends(depth_form)],
    device: Annotated[DepthDevice, Form()] = "auto",
) -> StreamingResponse:
    if device != "cpu":
        activate_family("depth_map")
    source = read_upload(image)
    result = validate_call(lambda: generate_depth_map(source, device=device))
    return map_response(result, form.output)


@router.post("/depth_map/cpu")
def cpu_depth_map(
    image: SingleImageUpload,
    form: Annotated[ImageOutputForm, Depends(depth_form)],
) -> StreamingResponse:
    return depth_map(image, form, device="cpu")


@router.post("/canny_edges")
def canny_edges(
    image: SingleImageUpload,
    form: Annotated[CannyForm, Depends(canny_form)],
) -> StreamingResponse:
    activate_family("canny_edges")
    source = read_upload(image)
    result = validate_call(
        lambda: generate_canny_edges(
            source, form.low_threshold, form.high_threshold
        )
    )
    return map_response(result, form.output)


@router.post("/pose_map")
def pose_map(
    image: SingleImageUpload,
    form: Annotated[ImageOutputForm, Depends(pose_form)],
) -> StreamingResponse:
    activate_family("pose_map")
    source = read_upload(image)
    result = validate_call(lambda: generate_pose_map(source))
    return map_response(result, form.output)