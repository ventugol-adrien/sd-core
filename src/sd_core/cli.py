import shutil
import subprocess
from argparse import ArgumentParser, Namespace
from configparser import Error as ConfigError
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from sd_models.cli import (
    canny_parser,
    flux_parser,
    generation_parser,
    image_inputs,
    int8_parser,
    map_parser,
    minimax_parser,
    parser as generation_options_parser,
    sdxl_parser,
    upscale_parser,
)

from sd_core.core.pipeline import DEFAULT_CONFIG, Pipeline
from sd_core.flux.pipeline import FluxPipeline
from sd_core.krea.pipeline import KreaPipeline
from sd_core.minimax.pipeline import MiniMaxPipeline
from sd_core.moss.pipeline import MossPipeline
from sd_core.qwen21.pipeline import Qwen21Pipeline
from sd_core.spatial import canny_edges as generate_canny_edges
from sd_core.spatial import depth_map as generate_depth_map
from sd_core.spatial import pose_map as generate_pose_map
from sd_core.sdxl.pipeline import SdxlPipeline
from sd_core.tasks.upscale import upscale as upscale_images


def _generation_parser(description: str, preset: str, output: str) -> ArgumentParser:
    return generation_parser(description, preset, output, DEFAULT_CONFIG)


def _parser(description: str, preset: str) -> ArgumentParser:
    return generation_options_parser(description, preset, DEFAULT_CONFIG)


def _flux_parser(description: str) -> ArgumentParser:
    return flux_parser(description, DEFAULT_CONFIG)


def _load[P: Pipeline](parser: ArgumentParser, family: type[P]) -> tuple[P, Namespace]:
    args = parser.parse_args()
    overrides = {
        key: str(value)
        for key, value in vars(args).items()
        if key not in {"config", "preset", "prompt", "seed", "output", "init_image"}
        and value is not None
    }
    try:
        pipeline = family.from_preset(args.preset, args.config, **overrides)
    except (ConfigError, OSError, ValueError) as exc:
        parser.error(str(exc))

    return pipeline, args


def _save(images: list[Image.Image], output: Path) -> None:
    for index, image in enumerate(images, start=1):
        path = output
        if len(images) > 1:
            path = path.with_stem(f"{path.stem}-{index}")
        image.save(path)
        print(path)


def flux_fp8_t2i() -> None:
    pipeline, args = _load(_flux_parser("Flux FP8 text-to-image"), FluxPipeline)
    images = pipeline.t2i(args.prompt, seed=args.seed)
    _save(images, args.output)


def _image_inputs(parser: ArgumentParser) -> None:
    image_inputs(parser)


def flux_fp8_i2i() -> None:
    parser = _flux_parser("Flux FP8 image-to-image")
    _image_inputs(parser)
    pipeline, args = _load(parser, FluxPipeline)
    images = pipeline.i2i(args.prompt, init_image=args.init_image, seed=args.seed)
    _save(images, args.output)


def moss_int8_t2i() -> None:
    pipeline, args = _load(int8_parser("moss_int8_t2i", DEFAULT_CONFIG), MossPipeline)
    _save(pipeline.t2i(args.prompt, seed=args.seed), args.output)


def moss_int8_i2i() -> None:
    pipeline, args = _load(int8_parser("moss_int8_i2i", DEFAULT_CONFIG), MossPipeline)
    _save(pipeline.i2i(args.prompt, init_image=args.init_image, seed=args.seed), args.output)


def qwen21_int8_t2i() -> None:
    pipeline, args = _load(int8_parser("qwen21_int8_t2i", DEFAULT_CONFIG), Qwen21Pipeline)
    _save(pipeline.t2i(args.prompt, seed=args.seed), args.output)


def qwen21_int8_i2i() -> None:
    pipeline, args = _load(int8_parser("qwen21_int8_i2i", DEFAULT_CONFIG), Qwen21Pipeline)
    _save(pipeline.i2i(args.prompt, init_image=args.init_image, seed=args.seed), args.output)


def krea2_fp8_t2i() -> None:
    parser = _parser("Krea 2 FP8 text-to-image", "krea2_fp8")
    pipeline, args = _load(parser, KreaPipeline)
    _save(pipeline.t2i(args.prompt, seed=args.seed), args.output)


def krea2_fp8_i2i() -> None:
    parser = _parser("Krea 2 FP8 image-to-image", "krea2_fp8")
    _image_inputs(parser)
    pipeline, args = _load(parser, KreaPipeline)
    _save(pipeline.i2i(args.prompt, init_image=args.init_image, seed=args.seed), args.output)


def _sdxl_parser(description: str) -> ArgumentParser:
    return sdxl_parser(description, DEFAULT_CONFIG)


def sdxl_t2i() -> None:
    parser = _sdxl_parser("SDXL text-to-image")
    pipeline, args = _load(parser, SdxlPipeline)
    images = pipeline.t2i(args.prompt, seed=args.seed)
    _save(images, args.output)


def sdxl_i2i() -> None:
    parser = _sdxl_parser("SDXL image-to-image")
    parser.add_argument("--init-image", type=Path, required=True, action="append")
    parser.add_argument("--strength", type=float, help="Denoising strength (0 to 1)")
    pipeline, args = _load(parser, SdxlPipeline)
    if len(args.init_image) != 1:
        parser.error("SDXL requires exactly one --init-image")
    images = pipeline.i2i(args.prompt, init_image=args.init_image[0], seed=args.seed)
    _save(images, args.output)


def _map_parser(description: str, output: str) -> ArgumentParser:
    return map_parser(description, output)


def _save_map(image: Image.Image, output: Path) -> None:
    image.save(output)
    print(output)


def depth_map() -> None:
    parser = _map_parser("Generate a depth map", "depth.png")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    _save_map(generate_depth_map(args.image, device=args.device), args.output)


def _canny_parser() -> ArgumentParser:
    return canny_parser()


def canny_edges() -> None:
    parser = _canny_parser()
    args = parser.parse_args()
    _save_map(
        generate_canny_edges(
            args.image, args.low_threshold, args.high_threshold
        ),
        args.output,
    )


def pose_map() -> None:
    parser = _map_parser("Generate an OpenPose skeleton map", "pose.png")
    args = parser.parse_args()
    _save_map(generate_pose_map(args.image), args.output)


def _minimax_parser(description: str, output: str) -> ArgumentParser:
    return minimax_parser(description, output, DEFAULT_CONFIG)


def _load_video(parser: ArgumentParser) -> tuple[MiniMaxPipeline, Namespace]:
    pipeline, args = _load(parser, MiniMaxPipeline)
    if not shutil.which("ffmpeg"):
        parser.error("MiniMax MP4 export requires ffmpeg with libx264 on PATH")
    if args.output.suffix.lower() != ".mp4" or not args.output.parent.is_dir():
        parser.error("--output must be an MP4 path in an existing directory")
    return pipeline, args


def _save_video(frames: list[Image.Image], output: Path) -> None:
    width, height = frames[0].size
    with TemporaryDirectory(dir=output.parent) as directory:
        video = Path(directory) / "video.mp4"
        command = [
            "ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-framerate", "24", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            assert encoder.stdin is not None
            with encoder.stdin:
                for frame in frames:
                    encoder.stdin.write(frame.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        video.replace(output)
    print(output)


def minimax_fp8_t2v() -> None:
    parser = _minimax_parser("MiniMax-H3 text-to-video", "minimax_t2v.mp4")
    pipeline, args = _load_video(parser)
    _save_video(pipeline.t2v(args.prompt, seed=args.seed), args.output)


def minimax_fp8_i2v() -> None:
    parser = _minimax_parser("MiniMax-H3 image-to-video", "minimax_i2v.mp4")
    parser.add_argument("--init-image", "--image", type=Path, required=True, action="append")
    pipeline, args = _load_video(parser)
    if len(args.init_image) != 1:
        parser.error("MiniMax-H3 requires exactly one starting image")
    frames = pipeline.i2v(args.prompt, init_image=args.init_image[0], seed=args.seed)
    _save_video(frames, args.output)


def _upscale_parser() -> ArgumentParser:
    return upscale_parser()


def upscale() -> None:
    parser = _upscale_parser()
    args = parser.parse_args()
    try:
        images = upscale_images(args.images, scale=args.scale, model_path=args.model_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    _save(images, args.output)
