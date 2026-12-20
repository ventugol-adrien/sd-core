import shutil
import subprocess
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from configparser import Error as ConfigError
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from sd_models.models import DEFAULT_UPSCALER

from sd_core.core.pipeline import DEFAULT_CONFIG, Pipeline
from sd_core.flux.pipeline import FluxPipeline
from sd_core.krea.pipeline import KreaPipeline
from sd_core.minimax.pipeline import MiniMaxPipeline
from sd_core.spatial import canny_edges as generate_canny_edges
from sd_core.spatial import depth_map as generate_depth_map
from sd_core.spatial import pose_map as generate_pose_map
from sd_core.sdxl.pipeline import SdxlPipeline
from sd_core.tasks.upscale import upscale as upscale_images


def _generation_parser(description: str, preset: str, output: str) -> ArgumentParser:
    parser = ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--preset", default=preset)
    parser.add_argument("--width", type=int, help="Output width")
    parser.add_argument("--height", type=int, help="Output height")
    parser.add_argument("--steps", type=int, help="Number of inference steps")
    parser.add_argument("--prompt", required=True, help="Generation prompt")
    parser.add_argument("--seed", type=int, default=-1, help="Random seed")
    parser.add_argument("--output", type=Path, default=Path(output))
    return parser


def _parser(description: str, preset: str) -> ArgumentParser:
    parser = _generation_parser(description, preset, f"{preset}.png")
    parser.add_argument("--cfg", type=float, help="Guidance scale")
    parser.add_argument("--batch-size", "--batch_size", type=int, help="Batch size")
    parser.add_argument("--vae-tiling", "--vae_tiling", action=BooleanOptionalAction)
    parser.add_argument(
        "--upscale", type=float, nargs="?", const=4,
        help="Scale outputs (1 disables, bare flag uses 4)",
    )
    parser.add_argument("--upscale-model-path", type=Path)
    return parser


def _flux_parser(description: str) -> ArgumentParser:
    parser = _parser(description, "flux_fp8")
    parser.add_argument("--model", choices=["flux_fp8"])
    parser.add_argument("--sequential", action="store_true", default=None)
    return parser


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
    parser.add_argument(
        "--init-image", type=Path, action="append", required=True,
        help="Repeat for additional references",
    )
    parser.add_argument("--strength", type=float, help="Denoising strength (0 to 1)")


def flux_fp8_i2i() -> None:
    parser = _flux_parser("Flux FP8 image-to-image")
    _image_inputs(parser)
    pipeline, args = _load(parser, FluxPipeline)
    images = pipeline.i2i(args.prompt, init_image=args.init_image, seed=args.seed)
    _save(images, args.output)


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
    parser = _parser(description, "sdxl_juggernaut")
    parser.add_argument("--negative-prompt")
    parser.add_argument("--scheduler", choices=["dpmpp_2m", "euler"])
    parser.add_argument("--prediction-type", choices=["epsilon", "v_prediction"])
    return parser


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
    parser = ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("image", type=Path, help="Input image")
    parser.add_argument("--output", type=Path, default=Path(output))
    return parser


def _save_map(image: Image.Image, output: Path) -> None:
    image.save(output)
    print(output)


def depth_map() -> None:
    parser = _map_parser("Generate a depth map", "depth.png")
    args = parser.parse_args()
    _save_map(generate_depth_map(args.image), args.output)


def _canny_parser() -> ArgumentParser:
    parser = _map_parser("Generate Canny edges", "canny.png")
    parser.add_argument("--low-threshold", type=int, default=100)
    parser.add_argument("--high-threshold", type=int, default=200)
    return parser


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
    parser = _generation_parser(description, "minimax_fp8", output)
    parser.add_argument("--frames", type=int, help="124 to 345 frames in increments of 17")
    return parser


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
    parser = ArgumentParser(description="Real-ESRGAN x4plus image upscaling", allow_abbrev=False)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--scale", type=float, default=4)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_UPSCALER)
    parser.add_argument("--output", type=Path, default=Path("upscaled.png"))
    return parser


def upscale() -> None:
    parser = _upscale_parser()
    args = parser.parse_args()
    try:
        images = upscale_images(args.images, scale=args.scale, model_path=args.model_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    _save(images, args.output)
