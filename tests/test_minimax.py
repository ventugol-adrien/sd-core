import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError
from sd_models import MiniMaxI2VRequest, MiniMaxT2VRequest

from sd_core import MiniMaxPipeline
from sd_core.cli import minimax_fp8_i2v, minimax_fp8_t2v


class MiniMaxTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = MiniMaxPipeline.from_preset("minimax_fp8")

    def test_invalid_requests_fail_before_loading(self):
        for overrides in (
            {"width": 240}, {"height": 0}, {"frames": 107}, {"frames": 125},
            {"frames": 362}, {"steps": 1}, {"cfg": 4}, {"negative_prompt": "blur"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValidationError):
                self.pipeline.t2v("boat", **overrides)
        with self.assertRaises(ValidationError):
            MiniMaxPipeline.from_preset("minimax_fp8", frames="130")
        with self.assertRaises(ValidationError):
            MiniMaxI2VRequest(prompt="boat", init_image=["one.png", "two.png"])
        with self.assertRaises(ValidationError):
            self.pipeline.t2v("   ")

    @patch("sd_core.minimax.inference.run_t2v")
    @patch("sd_core.minimax.inference.run_i2v")
    def test_video_tasks_and_overrides_are_independent(self, animate, generate):
        source = Image.new("RGBA", (64, 32), "blue")
        result = self.pipeline.execute(MiniMaxI2VRequest(
            prompt="boat", init_image=source, seed=0, width=320, height=192, frames=345, steps=2
        ))
        self.assertIs(result, animate.return_value)
        generate.assert_not_called()
        context, prompt, image = animate.call_args.args
        self.assertEqual((context.seed, prompt, image.mode), (0, "boat", "RGB"))
        self.assertEqual((context.settings.frames, context.settings.steps), (345, 2))
        self.assertEqual((context.settings.width, context.settings.height), (320, 192))
        self.pipeline.execute(MiniMaxT2VRequest(prompt="lake"))
        self.assertEqual(generate.call_args.args[0].settings.frames, 124)
        animate.assert_called_once()

    @patch("sd_core.cli._save_video")
    @patch("sd_core.cli.shutil.which", return_value="/usr/bin/ffmpeg")
    @patch("sd_core.minimax.inference.run_i2v")
    def test_cli_first_frame_and_mp4_output(self, animate, which, save):
        with TemporaryDirectory() as directory:
            image = Path(directory) / "input.png"
            output = Path(directory) / "clip.mp4"
            Image.new("RGB", (32, 32), "blue").save(image)
            with patch("sys.argv", [
                "minimax_fp8_i2v", "--prompt", "lake", "--init-image", str(image),
                "--output", str(output), "--frames", "141", "--steps", "2",
            ]):
                minimax_fp8_i2v()
            context, _, frame = animate.call_args.args
            self.assertEqual(context.settings.frames, 141)
            self.assertEqual(frame.getpixel((0, 0)), (0, 0, 255))
            save.assert_called_once_with(animate.return_value, output)

    def test_cli_rejects_wrong_operation_inputs(self):
        for entry, args in (
            (minimax_fp8_t2v, ["--init-image", "input.png"]),
            (minimax_fp8_t2v, ["--upscale", "2"]),
            (minimax_fp8_i2v, []),
        ):
            with (
                patch("sys.argv", ["minimax", "--prompt", "lake", *args]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                entry()
            self.assertEqual(error.exception.code, 2)
