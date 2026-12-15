import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image
from pydantic import ValidationError

from sd_core import FluxPipeline, SdxlPipeline, upscale
from sd_core.cli import sdxl_t2i


class NearestX4(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, pixels):
        return torch.nn.functional.interpolate(pixels, scale_factor=4, mode="nearest")


class UpscaleTests(unittest.TestCase):
    @patch("sd_core.tasks.realesrgan.load_model", return_value=NearestX4())
    def test_batch_preserves_order_and_tile_boundaries(self, load):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            first = Image.new("RGB", (515, 3), "blue")
            first.putpixel((512, 1), (255, 0, 0))
            first.save(path)
            second = first.transpose(Image.Transpose.TRANSPOSE)
            outputs = upscale([path, second], model_path=path)
            load.assert_called_once_with(path)
            for source, output in zip([first, second], outputs, strict=True):
                expected = source.resize((source.width * 4, source.height * 4), Image.Resampling.NEAREST)
                self.assertEqual(output, expected)
            self.assertEqual(upscale(first, scale=2, model_path=path)[0].size, (1030, 6))

    @patch("sd_core.core.pipeline.upscale")
    @patch("sd_core.flux.pipeline.FluxT2I")
    @patch("sd_core.flux.pipeline.FluxI2I")
    @patch("sd_core.sdxl.pipeline.SdxlT2I")
    def test_shared_postprocessing_and_request_isolation(self, sdxl, edit, generate, resize):
        batch = [Image.new("RGB", (32, 32))]
        for task in (sdxl, edit, generate):
            task.return_value.run.return_value = batch
        flux = FluxPipeline.from_preset("flux_fp8", upscale="2", upscale_model_path="local.pth")
        self.assertIs(flux.t2i("apple", upscale=1), batch)
        resize.assert_not_called()
        self.assertIs(flux.i2i("apple", batch), resize.return_value)
        resize.assert_called_once_with(batch, scale=2, model_path=Path("local.pth"))
        resize.return_value = []
        with patch("sys.argv", ["sdxl_t2i", "--prompt", "apple", "--upscale", "3"]):
            sdxl_t2i()
        self.assertEqual(resize.call_count, 2)
        self.assertEqual(resize.call_args.kwargs["scale"], 3)

    def test_invalid_input_and_missing_checkpoint_fail_explicitly(self):
        with self.assertRaises(ValidationError):
            upscale([])
        with self.assertRaises(ValidationError):
            upscale("apple.png", scale=float("inf"))
        with self.assertRaises(ValidationError):
            SdxlPipeline.from_preset("sdxl_juggernaut").t2i("apple", upscale=0)
        with TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            upscale("apple.png", model_path=Path(directory) / "missing.pth")
