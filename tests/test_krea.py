import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError
from sd_models import ImageToImageRequest

from sd_core import KreaPipeline
from sd_core.cli import krea2_fp8_i2i, krea2_fp8_t2i


class KreaTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = KreaPipeline.from_preset("krea2_fp8")

    def test_zero_strength_fits_independent_copies_without_weights(self):
        source = Image.new("RGB", (40, 60), "red")
        images = self.pipeline.execute(ImageToImageRequest(
            prompt="apple", init_image=source, width=64, height=32, strength=0, batch_size=2
        ))
        self.assertEqual([image.size for image in images], [(64, 32), (64, 32)])
        self.assertIsNot(images[0], images[1])
        self.assertEqual(images[1].getpixel((1, 1)), (255, 0, 0))

    def test_rejects_invalid_requests_before_loading(self):
        with self.assertRaises(ValidationError):
            KreaPipeline.from_preset("flux_fp8")
        with self.assertRaises(ValidationError):
            self.pipeline.t2i("apple", width=520)
        with self.assertRaises(ValidationError):
            self.pipeline.i2i("apple", [])
        with self.assertRaises(ValidationError):
            self.pipeline.i2i("apple", "missing.png", strength=1.1)

    @patch("sd_core.krea.inference.run_i2i")
    @patch("sd_core.krea.inference.run_t2i")
    def test_cli_preserves_references_and_separate_batch_size(self, generate, edit):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "apple.png"
            generate.return_value = [Image.new("RGB", (64, 32))]
            with patch("sys.argv", ["krea2_fp8_t2i", "--prompt", "apple", "--output", str(output)]):
                krea2_fp8_t2i()
            generate.assert_called_once()
            edit.assert_not_called()
            edit.return_value = [Image.new("RGB", (32, 32))]
            with patch("sys.argv", [
                "krea2_fp8_i2i", "--prompt", "pear", "--init-image", str(output),
                "--init-image", str(output), "--strength", "0.5", "--seed", "0",
                "--output", str(Path(directory) / "pear.png"),
            ]):
                krea2_fp8_i2i()
            context, prompt, images = edit.call_args.args
            self.assertEqual((prompt, context.seed, context.settings.strength), ("pear", 0, 0.5))
            self.assertEqual([image.size for image in images], [(64, 32), (64, 32)])
            self.assertEqual(context.settings.batch_size, 1)

    @patch("sd_core.core.pipeline.upscale")
    @patch("sd_core.krea.inference.run_t2i")
    def test_upscale_and_steps_are_per_request(self, generate, upscale):
        self.pipeline.t2i("apple", steps=2, upscale=2)
        self.assertEqual(generate.call_args.args[0].settings.steps, 2)
        self.pipeline.t2i("pear")
        self.assertEqual(generate.call_args.args[0].settings.steps, 8)
        upscale.assert_called_once()
