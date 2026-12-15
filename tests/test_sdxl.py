import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from diffusers import DPMSolverMultistepScheduler, EulerDiscreteScheduler
from PIL import Image
from pydantic import ValidationError
from sd_models import ImageToImageRequest, SdxlI2IRequest, TextToImageRequest

from sd_core import SdxlPipeline
from sd_core.cli import sdxl_i2i, sdxl_t2i
from sd_core.sdxl.loader import _cache_path, _load_checkpoint


class SdxlTests(unittest.TestCase):
    def test_pipeline_saving_is_a_preset_setting(self):
        preset = SdxlPipeline.from_preset("sdxl_juggernaut")
        enabled = SdxlPipeline.from_preset("sdxl_juggernaut", save_pipeline="true")
        self.assertFalse(preset._settings.save_pipeline)
        self.assertTrue(enabled._settings.save_pipeline)

    def test_disabled_pipeline_saving_bypasses_existing_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "juggernaut.safetensors"
            checkpoint.write_bytes(b"checkpoint")
            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(root / "cache")}):
                cache = _cache_path(checkpoint)
                cache.mkdir(parents=True)
                (cache / "model_index.json").touch()
                pipe = Mock()
                with (
                    patch("sd_core.sdxl.loader.AutoencoderKL.from_pretrained"),
                    patch(
                        "sd_core.sdxl.loader.StableDiffusionXLPipeline.from_single_file",
                        return_value=pipe,
                    ) as from_single_file,
                    patch("sd_core.sdxl.loader.StableDiffusionXLPipeline.from_pretrained")
                        as from_pretrained,
                ):
                    result = _load_checkpoint(checkpoint, save_pipeline=False)

            self.assertIs(result, pipe)
            from_single_file.assert_called_once()
            from_pretrained.assert_not_called()
            pipe.save_pretrained.assert_not_called()

    def test_enabled_pipeline_saving_reuses_existing_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "juggernaut.safetensors"
            checkpoint.write_bytes(b"checkpoint")
            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(root / "cache")}):
                cache = _cache_path(checkpoint)
                cache.mkdir(parents=True)
                (cache / "model_index.json").touch()
                pipe = Mock()
                with (
                    patch(
                        "sd_core.sdxl.loader.StableDiffusionXLPipeline.from_pretrained",
                        return_value=pipe,
                    ) as from_pretrained,
                    patch("sd_core.sdxl.loader.StableDiffusionXLPipeline.from_single_file")
                        as from_single_file,
                ):
                    result = _load_checkpoint(checkpoint, save_pipeline=True)

            self.assertIs(result, pipe)
            from_pretrained.assert_called_once()
            from_single_file.assert_not_called()

    def test_enabled_pipeline_saving_persists_new_conversion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "juggernaut.safetensors"
            checkpoint.write_bytes(b"checkpoint")
            with patch.dict(os.environ, {"XDG_CACHE_HOME": str(root / "cache")}):
                cache = _cache_path(checkpoint)
                vae = Mock()
                pipe = Mock()
                with (
                    patch(
                        "sd_core.sdxl.loader.AutoencoderKL.from_pretrained",
                        return_value=vae,
                    ),
                    patch(
                        "sd_core.sdxl.loader.StableDiffusionXLPipeline.from_single_file",
                        return_value=pipe,
                    ) as from_single_file,
                ):
                    result = _load_checkpoint(checkpoint, save_pipeline=True)

            self.assertIs(result, pipe)
            from_single_file.assert_called_once()
            pipe.save_pretrained.assert_called_once()
            self.assertTrue(cache.is_dir())

    def test_i2i_zero_strength_cli_fits_and_saves_batch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.png"
            Image.new("RGB", (64, 64), "red").save(source)
            with patch("sys.argv", [
                "sdxl_i2i", "--prompt", "apple", "--init-image", str(source),
                "--strength", "0", "--width", "40", "--height", "32",
                "--batch-size", "2", "--output", str(root / "edit.png"),
            ]):
                sdxl_i2i()
            for i in (1, 2):
                with Image.open(root / f"edit-{i}.png") as image:
                    self.assertEqual(image.size, (40, 32))
                    self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))

    @patch("sd_core.core.pipeline.upscale")
    @patch("sd_core.sdxl.loader.load_i2i_pipeline")
    @patch("sd_core.sdxl.tasks._prepare", return_value=(False, False))
    @patch("torch.Generator")
    def test_i2i_preserves_preset_and_runs_at_least_one_step(self, generator, prepare, load, upscale):
        pipeline = SdxlPipeline.from_preset(
            "sdxl_juggernaut", strength="0.6", negative_prompt="blur"
        )
        source = Image.new("RGB", (64, 64))
        pipeline.execute(SdxlI2IRequest(
            prompt="apple", init_image=source, steps=49, strength=0.001,
            negative_prompt="", width=40, height=32, upscale=2,
        ))
        args = load.return_value.call_args.kwargs
        self.assertEqual(int(args["strength"] * args["num_inference_steps"]), 1)
        self.assertEqual(args["image"].size, (40, 32))
        self.assertEqual(args["negative_prompt"], "")
        upscale.assert_called_once()
        pipeline.i2i("pear", source)
        args = load.return_value.call_args.kwargs
        self.assertEqual(args["strength"], 0.6)
        self.assertEqual(args["negative_prompt"], "blur")

    @patch("sd_core.sdxl.pipeline.SdxlT2I")
    def test_request_overrides_do_not_change_preset(self, task):
        pipeline = SdxlPipeline.from_preset("sdxl_juggernaut", negative_prompt="blur")
        pipeline.t2i("apple", negative_prompt="", width=520, seed=0, batch_size=2)
        context = task.return_value.run.call_args.args[0]
        self.assertEqual((context.seed, context.settings.width, context.settings.batch_size), (0, 520, 2))
        self.assertEqual(task.call_args.args[0].negative_prompt, "")
        pipeline.t2i("pear")
        self.assertEqual(task.call_args.args[0].negative_prompt, "blur")

    def test_rejects_incompatible_settings_and_requests(self):
        with self.assertRaises(ValidationError):
            SdxlPipeline.from_preset("flux_fp8")
        with self.assertRaises(ValidationError):
            SdxlPipeline.from_preset("sdxl_juggernaut", scheduler="unknown")
        with self.assertRaises(ValidationError):
            TextToImageRequest(prompt="apple", width=520)
        pipeline = SdxlPipeline.from_preset("sdxl_juggernaut")
        with self.assertRaises(ValidationError):
            pipeline.t2i("apple", width=521)
        with self.assertRaises(ValidationError):
            pipeline.i2i("apple", "missing.png", strength=1.1)
        with self.assertRaises(ValidationError):
            SdxlI2IRequest(prompt="apple", init_image=["a.png", "b.png"])
        with self.assertRaises(TypeError):
            pipeline.execute(ImageToImageRequest(prompt="apple", init_image="apple.png"))

    @patch("sd_core.sdxl.pipeline.SdxlT2I")
    def test_cli_passes_sdxl_options(self, task):
        task.return_value.run.return_value = []
        with patch("sys.argv", [
            "sdxl_t2i", "--prompt", "apple", "--negative-prompt", "blur",
            "--scheduler", "euler", "--prediction-type", "v_prediction",
        ]):
            sdxl_t2i()
        settings = task.return_value.run.call_args.args[0].settings
        self.assertEqual((settings.scheduler, settings.prediction_type), ("euler", "v_prediction"))
        self.assertEqual(task.call_args.args[0].negative_prompt, "blur")

    @patch("compel.CompelForSDXL")
    @patch("sd_core.sdxl.loader.load_pipeline")
    @patch("sd_core.sdxl.loader.needs_cpu_vae", return_value=False)
    @patch("torch.Generator")
    @patch("torch.cuda.is_available", return_value=True)
    def test_compel_default_and_opt_out(self, available, generator, cpu_vae, load, compel):
        pipeline = SdxlPipeline.from_preset("sdxl_juggernaut")
        pipe = load.return_value
        with patch.dict(os.environ):
            os.environ.pop("SD_SDXL_COMPEL", None)
            pipeline.t2i("a (red)++ apple", negative_prompt="blur+")
            compel.return_value.assert_called_once_with("a (red)++ apple", negative_prompt="blur+")
            result = compel.return_value.return_value
            args = pipe.call_args.kwargs
            self.assertNotIn("prompt", args)
            self.assertNotIn("negative_prompt", args)
            self.assertIs(args["prompt_embeds"], result.embeds)
            self.assertIs(args["pooled_prompt_embeds"], result.pooled_embeds)
            self.assertIs(args["negative_prompt_embeds"], result.negative_embeds)
            self.assertIs(args["negative_pooled_prompt_embeds"], result.negative_pooled_embeds)
            os.environ["SD_SDXL_COMPEL"] = "0"
            pipeline.t2i("apple", negative_prompt="blur")
            compel.assert_called_once()
            self.assertEqual(pipe.call_args.kwargs["prompt"], "apple")
            self.assertEqual(pipe.call_args.kwargs["negative_prompt"], "blur")
            self.assertNotIn("prompt_embeds", pipe.call_args.kwargs)
            os.environ["SD_SDXL_COMPEL"] = "invalid"
            with self.assertRaisesRegex(ValueError, "SD_SDXL_COMPEL"):
                pipeline.t2i("apple")
            self.assertEqual(load.call_count, 2)

    @patch.dict(os.environ, SD_SDXL_COMPEL="0")
    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.Generator")
    @patch("sd_core.sdxl.loader.needs_cpu_vae", return_value=True)
    @patch("sd_core.sdxl.loader.resolve_model_path")
    @patch("sd_core.sdxl.loader._load_checkpoint")
    def test_scheduler_and_cpu_decode(self, load, *_):
        pipe = Mock()
        load.return_value = pipe
        pipe.to.return_value = pipe
        pipe.scheduler = EulerDiscreteScheduler()
        pipe.vae_scale_factor = 8
        pipe.vae.config.scaling_factor = 0.5
        pipe.return_value.images = torch.ones(2, dtype=torch.float16)
        pipe.vae.decode.return_value = (torch.zeros(2),)
        SdxlPipeline.from_preset("sdxl_juggernaut").t2i("apple", batch_size=2)
        self.assertIsInstance(pipe.scheduler, DPMSolverMultistepScheduler)
        self.assertTrue(pipe.scheduler.config.use_karras_sigmas)
        self.assertEqual(pipe.call_args.kwargs["num_images_per_prompt"], 2)
        self.assertEqual(pipe.call_args.kwargs["output_type"], "latent")
        torch.testing.assert_close(pipe.vae.decode.call_args.args[0], torch.full((2,), 2.0))

        pipe.scheduler = EulerDiscreteScheduler()
        SdxlPipeline.from_preset(
            "sdxl_juggernaut", scheduler="euler", prediction_type="v_prediction"
        ).t2i("pear")
        self.assertIsInstance(pipe.scheduler, EulerDiscreteScheduler)
        self.assertEqual(pipe.scheduler.config.prediction_type, "v_prediction")
        self.assertEqual(pipe.scheduler.config.timestep_spacing, "trailing")
        self.assertTrue(pipe.scheduler.config.rescale_betas_zero_snr)
