import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image
from pydantic import ValidationError
from sd_core import Pipeline
from sd_core.cli import flux_fp8_i2i, flux_fp8_t2i
from sd_core.core.utils import resolve_model_path
from sd_models import ImageToImageRequest, TextToImageRequest


class FluxPresetTests(unittest.TestCase):
    def test_failed_inference_releases_state_and_next_request_runs(self):
        from weakref import ref

        pipeline = Pipeline.from_preset("flux_fp8")
        failed = []

        def load(*args, **kwargs):
            if failed:
                return pipe
            failing_pipe = Mock(side_effect=RuntimeError("denoising failed"))
            failed.append(ref(failing_pipe))
            return failing_pipe

        pipe = Mock()
        pipe.return_value.images = [Image.new("RGB", (32, 32))]
        with (
            patch("sd_core.flux.klein_pipeline.resolve_model_path", side_effect=lambda path: path),
            patch("torch.cuda.is_available", return_value=True),
            patch("sd_core.flux.loader.encode_prompt", return_value=Mock()),
            patch("sd_core.flux.loader.load_pipeline", side_effect=load),
        ):
            with self.assertRaisesRegex(RuntimeError, "denoising failed"):
                pipeline.run("first")
            import gc
            gc.collect()
            self.assertIsNone(failed[0]())
            self.assertEqual(pipeline.run("second", seed=17), pipe.return_value.images)
            self.assertEqual(pipe.call_args.kwargs["generator"].initial_seed(), 17)

    @patch("sd_core.flux.klein_pipeline.run_t2i")
    @patch("sd_core.flux.klein_pipeline.run_i2i")
    def test_only_image_task_supplies_fitted_references(self, edit, create):
        pipeline = Pipeline.from_preset("flux_fp8")
        source = Image.new("L", (128, 96))
        pipeline.i2i("edit", init_image=source, width=64, height=48)
        pipeline.t2i("create")
        edit.assert_called_once()
        create.assert_called_once()
        self.assertEqual(edit.call_args.args[1], "edit")
        self.assertEqual(edit.call_args.args[2][0].size, (64, 48))
        self.assertEqual(edit.call_args.args[2][0].mode, "RGB")
        self.assertEqual(create.call_args.args[1:], ("create",))

    def test_zero_strength_returns_fitted_copies_without_loading_weights(self):
        source = Image.new("L", (100, 80), 97)
        pipeline = Pipeline.from_preset("flux_fp8")
        images = pipeline.execute(ImageToImageRequest(
            prompt="test", init_image=source, strength=0, width=64, height=48, batch_size=2
        ))
        self.assertEqual(len(images), 2)
        self.assertIsNot(images[0], images[1])
        self.assertEqual(images[0].size, (64, 48))
        self.assertEqual(images[0].getpixel((0, 0)), (97, 97, 97))

    @patch("sd_core.flux.pipeline.FluxI2I")
    def test_references_are_not_batch_items(self, generate):
        pipeline = Pipeline.from_preset("flux_fp8")
        pipeline.run("edit", init_image=["first.png", "second.png"], strength=0.2)
        settings = generate.return_value.run.call_args.args[0].settings
        sources = generate.call_args.args[0].sources
        self.assertEqual(sources, (Path("first.png"), Path("second.png")))
        self.assertEqual((settings.strength, settings.batch_size), (0.2, 1))
        for options in ({"init_image": []}, {"strength": 0.5},
                        {"init_image": "first.png", "strength": 1.1}):
            with self.subTest(options=options), self.assertRaises(ValidationError):
                pipeline.run("edit", **options)
        generate.assert_called_once()

    def test_partial_denoise_uses_shifted_noise_and_linear_tail(self):
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler
        from sd_core.flux.tasks import partial_denoise

        scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        canvas = torch.ones(2, 4, 8, 8)
        result, tail = partial_denoise(
            scheduler, canvas, 0.5, 4, torch.Generator().manual_seed(12)
        )
        self.assertEqual(tail, [0.5, 0.25])
        sigma = scheduler.sigmas[2]
        noise = torch.randn(canvas.shape, generator=torch.Generator().manual_seed(12))
        torch.testing.assert_close(result, (1 - sigma) * canvas + sigma * noise)
        self.assertFalse(torch.equal(result[0], result[1]))

    def test_model_path_priority_and_missing_file(self):
        with TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            root_file = Path(directory) / "model.safetensors"
            relative = root_file.relative_to("/")
            paths = [home / ".local/share" / relative, home / relative, root_file]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with patch.object(Path, "home", return_value=home):
                self.assertEqual(resolve_model_path(root_file), root_file)
                for path in paths:
                    self.assertEqual(resolve_model_path(relative), path)
                    path.unlink()
                with self.assertRaises(FileNotFoundError) as error:
                    resolve_model_path(relative)
                for path in paths:
                    self.assertIn(str(path), str(error.exception))

    @patch("sd_core.flux.klein_pipeline.run_t2i")
    def test_cli_uses_preset_and_saves_each_image(self, generate):
        generate.return_value = [Image.new("RGB", (1, 1), c) for c in ("red", "blue")]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "sample.png"
            argv = [
                "flux_fp8_t2i", "--prompt", "apple", "--seed", "0", "--output", str(output),
                "--batch-size", "2", "--no-vae-tiling",
            ]
            with patch("sys.argv", argv):
                flux_fp8_t2i()
            context, prompt = generate.call_args.args
            settings = context.settings
            self.assertEqual((prompt, context.seed), ("apple", 0))
            self.assertEqual((settings.steps, settings.batch_size), (8, 2))
            self.assertFalse(settings.vae_tiling)
            for index, expected in enumerate(generate.return_value, start=1):
                with Image.open(output.with_stem(f"sample-{index}")) as image:
                    self.assertEqual(image.tobytes(), expected.tobytes())

    @patch("sd_core.flux.klein_pipeline.run_t2i")
    def test_overrides_are_per_request(self, generate):
        pipeline = Pipeline.from_preset("flux_fp8")
        pipeline.execute(TextToImageRequest(prompt="first", seed=0, cfg=0, steps=2))
        pipeline.run("second", seed=42)
        first, second = generate.call_args_list
        self.assertEqual((first.args[1], first.args[0].seed), ("first", 0))
        self.assertEqual((first.args[0].settings.cfg, first.args[0].settings.steps), (0, 2))
        self.assertEqual((second.args[0].settings.cfg, second.args[0].settings.steps), (4, 8))

    @patch("sd_core.flux.klein_pipeline.run_t2i")
    def test_invalid_requests_fail_before_loading_models(self, generate):
        pipeline = Pipeline.from_preset("flux_fp8")
        for options in ({"width": 255}, {"steps": 0}, {"model": "other"}):
            with self.subTest(options=options), self.assertRaises(ValidationError):
                pipeline.run("test", **options)
        generate.assert_not_called()

    @patch("sys.stderr")
    def test_cli_rejects_wrong_operation_arguments(self, _stderr):
        for command, extra in (
            (flux_fp8_i2i, []),
            (flux_fp8_t2i, ["--init-image", "input.png"]),
            (flux_fp8_t2i, ["--strength", "0.5"]),
        ):
            with self.subTest(command=command, extra=extra), patch(
                "sys.argv", [command.__name__, "--prompt", "test", *extra]
            ), self.assertRaises(SystemExit) as error:
                command()
            self.assertEqual(error.exception.code, 2)

    def test_missing_preset_does_not_fall_back(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            Pipeline.from_preset("unknown")
