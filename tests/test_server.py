import io
import unittest
import zipfile
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from sd_core.server import router


class ServerTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    @staticmethod
    def _upload(color: str = "red") -> tuple[str, tuple[str, io.BytesIO, str]]:
        content = io.BytesIO()
        Image.new("RGB", (8, 6), color).save(content, format="PNG")
        content.seek(0)
        return "init-image", ("reference.png", content, "image/png")

    def test_cpu_depth_does_not_evict_cached_gpu_model(self):
        with (
            patch("sd_core.server.activate_family") as activate,
            patch("sd_core.server.generate_depth_map", return_value=Image.new("L", (8, 6))) as depth,
        ):
            response = self.client.post(
                "/depth_map", data={"device": "cpu"}, files={"image": self._upload()[1]}
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(depth.call_args.kwargs["device"], "cpu")
            response = self.client.post(
                "/depth_map/cpu", data={"device": "gpu"}, files={"image": self._upload()[1]}
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(depth.call_args.kwargs["device"], "cpu")
            activate.assert_not_called()

    def test_int8_generation_and_edit_routes(self):
        for name, family in (("moss_int8", "MossPipeline"), ("qwen21_int8", "Qwen21Pipeline")):
            for mode in ("t2i", "i2i"):
                with self.subTest(name=name, mode=mode), patch(
                    f"sd_core.server.{family}.from_preset"
                ) as load:
                    generate = getattr(load.return_value, mode)
                    generate.return_value = [Image.new("RGB", (8, 6))]
                    data = {"prompt": "apple", "model-path": "dit.safetensors"}
                    if name == "moss_int8":
                        data["sampler"] = "dpmpp_2m"
                    if mode == "i2i" and name == "moss_int8":
                        data["strength"] = "0.4"
                    response = self.client.post(
                        f"/{name}_{mode}", data=data,
                        files=[self._upload()] if mode == "i2i" else None,
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(load.call_args.args[0], name)
                    self.assertEqual(load.call_args.kwargs["model_path"], "dit.safetensors")
                    if name == "moss_int8":
                        self.assertEqual(load.call_args.kwargs["sampler"], "dpmpp_2m")
                    if "strength" in data:
                        self.assertEqual(load.call_args.kwargs["strength"], "0.4")
                    if mode == "i2i":
                        self.assertEqual(generate.call_args.kwargs["init_image"][0].size, (8, 6))

    def test_unsupported_family_sampler_returns_validation_error(self):
        from sd_models import MossSettings

        with patch("sd_core.server.MossPipeline.from_preset") as load:
            load.side_effect = lambda preset, config, **options: MossSettings.model_validate({
                "family": "moss", "model": "moss_int8", "model_path": "dit",
                "encoder_path": "encoder", "components_path": "components", **options,
            })
            response = self.client.post("/moss_int8_t2i", data={"prompt": "apple", "sampler": "native"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"][0]["loc"], ["sampler"])

    def test_cleanup_releases_cached_models(self):
        with patch("sd_core.server.clear_model_cache") as clear:
            response = self.client.post("/cleanup")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "cleaned"})
        clear.assert_called_once_with()

    def test_flux_generation_uses_cli_fields_and_streams_image(self):
        pipeline = Mock()
        pipeline.t2i.return_value = [Image.new("RGB", (8, 6), "red")]
        with patch("sd_core.server.FluxPipeline.from_preset", return_value=pipeline) as load:
            response = self.client.post(
                "/flux_fp8_t2i",
                data={
                    "prompt": "red apple",
                    "seed": "42",
                    "width": "8",
                    "batch-size": "2",
                    "upscale": "4",
                    "output": "draft.png",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/png")
        with Image.open(io.BytesIO(response.content)) as result:
            self.assertEqual(result.size, (8, 6))
        self.assertIn("draft.png", response.headers["content-disposition"])
        load.assert_called_once()
        overrides = load.call_args.kwargs
        self.assertEqual(overrides["batch_size"], "2")
        self.assertEqual(overrides["width"], "8")
        self.assertEqual(overrides["upscale"], "4")
        pipeline.t2i.assert_called_once_with("red apple", seed=42)

    def test_image_to_image_accepts_repeated_uploads_and_streams_zip(self):
        pipeline = Mock()
        pipeline.i2i.return_value = [
            Image.new("RGB", (4, 4), "red"),
            Image.new("RGB", (4, 4), "blue"),
        ]
        files = [self._upload("red"), self._upload("blue")]
        with patch("sd_core.server.FluxPipeline.from_preset", return_value=pipeline):
            response = self.client.post(
                "/flux_fp8_i2i",
                data={"prompt": "combine", "strength": "0.5"},
                files=files,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(archive.namelist(), ["flux_fp8-1.png", "flux_fp8-2.png"])
        context = pipeline.i2i.call_args.kwargs
        self.assertEqual(context["seed"], -1)
        self.assertEqual(len(context["init_image"]), 2)

    def test_canny_route_accepts_multipart_options_and_streams_map(self):
        expected = Image.new("RGB", (8, 6), "black")
        with patch("sd_core.server.generate_canny_edges", return_value=expected) as generate:
            response = self.client.post(
                "/canny_edges",
                data={"low-threshold": "25", "high-threshold": "125"},
                files={"image": self._upload()[1]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/png")
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args[1:], (25, 125))

    def test_minimax_streams_mp4_and_applies_frames(self):
        pipeline = Mock()
        pipeline.t2v.return_value = [Image.new("RGB", (8, 6), "blue")]
        with (
            patch("sd_core.server.MiniMaxPipeline.from_preset", return_value=pipeline) as load,
            patch("sd_core.server.shutil.which", return_value="/usr/bin/ffmpeg"),
            patch(
                "sd_core.server._encode_video",
                side_effect=lambda frames, output: output.write_bytes(b"mp4"),
            ),
        ):
            response = self.client.post(
                "/minimax_fp8_t2v",
                data={"prompt": "lake", "frames": "141", "output": "lake.mp4"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "video/mp4")
        self.assertEqual(response.content, b"mp4")
        self.assertEqual(load.call_args.kwargs["frames"], "141")
        pipeline.t2v.assert_called_once_with("lake", seed=-1)

    def test_upscale_accepts_multiple_image_files_and_streams_zip(self):
        expected = [Image.new("RGB", (4, 4), "red"), Image.new("RGB", (4, 4), "blue")]
        files = [("images", self._upload()[1]), ("images", self._upload("blue")[1])]
        with patch("sd_core.server.upscale_images", return_value=expected) as upscale:
            response = self.client.post(
                "/upscale",
                data={"scale": "2", "output": "enlarged.png"},
                files=files,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(archive.namelist(), ["enlarged-1.png", "enlarged-2.png"])
        self.assertEqual(len(upscale.call_args.args[0]), 2)
        self.assertEqual(upscale.call_args.kwargs["scale"], 2)

    def test_sdxl_rejects_multiple_start_images(self):
        response = self.client.post(
            "/sdxl_i2i",
            data={"prompt": "edit"},
            files=[self._upload(), self._upload("blue")],
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("exactly one", response.json()["detail"])
