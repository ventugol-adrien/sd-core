import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image
from safetensors.torch import save_file

from sd_core import MossPipeline, Qwen21Pipeline
from sd_core.core.int8 import load_int8
from sd_core.moss.loader import _encoder_keys as moss_keys
from sd_core.moss.pipeline import _moss_edit
from sd_core.moss.pipeline_moss_image import MOSSImageScheduler
from sd_core.qwen21.loader import _comfy_vae, _encoder_keys as qwen_keys
from sd_models import MossSettings


PATHS = dict(model_path="dit", encoder_path="encoder", components_path="components")


class Int8Tests(unittest.TestCase):
    def test_qwen_convrot_embedding_and_projection(self):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        language = model.model.language_model = torch.nn.Module()
        language.embed_tokens = torch.nn.Embedding(2, 256)
        language.layers = torch.nn.Sequential(torch.nn.Linear(256, 2, bias=False))
        state = {}
        for name in ("model.embed_tokens", "model.layers.0"):
            state[name + ".weight"] = torch.eye(2, 256, dtype=torch.int8)
            state[name + ".weight_scale"] = torch.tensor([[2.], [3.]])
            state[name + ".comfy_quant"] = torch.tensor(list(
                b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
            ), dtype=torch.uint8)
        with patch("sd_core.core.int8.load_file", return_value=state):
            load_int8(model, Path("encoder"), remap=qwen_keys)
        rows = language.embed_tokens(torch.tensor([[1, 0]]))
        self.assertEqual(rows[0, 0, 0].item(), 3 / 16)
        self.assertEqual(language.layers(rows).tolist(), [[[0, 9], [4, 0]]])

    def test_moss_encoder_without_lm_head(self):
        model = torch.nn.Module()
        model.language_model = torch.nn.Module()
        model.language_model.embed_tokens = torch.nn.Embedding(2, 2)
        model.language_model.layers = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
        state = {
            "model.language_model.embed_tokens.weight": torch.eye(2),
            "model.language_model.layers.0.weight": torch.eye(2, dtype=torch.int8),
            "model.language_model.layers.0.weight_scale": torch.ones(2, 1),
            "lm_head.weight": torch.ones(2, 2),
        }
        with patch("sd_core.core.int8.load_file", return_value=state):
            load_int8(model, Path("encoder"), remap=moss_keys)
        self.assertEqual(model.language_model.layers(torch.eye(2)).tolist(), torch.eye(2).tolist())

    def test_comfy_vae_spatial_convolution(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Module()
        model.encoder.conv_in = torch.nn.Conv2d(4, 2, 3, bias=False)
        weights = torch.randn(2, 4, 1, 3, 3, dtype=torch.bfloat16)
        with (
            patch("diffusers.AutoencoderKLQwenImage21.load_config", return_value={}),
            patch("diffusers.AutoencoderKLQwenImage21.from_config", return_value=model),
            patch("safetensors.torch.load_file", return_value={"encoder.conv1.weight": weights}),
        ):
            vae = _comfy_vae(Path("vae"), Path("checkpoint"))
        torch.testing.assert_close(vae.encoder.conv_in.weight, weights.squeeze(2))

    def test_linear_scales_and_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False, device="meta"))
            weights = {"0.weight": torch.tensor([[2, 4], [-1, 3]], dtype=torch.int8)}
            save_file(weights, path)
            with self.assertRaisesRegex(ValueError, "scale"):
                load_int8(model, path)
            save_file(weights | {"0.weight_scale": torch.tensor([0.5, 2.0])}, path)
            load_int8(model, path)
            self.assertEqual(model[0].qweight.dtype, torch.int8)
            self.assertEqual(model(torch.ones(1, 2)).tolist(), [[3.0, 4.0]])

    def test_moss_partial_denoising(self):
        settings = MossSettings(family="moss", model="moss_int8", steps=4,
                                strength=0.5, batch_size=2, **PATHS)
        vae = Mock(dtype=torch.float32)
        vae.encode.return_value.latent_dist.mode.return_value = torch.arange(4.).reshape(1, 1, 2, 2)
        vae.bn.running_mean = torch.ones(4)
        vae.bn.running_var = torch.full((4,), 4.)
        vae.config.batch_norm_eps = 0
        pipe = SimpleNamespace(
            scheduler=MOSSImageScheduler(shift=5), vae=vae,
            _execution_device="cpu", image_processor=Mock(),
        )
        pipe.scheduler.set_timesteps(4)
        edit, latents = _moss_edit(pipe, Image.new("RGB", (16, 16)), settings,
                                   torch.Generator().manual_seed(42))
        edit.scheduler.set_timesteps(4, device="cpu")
        torch.testing.assert_close(edit.scheduler.timesteps, pipe.scheduler.timesteps[2:])
        noise = torch.randn((2, 4, 1, 1), generator=torch.Generator().manual_seed(42))
        clean = (torch.arange(4.).reshape(1, 4, 1, 1) - 1) / 2
        torch.testing.assert_close(latents, torch.lerp(clean, noise, pipe.scheduler.sigmas[2]))

    def test_moss_zero_strength_and_single_input(self):
        pipeline = MossPipeline(dict(family="moss", model="moss_int8", **PATHS))
        image = Image.new("RGB", (32, 32), "red")
        self.assertEqual(pipeline.i2i("apple", image, strength=0, width=32, height=32), [image])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            pipeline.i2i("apple", [image, image])

    @patch("sd_core.qwen21.pipeline.inference_scope")
    @patch("sd_core.qwen21.pipeline.load_pipeline")
    def test_qwen_edit_preserves_reference_order(self, load, scope):
        pipeline = Qwen21Pipeline(dict(family="qwen21", model="qwen21_int8", **PATHS))
        images = [Image.new("RGB", (32, 32), color) for color in ("blue", "red")]
        pipeline.i2i("combine", images, seed=17, cfg=2)
        args = load.return_value.call_args.kwargs
        self.assertEqual(args["image"], images)
        self.assertEqual(args["true_cfg_scale"], 2)
        self.assertEqual(args["generator"].initial_seed(), 17)
