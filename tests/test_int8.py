import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image
from safetensors.torch import save_file

from sd_core import MossPipeline, Qwen21Pipeline
from sd_core.core.int8 import Int8Linear, load_int8
from sd_core.moss.loader import _encoder_keys as moss_keys, _transformer_keys
from sd_core.moss.pipeline import _moss_edit
from sd_core.moss.pipeline_moss_image import MOSSImageScheduler, _sampler
from sd_core.qwen21.loader import _comfy_vae, _encoder_keys as qwen_keys
from sd_core.qwen21.loader import _transformer_keys as qwen_transformer_keys
from sd_models import MossSettings


PATHS = dict(model_path="dit", encoder_path="encoder", components_path="components")


class Int8Tests(unittest.TestCase):
    def test_selective_offload_cache_is_local_and_resident_only(self):
        from sd_core.moss.loader import load_pipeline

        settings = MossSettings(family="moss", model="moss_int8", llm_offload=False, **PATHS)
        remote = settings.model_copy(update={"llm_offload": True})
        with (
            patch("sd_core.moss.loader.resolve_model_path", side_effect=lambda p: p),
            patch("sd_core.moss.loader.cached_model", side_effect=lambda family, key, load: key),
            patch("sd_core.moss.loader.moss_full_residency", return_value=True) as resident,
            patch("sd_core.moss.loader.moss_encoder_cpu_offload", return_value=False) as selective,
        ):
            local_key, remote_key = load_pipeline(settings), load_pipeline(remote)
            selective.return_value = True
            self.assertNotEqual(local_key, load_pipeline(settings))
            self.assertEqual(remote_key, load_pipeline(remote))
            resident.return_value = False
            cpu_key = load_pipeline(settings)
            selective.return_value = False
            self.assertEqual(cpu_key, load_pipeline(settings))

    def test_selective_offload_releases_encoder_on_cfg_error(self):
        from sd_core.moss.pipeline_moss_image import MOSSImagePipeline

        pipe = SimpleNamespace(
            transformer=SimpleNamespace(layers=[None] * 24),
            text_encoder=Mock(), offload_encoder=True, _execution_device=torch.device("cuda"),
            encode_prompt=Mock(side_effect=[(torch.ones(1, 2, 3), None), ValueError("negative")]),
        )
        with patch("torch.cuda.empty_cache"), self.assertRaisesRegex(ValueError, "negative"):
            MOSSImagePipeline.__call__(pipe, prompt="test")
        self.assertEqual([c.args[0] for c in pipe.text_encoder.to.call_args_list],
                         [torch.device("cuda"), "cpu"])

    def test_moss_llm_selection(self):
        from sd_core.moss.loader import load_pipeline

        settings = MossSettings(family="moss", model="moss_int8", **PATHS)
        with (
            patch("sd_core.moss.loader.resolve_model_path", side_effect=lambda p: p) as resolve,
            patch("sd_core.moss.loader.cached_model", side_effect=lambda family, key, load: key),
            patch("sd_core.moss.loader.moss_llm_offload", return_value=True) as runtime,
        ):
            remote = load_pipeline(settings)
            self.assertNotIn((Path("encoder"),), [c.args for c in resolve.call_args_list])
            local = load_pipeline(settings.model_copy(update={"llm_offload": False}))
            self.assertNotEqual(remote, local)
            runtime.return_value = False
            self.assertEqual(local, load_pipeline(settings))
            self.assertEqual(remote, load_pipeline(settings.model_copy(update={"llm_offload": True})))
            with self.assertRaisesRegex(ValueError, "encoder_path"):
                load_pipeline(settings.model_copy(update={"encoder_path": None}))

    def test_moss_llm_states_and_padding(self):
        from sd_core.moss.pipeline_moss_image import MOSSImagePipeline

        tokenizer = Mock(side_effect=[
            SimpleNamespace(input_ids=torch.tensor([[7, 8]])),
            SimpleNamespace(input_ids=torch.tensor([[9]])),
        ])
        pipe = SimpleNamespace(tokenizer=tokenizer, text_encoder=None, llm_model="encoder",
                               transformer=SimpleNamespace(config=SimpleNamespace(text_dim=3)),
                               _execution_device="cpu")
        with patch("sd_core.moss.pipeline_moss_image._llm_states",
                   side_effect=[torch.ones(2, 3), torch.ones(1, 3)]) as encode:
            states, mask = MOSSImagePipeline.encode_prompt(pipe, ["test", ""])
        encode.assert_awaited_with("encoder", [9])
        self.assertEqual(states.shape, (2, 2, 3))
        self.assertEqual(mask.tolist(), [[True, True], [True, False]])
        self.assertEqual(states[1, 1].sum(), 0)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires ROCm")
    @torch.inference_mode()
    def test_moss_triton_block(self):
        from sd_core.moss.pipeline_moss_image import _Block

        rng = torch.Generator().manual_seed(42)
        block = _Block(3072, 8192, 24).bfloat16().cuda()
        inputs = [
            torch.randn(shape, generator=rng, dtype=torch.bfloat16).cuda()
            for shape in [(1, 37, 3072), (1, 37, 128), (1, 6, 3072)]
        ]
        reference = block(*inputs)
        actual = block(*inputs, use_triton=True)
        self.assertEqual(actual.shape, reference.shape)
        self.assertEqual(actual.dtype, reference.dtype)
        self.assertLess((actual.float() - reference.float()).norm() / reference.float().norm(), 0.002)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires ROCm")
    def test_native_int8_matches_bf16_reference(self):
        import comfy_kitchen as ck

        if not ck.registry.is_available("hip"):
            self.skipTest("requires comfy-kitchen HIP backend")
        rng = torch.Generator().manual_seed(42)
        x = torch.randn(2, 37, 512, generator=rng, dtype=torch.bfloat16).cuda()
        for rotation, rows in ((0, 1), (256, 256)):
            with self.subTest(rotation=rotation):
                base = torch.nn.Linear(512, 256, dtype=torch.bfloat16)
                scale = torch.rand(rows, 1, generator=rng) * 0.005
                with patch.dict("os.environ", SD_NATIVE_INT8="0"):
                    reference = Int8Linear(base, scale).cuda()
                with patch.dict("os.environ", SD_NATIVE_INT8="1"):
                    native = Int8Linear(base, scale).cuda()
                reference.rotation = native.rotation = rotation
                native.qweight.copy_(torch.randint(-127, 128, (256, 512), generator=rng))
                reference.load_state_dict(native.state_dict())
                with torch.inference_mode(), patch.object(ck, "int8_linear", wraps=ck.int8_linear) as kernel:
                    expected = reference(x)
                    kernel.assert_not_called()
                    actual = native(x)
                    kernel.assert_called_once()
                self.assertEqual(actual.shape, (2, 37, 256))
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertLess((actual.float() - expected.float()).norm() / expected.float().norm(), 0.02)

    def test_qwen_fused_gate_up(self):
        model = torch.nn.Module()
        model.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
        mlp = model.transformer_blocks[0].img_mlp = torch.nn.Module()
        mlp.gate_layer = torch.nn.Linear(256, 2, bias=False)
        mlp.proj = torch.nn.Linear(256, 2, bias=False)
        prefix = "transformer_blocks.0.img_mlp.gate_up."
        weights = torch.arange(4, dtype=torch.int8).reshape(4, 1).expand(4, 256)
        scales = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1)
        state = {
            prefix + "weight": weights,
            prefix + "weight_scale": scales,
            prefix + "comfy_quant": torch.tensor(list(
                b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
            ), dtype=torch.uint8),
        }
        with patch("sd_core.core.int8.load_file", return_value=state):
            load_int8(model, Path("transformer"), remap=qwen_transformer_keys)
        for i, layer in enumerate((mlp.gate_layer, mlp.proj)):
            self.assertEqual(layer.rotation, 256)
            torch.testing.assert_close(layer.qweight, weights.chunk(2)[i])
            torch.testing.assert_close(layer.scale, scales.chunk(2)[i])

    def test_moss_comfy_fused_projections(self):
        name = "model.diffusion_model.layers.0.proj.qkv"
        quant = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
        weights = torch.arange(6, dtype=torch.int8).reshape(6, 1).expand(6, 256).contiguous()
        scales = torch.arange(1, 7, dtype=torch.float32).reshape(6, 1)
        bands = torch.ones(2)
        for header in (True, False):
            with self.subTest(header=header), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.safetensors"
                state = {name + ".weight": weights, name + ".weight_scale": scales}
                metadata = {}
                if header:
                    metadata["_quantization_metadata"] = json.dumps({"layers": {name: quant}})
                else:
                    state[name + ".comfy_quant"] = torch.tensor(
                        list(json.dumps(quant).encode()), dtype=torch.uint8
                    )
                    state["model.diffusion_model.layers.0.comfy_attention.config"] = torch.zeros(1)
                save_file(state, path, metadata=metadata)
                model = torch.nn.Module()
                model.rope = torch.nn.Module()
                model.rope.register_buffer("bands", bands)
                model.layers = torch.nn.ModuleList([torch.nn.Module()])
                model.layers[0].proj = torch.nn.ModuleDict({
                    p: torch.nn.Linear(256, 2, bias=False) for p in "qkv"
                })
                load_int8(model, path, remap=lambda raw: _transformer_keys(raw, path, bands))
                for i, layer in enumerate(model.layers[0].proj.values()):
                    self.assertEqual(layer.rotation, 256)
                    torch.testing.assert_close(layer.qweight, weights.chunk(3)[i])
                    torch.testing.assert_close(layer.scale, scales.chunk(3)[i])
                model.layers[0].proj = torch.nn.ModuleDict({
                    p: torch.nn.Linear(256, 2, bias=False) for p in "qkv"
                })
                load_int8(model, path, remap=lambda raw: _transformer_keys(raw, path, bands, packed_model=model))
                packed = model.layers[0].proj["qkv"]
                self.assertEqual(packed.rotation, 256)
                torch.testing.assert_close(packed.qweight, weights)
                torch.testing.assert_close(packed.scale, scales)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires ROCm")
    def test_moss_packed_attention(self):
        from sd_core.moss.pipeline_moss_image import _attention

        packed = torch.randn(1, 113, 3 * 3072, device="cuda", dtype=torch.bfloat16)
        q, k, v = packed.chunk(3, -1)
        rope = torch.randn(1, 113, 128, device="cuda", dtype=torch.bfloat16)
        q, k = q.contiguous(), k.contiguous()
        expected = _attention(q, k, v.contiguous(), rope, 24)
        actual = _attention(q, k, v, rope, 24, use_triton=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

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

    def test_moss_sampler_preserves_grid_and_resets_history(self):
        schedule = MOSSImageScheduler()
        def run(name):
            schedule.set_timesteps(12)
            solver = _sampler(schedule, name)
            torch.testing.assert_close(solver.sigmas, schedule.sigmas)
            torch.testing.assert_close(solver.timesteps, schedule.timesteps)
            x = torch.ones(1, 1, 2, 2)
            for t in schedule.timesteps:
                x = solver.step(x * 0.5, t, x, return_dict=False)[0]
                self.assertTrue(torch.isfinite(x).all())
            return x

        eager = run("euler")
        dpm = run("dpmpp_2m")
        self.assertFalse(torch.allclose(eager, dpm))
        torch.testing.assert_close(run("dpmpp_2m"), dpm)
        torch.testing.assert_close(run("euler"), eager)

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
        solver = _sampler(edit.scheduler, "dpmpp_2m")
        torch.testing.assert_close(solver.sigmas, pipe.scheduler.sigmas[2:])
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
