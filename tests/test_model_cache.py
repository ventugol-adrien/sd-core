import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sd_models import SdxlSettings
from sd_core.core.model_cache import (
    activate_family,
    cached_model,
    clear_model_cache,
)


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        clear_model_cache()
        self.addCleanup(clear_model_cache)

    def test_reuses_same_component_and_replaces_changed_configuration(self):
        first = object()
        second = object()
        load = self.enterContext(patch(
            "sd_core.core.model_cache.gc.collect", return_value=0
        ))
        self.assertIs(cached_model("sdxl", ("pipeline", "one"), lambda: first), first)
        self.assertIs(cached_model("sdxl", ("pipeline", "one"), lambda: second), first)
        self.assertIs(cached_model("sdxl", ("pipeline", "two"), lambda: second), second)
        self.assertEqual(load.call_count, 2)

    def test_switching_families_releases_previous_entries(self):
        first = object()
        second = object()
        self.assertIs(cached_model("flux", ("pipeline",), lambda: first), first)
        activate_family("sdxl")
        self.assertIs(cached_model("flux", ("pipeline",), lambda: second), second)

    def test_sdxl_reuses_loaded_checkpoint(self):
        from sd_core.sdxl import loader

        settings = SdxlSettings(
            family="sdxl", model="juggernaut", model_path=Path("model.safetensors"),
            steps=2, cfg=1, batch_size=1, width=64, height=64,
        )
        pipeline = Mock()
        pipeline.scheduler.config = {}
        pipeline.vae_scale_factor = 8
        pipeline.to.return_value = pipeline
        scheduler = Mock()
        scheduler.config = {}
        with (
            patch.object(loader, "resolve_model_path", return_value=settings.model_path),
            patch.object(loader, "_load_checkpoint", return_value=pipeline) as load,
            patch.object(loader.DPMSolverMultistepScheduler, "from_config", return_value=scheduler),
        ):
            loader.load_pipeline(settings)
            loader.load_pipeline(settings)
        load.assert_called_once_with(settings.model_path, False)
