import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sd_core.core import runtime


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "runtime.ini"
        self.enterContext(patch.object(runtime, "DEFAULT_RUNTIME", self.config))
        self.enterContext(patch.object(runtime, "_initialized", False))
        self.enterContext(patch("torch.version.hip", "7.2"))
        self.enterContext(patch("torch.cuda.is_available", return_value=True))
        self.tunable = self.enterContext(patch("torch.cuda.tunable"))
        self.tunable.is_enabled.return_value = True
        self.tunable.tuning_is_enabled.return_value = False
        self.results = self.root / "sd/results0.csv"
        self.tunable.get_filename.return_value = str(self.results)
        self.config.write_text(
            "[rocm]\ntunableop = true\ntunableop_path = ~/sd/results.csv\n"
            "tunableop_tuning = false\n"
        )

    def test_llm_offload_is_opt_in_and_environment_wins(self):
        with patch.dict(os.environ):
            os.environ.pop("SD_MOSS_LLM_OFFLOAD", None)
            self.assertFalse(runtime.moss_llm_offload())
            self.config.write_text("[env]\nSD_MOSS_LLM_OFFLOAD = true\n")
            self.assertTrue(runtime.moss_llm_offload())
            os.environ["SD_MOSS_LLM_OFFLOAD"] = "0"
            self.assertFalse(runtime.moss_llm_offload())

    def test_moss_residency_is_opt_in_and_environment_wins(self):
        with patch.dict(os.environ):
            os.environ.pop("SD_MOSS_FULL_RESIDENCY", None)
            self.assertFalse(runtime.moss_full_residency())
            self.config.write_text("[env]\nSD_MOSS_FULL_RESIDENCY = true\n")
            runtime.initialize_runtime()
            self.assertFalse(self.tunable.mock_calls)
            self.assertTrue(runtime.moss_full_residency())
            os.environ["SD_MOSS_FULL_RESIDENCY"] = "0"
            self.assertFalse(runtime.moss_full_residency())
            os.environ["SD_MOSS_FULL_RESIDENCY"] = "invalid"
            with self.assertRaises(ValueError):
                runtime.moss_full_residency()

    def test_profile_switch_is_read_per_request(self):
        with patch.dict(os.environ), patch.object(runtime, "GPUProfile") as profile:
            os.environ.pop("SD_GPU_PROFILE", None)
            self.config.write_text("[env]\nSD_GPU_PROFILE = true\n")
            runtime.profile_generation("moss")
            profile.assert_called_once()
            os.environ["SD_GPU_PROFILE"] = "0"
            with runtime.profile_generation("moss"):
                profile.assert_called_once()

    def test_read_only_requires_cache_and_loads_once(self):
        with patch.dict("os.environ", HOME=str(self.root)):
            with self.assertRaises(FileNotFoundError):
                runtime.initialize_runtime()
            self.results.parent.mkdir()
            self.results.touch()
            runtime.initialize_runtime()
            runtime.initialize_runtime()
        self.tunable.set_filename.assert_called_with(
            str(self.root / "sd/results.csv"), insert_device_ordinal=True
        )
        self.tunable.read_file.assert_called_once_with()
        self.tunable.write_file_on_exit.assert_called_with(False)

    def test_tuning_can_create_a_new_cache_directory(self):
        self.config.write_text(self.config.read_text().replace("false", "true"))
        self.tunable.tuning_is_enabled.return_value = True
        runtime.initialize_runtime()
        self.assertTrue(self.results.parent.is_dir())
        self.tunable.read_file.assert_not_called()
        self.tunable.write_file_on_exit.assert_called_with(True)

    def test_rejected_results_do_not_enable_writes(self):
        self.results.parent.mkdir()
        self.results.touch()
        self.tunable.read_file.return_value = False
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            runtime.initialize_runtime()
        self.tunable.write_file_on_exit.assert_called_with(False)

    def test_cuda_does_not_change_tunableop(self):
        with patch("torch.version.hip", None):
            runtime.initialize_runtime()
        self.assertFalse(self.tunable.mock_calls)
