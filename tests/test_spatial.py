import io
import unittest
import weakref
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from pydantic import ValidationError

from sd_core import canny_edges, depth_map, pose_map
from sd_core.cli import canny_edges as canny_edges_cli
from sd_core.cli import depth_map as depth_map_cli
from sd_core.cli import pose_map as pose_map_cli
from sd_core.spatial.depth import _da3_depth_image, _load_depth_estimator
from sd_models import CannyRequest


class SpatialMapTests(unittest.TestCase):
    def test_cpu_estimator_is_released_after_success_and_failure(self):
        references = []

        class Estimator:
            def __init__(self):
                self.cycle = self
                references.append(weakref.ref(self))

            def __call__(self, image):
                if len(references) == 2:
                    raise RuntimeError("inference failed")
                return image

        image = Image.new("RGB", (32, 32))
        with patch("sd_core.spatial.depth._load_da3_estimator", lambda device: Estimator()):
            depth_map(image, device="cpu")
            self.assertIsNone(references[0]())
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                depth_map(image, device="cpu")
            self.assertIsNone(references[1]())

    def test_canny_edges_are_rgb_at_input_size(self):
        image = Image.new("RGB", (64, 48), "black")
        for x in range(16, 48):
            for y in range(12, 36):
                image.putpixel((x, y), (255, 255, 255))

        result = canny_edges(image)

        self.assertEqual(result.size, image.size)
        self.assertEqual(result.mode, "RGB")
        self.assertGreater(len(result.getcolors(maxcolors=1_000_000)), 1)

    def test_canny_thresholds_must_be_ordered(self):
        with self.assertRaisesRegex(ValidationError, "low_threshold"):
            CannyRequest(
                image=Image.new("RGB", (8, 8)),
                low_threshold=200,
                high_threshold=100,
            )

    def test_depth_estimator_prefers_da3_and_logs_v2_fallback(self):
        fallback = object()
        output = io.StringIO()
        with (
            patch(
                "sd_core.spatial.depth._load_da3_estimator",
                side_effect=ModuleNotFoundError("depth_anything_3"),
            ) as load_da3,
            patch(
                "sd_core.spatial.depth._load_v2_estimator", return_value=fallback
            ) as load_v2,
            redirect_stdout(output),
        ):
            estimator = _load_depth_estimator("cpu")

        self.assertIs(estimator, fallback)
        load_da3.assert_called_once_with("cpu")
        load_v2.assert_called_once_with("cpu")
        self.assertIn("falling back to Depth Anything V2 Large", output.getvalue())

    @patch("sd_core.spatial.depth._load_da3_estimator")
    @patch("torch.cuda.is_available")
    def test_depth_device_selection(self, available, load):
        available.return_value = True
        _load_depth_estimator("gpu")
        load.assert_called_once_with("cuda")
        available.return_value = False
        _load_depth_estimator()
        load.assert_called_with("cpu")
        with self.assertRaisesRegex(ValueError, "CUDA or ROCm"):
            _load_depth_estimator("gpu")

    def test_da3_depth_image_normalizes_near_white_and_far_black(self):
        image = Image.new("RGB", (2, 2))
        model = Mock()
        model.inference.return_value = SimpleNamespace(
            depth=np.array([[[1, 2], [3, 4]]], dtype=np.float32)
        )

        result = _da3_depth_image(model, image)

        self.assertEqual(np.asarray(result).tolist(), [[255, 170], [85, 0]])
        model.inference.assert_called_once_with([image], export_dir=None)

    @patch("sd_core.spatial.depth._load_depth_estimator")
    def test_depth_map_uses_estimator_and_preserves_input_size(self, estimator):
        image = Image.new("RGB", (80, 48), "blue")
        estimator.return_value.return_value = Image.new("L", (40, 24), 128)

        result = depth_map(image)

        self.assertEqual(result.size, image.size)
        self.assertEqual(result.mode, "L")
        estimator.assert_called_once_with("auto")
        estimator.return_value.assert_called_once()

    @patch("sd_core.spatial.pose._load_pose_detector")
    def test_pose_map_returns_openpose_output_at_input_size(self, detector):
        image = Image.new("RGB", (320, 240), "blue")
        detector.return_value.return_value = Image.new("RGB", (1024, 1024), "black")

        result = pose_map(image)

        self.assertEqual(result.size, image.size)
        self.assertEqual(result.mode, "RGB")
        detector.return_value.assert_called_once_with(
            image,
            hand_and_face=True,
            detect_resolution=1024,
            image_resolution=1024,
        )

    def test_cli_writes_all_three_map_outputs(self):
        image = Image.new("RGB", (32, 24), "black")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.png"
            source.touch()
            commands = (
                (depth_map_cli, "depth.png", "sd_core.cli.generate_depth_map"),
                (canny_edges_cli, "canny.png", "sd_core.cli.generate_canny_edges"),
                (pose_map_cli, "pose.png", "sd_core.cli.generate_pose_map"),
            )
            for command, output_name, function in commands:
                output = root / output_name
                with (
                    self.subTest(command=command.__name__),
                    patch("sys.argv", [command.__name__, str(source), "--output", str(output)]),
                    patch(function, return_value=image) as generate,
                ):
                    command()
                    generate.assert_called_once()
                    with Image.open(output) as saved:
                        self.assertEqual(saved.size, image.size)
