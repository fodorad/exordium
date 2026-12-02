"""Tests for the 6DRepNet360 full-rotation head-pose wrapper."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from exordium.video.face.headpose import HeadPose360, SixDRepNet360Wrapper
from exordium.video.face.headpose.rotation import compute_euler_angles_from_rotation_matrices
from exordium.video.face.headpose.sixdrepnet360 import (
    _MIRROR_FILENAME,
    _extract_state_dict,
    _SixDRepNet360Model,
)
from tests.fixtures import IMAGE_FACE, PRETRAINED, ModelTestCase, hf_file_exists


class TestExtractStateDict(unittest.TestCase):
    def setUp(self):
        self.state = {"conv1.weight": torch.zeros(1), "linear_reg.bias": torch.zeros(1)}

    def test_raw_state_dict(self):
        self.assertEqual(set(_extract_state_dict(self.state)), set(self.state))

    def test_wrapped_state_dict(self):
        out = _extract_state_dict({"model_state_dict": self.state, "epoch": 3})
        self.assertEqual(set(out), set(self.state))

    def test_strips_module_prefix(self):
        out = _extract_state_dict({f"module.{k}": v for k, v in self.state.items()})
        self.assertEqual(set(out), set(self.state))


class TestModelCheckpoint(unittest.TestCase):
    def test_saved_weights_round_trip(self):
        model = _SixDRepNet360Model().eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.pth"
            torch.save({"model_state_dict": model.state_dict()}, path)
            loaded = _SixDRepNet360Model.from_checkpoint(path, torch.device("cpu"))
        x = torch.randn(1, 3, 224, 224)
        with torch.inference_mode():
            torch.testing.assert_close(model(x), loaded(x))


class TestSixDRepNet360Wrapper(ModelTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SixDRepNet360Wrapper(device_id=None, pretrained=PRETRAINED)

    def test_output_shapes(self):
        out = self.model(torch.randint(0, 255, (2, 3, 300, 260), dtype=torch.uint8))
        self.assertIsInstance(out, HeadPose360)
        self.assertEqual(out.rotation.shape, (2, 3, 3))
        self.assertEqual(out.euler.shape, (2, 3))
        self.assertEqual(out.forward.shape, (2, 3))

    def test_rotation_orthonormal_det_one(self):
        out = self.model(torch.randint(0, 255, (3, 3, 128, 128), dtype=torch.uint8))
        eye = torch.eye(3).expand(3, 3, 3)
        torch.testing.assert_close(
            out.rotation.transpose(1, 2) @ out.rotation, eye, atol=1e-4, rtol=0
        )
        torch.testing.assert_close(torch.linalg.det(out.rotation), torch.ones(3), atol=1e-4, rtol=0)

    def test_forward_is_unit_third_column(self):
        out = self.model(torch.randint(0, 255, (2, 3, 128, 128), dtype=torch.uint8))
        torch.testing.assert_close(out.forward, out.rotation[:, :, 2])
        torch.testing.assert_close(out.forward.norm(dim=1), torch.ones(2), atol=1e-4, rtol=0)

    def test_euler_is_yaw_pitch_roll_degrees_of_rotation(self):
        out = self.model(torch.randint(0, 255, (2, 3, 128, 128), dtype=torch.uint8))
        pitch, yaw, roll = compute_euler_angles_from_rotation_matrices(out.rotation).T * (
            180.0 / torch.pi
        )
        torch.testing.assert_close(out.euler, torch.stack([yaw, pitch, roll], dim=1))

    def test_euler_in_degree_range(self):
        out = self.model(torch.randint(0, 255, (2, 3, 128, 128), dtype=torch.uint8))
        self.assertTrue((out.euler.abs() <= 180.0).all())

    def test_preprocess_non_square_gives_224(self):
        x = self.model.preprocess(torch.randint(0, 255, (1, 3, 300, 260), dtype=torch.uint8))
        self.assertEqual(x.shape, (1, 3, 224, 224))
        self.assertEqual(x.dtype, torch.float32)

    def test_preprocess_list_of_variable_sizes(self):
        crops = [
            np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8),
            np.random.randint(0, 255, (200, 90, 3), dtype=np.uint8),
        ]
        self.assertEqual(self.model.preprocess(crops).shape, (2, 3, 224, 224))
        self.assertEqual(self.model(crops).rotation.shape, (2, 3, 3))

    def test_input_types_give_equal_tensors(self):
        img = np.asarray(Image.open(IMAGE_FACE).convert("RGB"))
        from_np = self.model.preprocess(img)
        from_tensor = self.model.preprocess(torch.from_numpy(img).permute(2, 0, 1))
        from_path = self.model.preprocess([IMAGE_FACE])
        from_list = self.model.preprocess([img])
        for other in (from_tensor, from_path, from_list):
            torch.testing.assert_close(from_np, other, atol=1e-5, rtol=0)


class TestSixDRepNet360WeightAvailability(unittest.TestCase):
    def test_weights_exist_in_mirror(self):
        self.assertTrue(
            hf_file_exists("fodorad/exordium-weights", _MIRROR_FILENAME),
            f"{_MIRROR_FILENAME} missing from fodorad/exordium-weights",
        )


if __name__ == "__main__":
    unittest.main()
