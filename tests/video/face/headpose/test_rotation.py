"""Tests for shared 6D rotation helpers."""

import math
import unittest

import torch

from exordium.video.face.headpose.rotation import (
    compute_euler_angles_from_rotation_matrices,
    compute_rotation_matrix_from_ortho6d,
)


def _rot(pitch: float, yaw: float, roll: float) -> torch.Tensor:
    """Build R = Rz(roll) @ Ry(yaw) @ Rx(pitch) as (1, 3, 3)."""
    cx, sx = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cz, sz = math.cos(roll), math.sin(roll)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (rz @ ry @ rx).unsqueeze(0).float()


class TestOrtho6d(unittest.TestCase):
    def test_orthonormal_det_one(self):
        r = compute_rotation_matrix_from_ortho6d(torch.randn(16, 6))
        self.assertEqual(r.shape, (16, 3, 3))
        eye = torch.eye(3).expand(16, 3, 3)
        torch.testing.assert_close(r.transpose(1, 2) @ r, eye, atol=1e-4, rtol=0)
        torch.testing.assert_close(torch.linalg.det(r), torch.ones(16), atol=1e-4, rtol=0)


class TestEuler(unittest.TestCase):
    def test_known_angles_round_trip(self):
        pitch, yaw, roll = 0.3, -0.7, 0.2
        out = compute_euler_angles_from_rotation_matrices(_rot(pitch, yaw, roll))
        torch.testing.assert_close(out, torch.tensor([[pitch, yaw, roll]]), atol=1e-5, rtol=0)

    def test_gimbal_lock_is_finite(self):
        out = compute_euler_angles_from_rotation_matrices(_rot(0.4, math.pi / 2, 0.1))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
