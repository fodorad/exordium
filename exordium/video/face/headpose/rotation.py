"""Shared 6D-rotation math for the 6DRepNet head-pose models.

Vendored from https://github.com/thohemp/6DRepNet (``utils.py``, MIT, Thorsten Hempel) and
shared by :mod:`~exordium.video.face.headpose.sixdrepnet` and
:mod:`~exordium.video.face.headpose.sixdrepnet360`.
"""

import torch


def normalize_vector(v: torch.Tensor) -> torch.Tensor:
    """L2-normalise each row of a ``(B, 3)`` tensor (norm clamped at 1e-8).

    Args:
        v: Tensor of shape ``(B, 3)``.

    Returns:
        Unit-norm tensor of shape ``(B, 3)``.

    """
    v_mag = torch.clamp(v.pow(2).sum(1, keepdim=True).sqrt(), min=1e-8)
    return v / v_mag.expand_as(v)


def cross_product(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Row-wise cross product of two ``(B, 3)`` tensors.

    Args:
        u: Tensor of shape ``(B, 3)``.
        v: Tensor of shape ``(B, 3)``.

    Returns:
        Tensor of shape ``(B, 3)``.

    """
    i = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
    j = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
    k = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return torch.stack([i, j, k], dim=1)


def compute_rotation_matrix_from_ortho6d(poses: torch.Tensor) -> torch.Tensor:
    """Convert the 6D rotation representation to rotation matrices (Gram-Schmidt).

    Args:
        poses: Tensor of shape ``(B, 6)``.

    Returns:
        Rotation matrices of shape ``(B, 3, 3)``; the basis vectors are the columns.

    """
    x = normalize_vector(poses[:, 0:3])
    z = normalize_vector(cross_product(x, poses[:, 3:6]))
    y = cross_product(z, x)
    return torch.cat([x.unsqueeze(2), y.unsqueeze(2), z.unsqueeze(2)], dim=2)


def compute_euler_angles_from_rotation_matrices(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to Euler angles in radians.

    Args:
        R: Rotation matrices of shape ``(B, 3, 3)``.

    Returns:
        Tensor of shape ``(B, 3)`` with columns ``[pitch, yaw, roll]`` in radians.  Euler
        angles wrap and have a gimbal singularity; prefer the matrix for further maths.

    """
    sy = torch.sqrt(R[:, 0, 0] ** 2 + R[:, 1, 0] ** 2)
    singular = (sy < 1e-6).float()

    x = torch.atan2(R[:, 2, 1], R[:, 2, 2])
    y = torch.atan2(-R[:, 2, 0], sy)
    z = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    xs = torch.atan2(-R[:, 1, 2], R[:, 1, 1])
    ys = torch.atan2(-R[:, 2, 0], sy)
    zs = torch.zeros_like(R[:, 1, 0])

    out = torch.zeros(R.shape[0], 3, device=R.device, dtype=R.dtype)
    out[:, 0] = x * (1 - singular) + xs * singular
    out[:, 1] = y * (1 - singular) + ys * singular
    out[:, 2] = z * (1 - singular) + zs * singular
    return out
