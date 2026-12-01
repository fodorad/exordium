"""Full-rotation head pose estimation via 6DRepNet360.

6DRepNet360 (Hempel, Abdelrahman, Al-Hamadi, "Toward Robust and Unconstrained
Full Range of Rotation Head Pose Estimation", IEEE TIP 2024,
DOI 10.1109/TIP.2024.3378180) is trained on the full rotation range (yaw ±180°,
including the back of the head), unlike
:class:`~exordium.video.face.headpose.sixdrepnet.SixDRepNetWrapper` (yaw about ±90°).
The backbone is a ResNet-50 with a 6D-rotation linear head, so this is a new model class,
not a weights swap.

The rotation matrix is the primary output: Euler angles wrap and have a gimbal singularity
over the full range, so use matrices (e.g. geodesic distance) for velocities.

Feed a **head** crop (back-of-head views included), not a tight face box.

Licences: code is MIT (https://github.com/thohemp/6DRepNet360).  The full-rotation weights
were trained on 300W-LP and CMU Panoptic; Panoptic data is research-use only.

Example::

    wrapper = SixDRepNet360Wrapper(device_id=0)
    pose = wrapper(head_crops)       # HeadPose360
    pose.rotation                    # (B, 3, 3)
    pose.euler                       # (B, 3) [yaw, pitch, roll] degrees
    pose.forward                     # (B, 3) unit facing vector, camera coordinates
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision.models.resnet import Bottleneck, ResNet

from exordium import WEIGHT_DIR
from exordium.utils.ckpt import download_weight
from exordium.video.deep.base import _IMAGENET_MEAN, _IMAGENET_STD, VisualModelWrapper
from exordium.video.face.headpose.rotation import (
    compute_euler_angles_from_rotation_matrices,
    compute_rotation_matrix_from_ortho6d,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)
"""Module-level logger."""

_MIRROR_FILENAME = "sixdrepnet360_fullrange.pth"
"""Filename of the full-rotation weights in the exordium mirror (``fodorad/exordium-weights``)."""

_UPSTREAM_URL = (
    "https://cloud.ovgu.de/s/TewGC9TDLGgKkmS/download/"
    "6DRepNet360_Full-Rotation_300W_LP+Panoptic.pth"
)
"""Author-hosted full-rotation weights (300W-LP + CMU Panoptic), used as a fallback."""

_RESIZE = 256
"""Shorter-side resize before the centre crop (upstream ``test.py``)."""

_CROP = 224
"""Centre-crop size fed to the network."""


@dataclass(frozen=True)
class HeadPose360:
    """Head pose predicted by :class:`SixDRepNet360Wrapper`.

    Attributes:
        rotation: ``(B, 3, 3)`` rotation matrices (primary output; columns are the head axes
            in camera coordinates).
        euler: ``(B, 3)`` ``[yaw, pitch, roll]`` in degrees, same order and sign convention as
            :class:`~exordium.video.face.headpose.sixdrepnet.SixDRepNetWrapper`.
        forward: ``(B, 3)`` unit facing vector in camera coordinates (third column of
            ``rotation``).
    """

    rotation: torch.Tensor
    euler: torch.Tensor
    forward: torch.Tensor


def _extract_state_dict(raw: dict) -> dict[str, torch.Tensor]:
    """Return a plain state dict from a raw or wrapped checkpoint.

    Args:
        raw: Loaded checkpoint; either a state dict or a dict holding it under
            ``"model_state_dict"``.

    Returns:
        State dict with any DDP ``module.`` key prefix removed.

    """
    state = raw.get("model_state_dict", raw)
    return {k.removeprefix("module."): v for k, v in state.items()}


class _SixDRepNet360Model(ResNet):
    """ResNet-50 backbone with a 6D-rotation linear head (inference only).

    Vendored from https://github.com/thohemp/6DRepNet360 (``sixdrepnet360/model.py``, MIT).
    State-dict keys match upstream: ``conv1, bn1, layer1-4, linear_reg``.
    """

    def __init__(self) -> None:
        super().__init__(Bottleneck, [3, 4, 6, 3])
        del self.fc
        self.linear_reg = nn.Linear(512 * Bottleneck.expansion, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict rotation matrices.

        Args:
            x: ``(B, 3, 224, 224)`` ImageNet-normalised tensor.

        Returns:
            ``(B, 3, 3)`` rotation matrices.

        """
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return compute_rotation_matrix_from_ortho6d(self.linear_reg(x))

    @classmethod
    def from_checkpoint(cls, path: Path | str, device: torch.device) -> _SixDRepNet360Model:
        """Build the model and load a checkpoint file strictly.

        Args:
            path: Path to the ``.pth`` file.
            device: Device to load onto.

        Returns:
            Model in eval mode on *device*.

        """
        model = cls()
        raw = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(_extract_state_dict(raw))
        return model.eval().to(device)

    @classmethod
    def from_pretrained(cls, device: torch.device) -> _SixDRepNet360Model:
        """Download (mirror, then upstream) the full-rotation weights and load them.

        Args:
            device: Device to load onto.

        Returns:
            Model in eval mode on *device*.

        """
        local_path = download_weight(
            _MIRROR_FILENAME,
            WEIGHT_DIR / "sixdrepnet360",
            upstream_url=_UPSTREAM_URL,
        )
        return cls.from_checkpoint(local_path, device)


class SixDRepNet360Wrapper(VisualModelWrapper):
    """6DRepNet360 full-range head pose estimator.

    Supported input types for :meth:`__call__`:

    * ``torch.Tensor`` — ``(C, H, W)`` or ``(B, C, H, W)`` uint8 RGB
    * ``np.ndarray`` — ``(H, W, 3)`` or ``(B, H, W, 3)`` uint8 RGB
    * ``Sequence[np.ndarray]`` — list of ``(H, W, 3)`` uint8 arrays
    * ``Sequence[str | Path]`` — list of image file paths

    Design contract:

    * :meth:`preprocess` — resize shorter side to 256, centre-crop 224, ImageNet
      normalise; returns ``(B, 3, 224, 224)`` float32 on ``self.device``.
    * :meth:`inference` — one batched forward pass; returns :class:`HeadPose360`.
    * :meth:`__call__` — both under ``torch.inference_mode``.

    Args:
        device_id: GPU device index.  ``None`` or ``-1`` uses CPU.
        pretrained: Load the full-rotation weights.  ``False`` builds the architecture with
            random weights (used by tests; no download).

    """

    def __init__(self, device_id: int | None = None, pretrained: bool = True) -> None:
        super().__init__(device_id)
        if pretrained:
            self.model = _SixDRepNet360Model.from_pretrained(self.device)
        else:
            logger.info("Building 6DRepNet360 architecture with random weights (no checkpoint).")
            self.model = _SixDRepNet360Model().eval().to(self.device)
        self._mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def preprocess(self, frames: torch.Tensor | Sequence) -> torch.Tensor:
        """Resize (256), centre-crop (224) and normalise head crops.

        Args:
            frames: Any input accepted by
                :meth:`~exordium.video.deep.base.VisualModelWrapper._to_uint8_tensor`;
                list crops may differ in size.

        Returns:
            Float tensor of shape ``(B, 3, 224, 224)`` on ``self.device``.

        """
        if isinstance(frames, (list, tuple)) and not isinstance(frames[0], (str, Path)):
            crops = [self._resize_crop(self._to_uint8_tensor(f)) for f in frames]
            x = torch.cat(crops, dim=0)
        else:
            x = self._resize_crop(self._to_uint8_tensor(frames))
        x = x.float().div(255)
        return (x - self._mean) / self._std

    def _resize_crop(self, x: torch.Tensor) -> torch.Tensor:
        x = TF.resize(x.to(self.device), [_RESIZE], antialias=True)
        return TF.center_crop(x, [_CROP, _CROP])

    def inference(self, tensor: torch.Tensor) -> HeadPose360:  # ty: ignore[incompatible-method-override]
        """Run one batched forward pass.

        Args:
            tensor: ``(B, 3, 224, 224)`` normalised tensor on ``self.device``.

        Returns:
            :class:`HeadPose360` with rotation ``(B, 3, 3)``, euler ``(B, 3)`` degrees
            ``[yaw, pitch, roll]`` and forward ``(B, 3)``.

        """
        rotation = self.model(tensor)
        # upstream euler columns are [pitch, yaw, roll]; reorder to [yaw, pitch, roll]
        pyr = compute_euler_angles_from_rotation_matrices(rotation) * (180.0 / torch.pi)
        euler = torch.stack([pyr[:, 1], pyr[:, 0], pyr[:, 2]], dim=1)
        return HeadPose360(rotation=rotation, euler=euler, forward=rotation[:, :, 2])

    def __call__(self, frames: torch.Tensor | Sequence) -> HeadPose360:  # ty: ignore[incompatible-method-override]
        """Preprocess and run inference.

        Args:
            frames: Any supported input (see class docstring).

        Returns:
            :class:`HeadPose360` on ``self.device``.

        """
        with torch.inference_mode():
            return self.inference(self.preprocess(frames))
