"""PaGE gaze-target estimation wrapper.

PaGE (Practical Gaze Estimator) solves the same task as Gaze-LLE: for every head
box it returns a 64x64 heatmap of where the person looks in the scene, and the
probability that the target lies inside the frame.  Unlike Gaze-LLE it also sees
the head itself at full detail: one DINOv3 encoder embeds the scene once per
frame, a second one embeds a crop of every head, and a decoder exchanges
information between the two.

The network below is a re-implementation of the upstream one for inference, so
the released checkpoints load unchanged and no remote code is executed.  Upstream:
https://github.com/OctopusWen/PaGE (MIT License, Copyright (c) 2026 PaGE Authors).

The checkpoints (``Octopus1/page-{vits,vitsplus,vitb}`` on Hugging Face) include the
DINOv3 backbones, whose weights are under the `DINOv3 License
<https://huggingface.co/Octopus1/page-vitb/blob/main/DINOv3_LICENSE.md>`_.  They are
downloaded at a pinned revision on first use.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from timm.layers.mlp import SwiGLU
from timm.layers.norm import LayerNorm
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from exordium.utils.device import get_torch_device
from exordium.video.core.io import to_uint8_tensor
from exordium.video.deep.base import _IMAGENET_MEAN, _IMAGENET_STD
from exordium.video.face.gaze.base import NormalizedBox, box_to_pixels
from exordium.video.face.gaze.target import HEATMAP_SIZE, GazeTargetOutput, GazeTargetWrapper

logger = logging.getLogger(__name__)
"""Module-level logger."""

SCENE_SIZE = 512
"""Side of the square scene image, in pixels."""

HEAD_SIZE = 256
"""Side of the square head crop, in pixels."""

PATCH_SIZE = 16
"""DINOv3 patch size."""

SCENE_GRID = SCENE_SIZE // PATCH_SIZE
"""Side of the scene token grid (32)."""

HEAD_GRID = HEAD_SIZE // PATCH_SIZE
"""Side of the head token grid (16)."""

_DIM = 256
"""Channel width of the decoder."""

_NUM_HEADS = 8
"""Attention heads of the decoder."""

_INTERACTION_LAYERS = 5
"""Number of scene/head interaction layers."""

_BACKBONE_REGISTERS = 4
"""Register tokens of the DINOv3 backbones."""

_REGISTERS = 4
"""Register tokens of each decoder stream."""

_FRONT_TOKENS = 1 + _REGISTERS
"""Decoder tokens before the patches: the in/out token, then the registers."""

_ROPE_BASE = 100.0
"""Base of the rotary position frequencies."""

Rope = tuple[torch.Tensor, torch.Tensor]
"""Cosine and sine of the rotary angles, each ``(B, 1, tokens, head_dim / 2)``."""


@dataclass(frozen=True)
class PageVariant:
    """Static description of a released PaGE checkpoint.

    Attributes:
        repo_id: Hugging Face repository of the checkpoint.
        revision: Pinned commit of ``repo_id``.
        hidden_size: Channel width of the DINOv3 backbones.
        num_heads: Attention heads of the DINOv3 backbones.
        gated_mlp: Whether the DINOv3 backbones use a gated MLP (the "plus" size).

    """

    repo_id: str
    revision: str
    hidden_size: int
    num_heads: int
    gated_mlp: bool = False


PAGE_VARIANTS: dict[str, PageVariant] = {
    "vits": PageVariant("Octopus1/page-vits", "aa8ddb4e5251b27e63a5365dc479b765c11c7296", 384, 6),
    "vitsplus": PageVariant(
        "Octopus1/page-vitsplus", "6f4a84a99d7be270bb1c72282e3c87d79cb744b1", 384, 6, True
    ),
    "vitb": PageVariant("Octopus1/page-vitb", "b991d8bcb2890a97db611a2080ca250ecd943952", 768, 12),
}
"""Released checkpoints by variant name."""

DEFAULT_VARIANT = "vitb"
"""Default variant: the largest released backbone."""


@dataclass
class PageInputs:
    """Model-ready inputs for a batch of frames.

    Attributes:
        scenes: ``(B, 3, 512, 512)`` normalised scene images.
        heads: ``(N, 3, 256, 256)`` normalised head crops, frame by frame.
        boxes: ``(N, 4)`` head boxes in ``[0, 1]``, snapped to whole pixels.
        valid: ``(B, P)`` bool mask of the people with a usable head box; its
            ``N`` true entries are the rows of ``heads``.

    """

    scenes: torch.Tensor
    heads: torch.Tensor
    boxes: torch.Tensor
    valid: torch.Tensor

    def to(self, device: torch.device) -> "PageInputs":
        """Copy of the inputs on ``device``."""
        return PageInputs(
            self.scenes.to(device),
            self.heads.to(device),
            self.boxes.to(device),
            self.valid.to(device),
        )


def pixel_box(
    box: NormalizedBox | None, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """Snap a normalized head box to whole pixels inside the image.

    Args:
        box: Box ``(x1, y1, x2, y2)`` in ``[0, 1]``, or ``None``.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        The integer pixel box, or ``None`` if there is no box or none of it
        covers a pixel of the image.

    """
    # The comparison is also false for NaN coordinates, which mark a missing box.
    if box is None or not (box[2] > box[0] and box[3] > box[1]):
        return None
    x1, y1, x2, y2 = (round(v) for v in box_to_pixels(box, width, height))
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _grid_coords(boxes: torch.Tensor, grid: int) -> torch.Tensor:
    """Scene-grid ``(y, x)`` of ``grid * grid`` cell centres spread over each box.

    Args:
        boxes: ``(B, 4)`` ``xyxy`` boxes in scene-grid cells.
        grid: Cells per side.

    Returns:
        Tensor ``(B, grid * grid, 2)``; a box covering a whole ``grid`` gives the
        integers ``0..grid-1``.

    """
    steps = (torch.arange(grid, device=boxes.device, dtype=torch.float32) + 0.5) / grid
    x1, y1, x2, y2 = boxes.float().unsqueeze(-1).unbind(1)  # (B, 1) each
    ys = y1 + steps * (y2 - y1) - 0.5
    xs = x1 + steps * (x2 - x1) - 0.5
    return torch.stack(
        [ys.unsqueeze(2).expand(-1, -1, grid), xs.unsqueeze(1).expand(-1, grid, -1)], dim=-1
    ).flatten(1, 2)


def _rope(coords: torch.Tensor) -> Rope:
    """Rotary angles of patch tokens at ``(y, x)`` coordinates ``(B, N, 2)``.

    Half of the channels encode ``y``, the other half ``x``.  Front tokens come
    first and have no position, i.e. a zero angle.
    """
    axis_dim = _DIM // _NUM_HEADS // 2
    exponent = torch.arange(0, axis_dim, 2, device=coords.device, dtype=torch.float32) / axis_dim
    angles = (coords.unsqueeze(-1) * _ROPE_BASE**-exponent).flatten(2)
    angles = F.pad(angles, (0, 0, _FRONT_TOKENS, 0)).unsqueeze(1)
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, rope: Rope) -> torch.Tensor:
    """Rotate consecutive channel pairs of ``(B, heads, tokens, head_dim)``."""
    cos, sin = (part.to(x.dtype) for part in rope)
    even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


def _split_heads(x: torch.Tensor) -> torch.Tensor:
    """``(B, tokens, dim)`` to ``(B, heads, tokens, head_dim)``."""
    return x.unflatten(-1, (_NUM_HEADS, -1)).transpose(1, 2)


class _SelfAttention(nn.Module):
    """Self-attention with rotary positions."""

    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(_DIM, 3 * _DIM, bias=False)
        self.proj = nn.Linear(_DIM, _DIM)

    def forward(self, x: torch.Tensor, rope: Rope) -> torch.Tensor:
        q, k, v = (_split_heads(part) for part in self.qkv(x).chunk(3, dim=-1))
        x = F.scaled_dot_product_attention(_rotate(q, rope), _rotate(k, rope), v)
        return self.proj(x.transpose(1, 2).flatten(2))


class _CrossAttention(nn.Module):
    """Cross-attention with rotary positions for both streams."""

    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(_DIM, _DIM, bias=False)
        self.k = nn.Linear(_DIM, _DIM, bias=False)
        self.v = nn.Linear(_DIM, _DIM, bias=False)
        self.proj = nn.Linear(_DIM, _DIM)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, rope: Rope, context_rope: Rope
    ) -> torch.Tensor:
        q, k, v = _split_heads(self.q(x)), _split_heads(self.k(context)), self.v(context)
        x = F.scaled_dot_product_attention(
            _rotate(q, rope), _rotate(k, context_rope), _split_heads(v)
        )
        return self.proj(x.transpose(1, 2).flatten(2))


class _SelfBlock(nn.Module):
    """Pre-norm self-attention and gated MLP."""

    def __init__(self) -> None:
        super().__init__()
        self.norm1 = LayerNorm(_DIM)
        self.attn = _SelfAttention()
        self.norm2 = LayerNorm(_DIM)
        self.mlp = SwiGLU(_DIM, 4 * _DIM, act_layer=nn.GELU)

    def forward(self, x: torch.Tensor, rope: Rope) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class _CrossBlock(nn.Module):
    """Pre-norm cross-attention."""

    def __init__(self) -> None:
        super().__init__()
        self.norm_q = LayerNorm(_DIM)
        self.norm_kv = LayerNorm(_DIM)
        self.attn = _CrossAttention()

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, rope: Rope, context_rope: Rope
    ) -> torch.Tensor:
        return x + self.attn(self.norm_q(x), self.norm_kv(context), rope, context_rope)


class _Interaction(nn.Module):
    """Simultaneous exchange between the scene and the head stream."""

    def __init__(self) -> None:
        super().__init__()
        self.cross_attn_scene = _CrossBlock()
        self.vit_block_scene = _SelfBlock()
        self.cross_attn_head = _CrossBlock()
        self.vit_block_head = _SelfBlock()

    def forward(
        self,
        scene: torch.Tensor,
        head: torch.Tensor,
        scene_rope: Rope,
        head_rope: Rope,
        head_in_scene_rope: Rope,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_scene = self.cross_attn_scene(scene, head, scene_rope, head_in_scene_rope)
        new_head = self.cross_attn_head(head, scene, head_in_scene_rope, scene_rope)
        return self.vit_block_scene(new_scene, scene_rope), self.vit_block_head(new_head, head_rope)


class _Backbone(nn.Module):
    """DINOv3 encoder returning its patch tokens as a feature map."""

    def __init__(self, spec: PageVariant) -> None:
        super().__init__()
        self.model = DINOv3ViTModel(
            DINOv3ViTConfig(
                hidden_size=spec.hidden_size,
                intermediate_size=4 * spec.hidden_size,
                num_hidden_layers=12,
                num_attention_heads=spec.num_heads,
                num_register_tokens=_BACKBONE_REGISTERS,
                patch_size=PATCH_SIZE,
                use_gated_mlp=spec.gated_mlp,
            )
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.model(pixel_values=images).last_hidden_state[:, 1 + _BACKBONE_REGISTERS :]
        return tokens.transpose(1, 2).unflatten(2, (images.shape[2] // PATCH_SIZE, -1))


class PageModel(nn.Module):
    """PaGE network for inference.

    Parameter names match the upstream checkpoints.

    Args:
        spec: Checkpoint variant to build.

    """

    def __init__(self, spec: PageVariant) -> None:
        super().__init__()
        self.scene_branch_backbone = _Backbone(spec)
        self.head_branch_backbone = _Backbone(spec)
        self.scene_proj = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(spec.hidden_size, _DIM, 1))
        self.head_proj = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(spec.hidden_size, _DIM, 1))
        self.scene_inout_token = nn.Parameter(torch.zeros(1, 1, _DIM))
        self.head_inout_token = nn.Parameter(torch.zeros(1, 1, _DIM))
        self.scene_register_tokens = nn.Parameter(torch.zeros(1, _REGISTERS, _DIM))
        self.head_register_tokens = nn.Parameter(torch.zeros(1, _REGISTERS, _DIM))
        self.scene_self_attn_layers = nn.ModuleList([_SelfBlock()])
        self.head_self_attn_layers = nn.ModuleList([_SelfBlock()])
        self.scene_head_interaction_layers = nn.ModuleList(
            [_Interaction() for _ in range(_INTERACTION_LAYERS)]
        )
        self.heatmap_head = nn.Sequential(
            nn.ConvTranspose2d(_DIM, _DIM, kernel_size=2, stride=2),
            nn.Conv2d(_DIM, 1, kernel_size=1, bias=False),
        )
        self.inout_head = nn.Sequential(
            nn.Linear(2 * _DIM, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )

    def forward(
        self,
        scenes: torch.Tensor,
        heads: torch.Tensor,
        boxes: torch.Tensor,
        scene_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict one gaze target per head.

        Args:
            scenes: Normalised scene images ``(B, 3, 512, 512)``.
            heads: Normalised head crops ``(N, 3, 256, 256)``.
            boxes: Normalized ``xyxy`` head boxes ``(N, 4)``.
            scene_index: ``(N,)`` index into ``scenes`` for each head.

        Returns:
            Logits of the heatmaps ``(N, 64, 64)`` and of the in/out score ``(N,)``.

        """
        whole = boxes.new_tensor([[0.0, 0.0, 1.0, 1.0]])
        scene_rope = _rope(_grid_coords(whole * SCENE_GRID, SCENE_GRID))
        head_rope = _rope(_grid_coords(whole * HEAD_GRID, HEAD_GRID))
        # The heads take the position of their box in the scene, in whole cells like upstream.
        head_in_scene_rope = _rope(_grid_coords(torch.round(boxes * SCENE_GRID), HEAD_GRID))

        scene = self.scene_proj(self.scene_branch_backbone(scenes)).flatten(2).transpose(1, 2)
        head = self.head_proj(self.head_branch_backbone(heads)).flatten(2).transpose(1, 2)
        scene_front = torch.cat([self.scene_inout_token, self.scene_register_tokens], dim=1)
        head_front = torch.cat([self.head_inout_token, self.head_register_tokens], dim=1)
        scene = torch.cat([scene_front.expand(len(scene), -1, -1), scene], dim=1)
        head = torch.cat([head_front.expand(len(head), -1, -1), head], dim=1)

        for block in self.scene_self_attn_layers:
            scene = block(scene, scene_rope)
        for block in self.head_self_attn_layers:
            head = block(head, head_rope)
        # Upstream repeats the scene per head earlier; up to here all copies are equal.
        scene = scene[scene_index]
        for layer in self.scene_head_interaction_layers:
            scene, head = layer(scene, head, scene_rope, head_rope, head_in_scene_rope)

        inout = self.inout_head(torch.cat([scene[:, 0], head[:, 0]], dim=1)).squeeze(-1)
        features = scene[:, _FRONT_TOKENS:].transpose(1, 2).unflatten(2, (SCENE_GRID, SCENE_GRID))
        return self.heatmap_head(features).squeeze(1), inout

    def load_checkpoint(self, state: dict[str, torch.Tensor]) -> None:
        """Load an upstream state dict, requiring every weight to match.

        transformers has renamed the DINOv3 layers between releases
        (``model.layer`` and ``layer``), so that part of the key is ignored.

        Args:
            state: State dict of a released checkpoint.

        Raises:
            RuntimeError: If a weight is missing, unexpected or of another shape.

        """

        def plain(key: str) -> str:
            return key.replace("_backbone.model.model.layer.", "_backbone.model.layer.")

        names = {plain(key): key for key in self.state_dict()}
        self.load_state_dict({names.get(plain(k), k): v for k, v in state.items()}, strict=True)


class PageWrapper(GazeTargetWrapper):
    """PaGE gaze-target estimator for multi-person frames.

    Interchangeable with
    :class:`~exordium.video.face.gaze.gazelle.GazelleWrapper`: same boxes, same
    output, same :meth:`video_to_gaze`.  The head is cropped exactly at its box, so
    boxes should cover the whole head; expand face-detector boxes with the
    ``scale`` argument of :func:`~exordium.video.face.gaze.target.boxes_from_tracks`.

    Args:
        variant: Key of :data:`PAGE_VARIANTS`.
        device_id: Device index; ``None`` or negative for CPU.
        pretrained: Load the released weights.  ``False`` builds the architecture
            with random weights (shape tests, offline).
        autocast: Run the forward pass in reduced precision (fp16 on CUDA, bf16
            elsewhere).  Off by default; recommended on CUDA.

    Raises:
        ValueError: If ``variant`` is unknown.

    Example::

        model = PageWrapper(device_id=0, autocast=True)
        out = model(frames, boxes)        # boxes: per frame, normalized xyxy per person
        out.gaze_point()                  # (B, P, 2)

    """

    predicts_inout = True

    def __init__(
        self,
        variant: str = DEFAULT_VARIANT,
        device_id: int | None = None,
        pretrained: bool = True,
        autocast: bool = False,
    ) -> None:
        if variant not in PAGE_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Choose from {list(PAGE_VARIANTS)}.")
        spec = PAGE_VARIANTS[variant]
        self.variant = variant
        self.autocast = autocast
        self.model = PageModel(spec).eval()
        if pretrained:
            path = hf_hub_download(spec.repo_id, "model.safetensors", revision=spec.revision)
            self.model.load_checkpoint(load_file(path))
        else:
            logger.info("Building PaGE architecture with random weights (no checkpoint).")
        self._to(get_torch_device(device_id))

    def _to(self, device: torch.device) -> None:
        self.device = device
        self.model.to(device)
        self._mean = torch.tensor(_IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def _normalize(self, images: torch.Tensor) -> torch.Tensor:
        return (images.float().div(255) - self._mean) / self._std

    def preprocess(self, frames, boxes: Sequence[Sequence[NormalizedBox | None]]) -> PageInputs:
        """Resize the scenes, crop and resize the heads, and normalise both.

        Args:
            frames: Any input accepted by
                :func:`~exordium.video.core.io.to_uint8_tensor`: uint8 RGB
                tensor or array, or image path(s).
            boxes: Per frame, one normalized ``xyxy`` head box per person.  A person
                whose box is ``None`` or covers no pixel is marked as not valid.

        Returns:
            :class:`PageInputs` on ``self.device``.

        Raises:
            ValueError: If ``boxes`` does not have one entry per frame.

        """
        x = to_uint8_tensor(frames).to(self.device)
        if len(boxes) != len(x):
            raise ValueError(f"Expected boxes for {len(x)} frames, got {len(boxes)}")
        height, width = x.shape[-2:]
        valid = torch.zeros(len(x), max(map(len, boxes), default=0), dtype=torch.bool)
        crops, snapped = [], []
        for i, frame_boxes in enumerate(boxes):
            for j, box in enumerate(frame_boxes):
                pixels = pixel_box(box, width, height)
                if pixels is None:
                    continue
                x1, y1, x2, y2 = pixels
                valid[i, j] = True
                snapped.append((x1 / width, y1 / height, x2 / width, y2 / height))
                crop = x[i, :, y1:y2, x1:x2]
                crops.append(TF.resize(crop, [HEAD_SIZE, HEAD_SIZE], antialias=True))
        heads = torch.stack(crops) if crops else x.new_zeros(0, 3, HEAD_SIZE, HEAD_SIZE)
        return PageInputs(
            scenes=self._normalize(TF.resize(x, [SCENE_SIZE, SCENE_SIZE], antialias=True)),
            heads=self._normalize(heads),
            boxes=torch.tensor(snapped, device=self.device).reshape(-1, 4),
            valid=valid.to(self.device),
        )

    def _forward(self, inputs: PageInputs) -> GazeTargetOutput:
        if not len(inputs.heads):
            empty = inputs.heads.new_zeros(0, HEATMAP_SIZE, HEATMAP_SIZE)
            return GazeTargetOutput.from_rows(empty, empty[:, 0, 0], inputs.valid)
        scene_index = inputs.valid.nonzero()[:, 0]
        with self._autocast():
            heatmap, inout = self.model(inputs.scenes, inputs.heads, inputs.boxes, scene_index)
        heatmap, inout = heatmap.float().sigmoid(), inout.float().sigmoid()
        if not (heatmap.isfinite().all() and inout.isfinite().all()):
            raise FloatingPointError(f"PaGE returned non-finite values (autocast={self.autocast})")
        return GazeTargetOutput.from_rows(heatmap, inout, inputs.valid)

    def inference(self, inputs: PageInputs) -> GazeTargetOutput:
        """Run PaGE on preprocessed frames.

        If the device rejects an op (notably on MPS), the model moves to the CPU
        once, logs a warning, and the call is retried there.

        Args:
            inputs: Output of :meth:`preprocess`.

        Returns:
            :class:`~exordium.video.face.gaze.target.GazeTargetOutput` on
            ``self.device``; people without a usable box are zero and not ``valid``.

        Raises:
            FloatingPointError: If the model returns non-finite values.

        """
        try:
            return self._forward(inputs)
        except (RuntimeError, NotImplementedError) as error:
            self._leave_mps(error)
            return self._forward(inputs.to(self.device))

    def __call__(self, frames, boxes: Sequence[Sequence[NormalizedBox | None]]) -> GazeTargetOutput:
        """Preprocess ``frames`` and predict gaze targets for the given head boxes.

        Args:
            frames: Any input accepted by :meth:`preprocess`.
            boxes: Per frame, normalized ``xyxy`` head box per person.

        Returns:
            :class:`~exordium.video.face.gaze.target.GazeTargetOutput`.

        """
        with torch.inference_mode():
            return self.inference(self.preprocess(frames, boxes))
