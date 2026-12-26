"""Shared parts of the gaze-target wrappers (Gaze-LLE, PaGE).

A gaze-target model predicts *where* a person looks in the image: one 64x64
heatmap over the scene per head box.  This module holds everything that does not
depend on the model: the output type, the head-box loaders, the result table and
the video loop of :class:`GazeTargetWrapper`.
"""

import hashlib
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file, save_file

from exordium.utils.decorator import load_or_create
from exordium.video.core.detection import Track
from exordium.video.core.io import Video, batch_iterator
from exordium.video.face.gaze.base import (
    NormalizedBox,
    box_to_normalized,
    expand_box,
    heatmap_to_point,
    mass_in_box,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)
"""Module-level logger."""

HEATMAP_SIZE = 64
"""Side of the predicted heatmap."""


@dataclass
class GazeTargetOutput:
    """Gaze-target predictions for a batch of frames.

    People are padded to the largest count in the batch; ``valid`` marks the
    entries that hold a prediction.  All other entries are zero.

    Attributes:
        heatmap: ``(B, P, 64, 64)`` gaze-target heatmaps in ``[0, 1]``.
        valid: ``(B, P)`` bool mask of predicted (non-padded) people.
        inout: ``(B, P)`` probability that the target is inside the frame,
            or ``None`` for variants without an in/out head.

    """

    heatmap: torch.Tensor
    valid: torch.Tensor
    inout: torch.Tensor | None = None

    @classmethod
    def from_rows(
        cls, heatmap: torch.Tensor, inout: torch.Tensor | None, valid: torch.Tensor
    ) -> "GazeTargetOutput":
        """Pad per-person predictions back to one row per frame.

        Args:
            heatmap: ``(N, 64, 64)`` heatmaps, frame by frame.
            inout: ``(N,)`` in/out probabilities, or ``None``.
            valid: ``(B, P)`` bool mask with ``N`` true entries.

        Returns:
            The padded output.

        """
        padded = heatmap.new_zeros(*valid.shape, *heatmap.shape[1:])
        padded[valid] = heatmap
        if inout is None:
            return cls(padded, valid)
        padded_inout = inout.new_zeros(valid.shape)
        padded_inout[valid] = inout
        return cls(padded, valid, padded_inout)

    def gaze_point(self, mode: str = "argmax") -> torch.Tensor:
        """Reduce each heatmap to a normalized ``(x, y)`` gaze point.

        Args:
            mode: ``"argmax"`` or ``"soft"``; see
                :func:`~exordium.video.face.gaze.base.heatmap_to_point`.

        Returns:
            Tensor of shape ``(B, P, 2)``.

        """
        return heatmap_to_point(self.heatmap, mode)

    def mass_in_box(self, box: NormalizedBox) -> torch.Tensor:
        """Share of each heatmap that falls inside a normalized box.

        Args:
            box: Box ``(x1, y1, x2, y2)`` in ``[0, 1]`` image coordinates.

        Returns:
            Tensor of shape ``(B, P)``.

        """
        return mass_in_box(self.heatmap, box)


PersonBoxes = Mapping[int, NormalizedBox]
"""Head boxes of one frame, keyed by person id."""

BoxSource = Mapping[int, PersonBoxes] | Callable[[int], PersonBoxes]
"""Head boxes per frame id: a mapping, or a callable evaluated lazily per frame."""

Reducer = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
"""Maps ``(heatmaps (N, 64, 64), frame_ids (N,), person_ids (N,))`` to per-row values."""


_BOX_COLUMNS = {"xyxy": ("x1", "y1", "x2", "y2"), "xywh": ("x", "y", "w", "h")}
"""Box columns of a boxes table, by format."""


def boxes_from_table(
    table: "pd.DataFrame | str | Path",
    width: int,
    height: int,
    scale: float = 1.0,
    box_format: str = "xyxy",
    normalized: bool = False,
) -> dict[int, dict[int, NormalizedBox]]:
    """Load your own face tracks for :meth:`GazeTargetWrapper.video_to_gaze`.

    Any detector and tracker will do: write one row per face per frame to a CSV
    (or build a :class:`pandas.DataFrame`) with the columns ``frame_id``,
    ``person_id`` (your track id) and the box, either ``x1, y1, x2, y2``
    (``box_format="xyxy"``) or ``x, y, w, h`` (``"xywh"``).  Boxes are in pixels
    unless ``normalized`` is set, and frame ids are zero-based video frame indices.

    Args:
        table: DataFrame, or path to a CSV file, with the columns above.
        width: Frame width in pixels (ignored when ``normalized``).
        height: Frame height in pixels (ignored when ``normalized``).
        scale: Box expansion factor.  Face boxes are tighter than the head boxes
            gaze-target models are trained on, so values around ``1.3``-``1.5`` help; use
            ``1.0`` for boxes that already cover the head.
        box_format: ``"xyxy"`` or ``"xywh"``.
        normalized: Boxes are already in ``[0, 1]`` image coordinates.

    Returns:
        ``{frame_id: {person_id: normalized xyxy box}}``.

    Raises:
        ValueError: On an unknown ``box_format``, a missing column, or a person
            listed twice in one frame.

    """
    import pandas as pd  # noqa: PLC0415 - heavy, only needed for tabular input

    if box_format not in _BOX_COLUMNS:
        raise ValueError(f"box_format must be one of {list(_BOX_COLUMNS)}, got {box_format!r}")
    frame = table if isinstance(table, pd.DataFrame) else pd.read_csv(table)
    columns = ["frame_id", "person_id", *_BOX_COLUMNS[box_format]]
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Boxes table is missing column(s) {missing}; need {columns}")
    if frame.duplicated(["frame_id", "person_id"]).any():
        dup = frame[frame.duplicated(["frame_id", "person_id"], keep=False)].iloc[0]
        raise ValueError(
            f"Person {dup['person_id']} appears twice in frame {dup['frame_id']}; "
            "give each person one box per frame."
        )
    boxes: dict[int, dict[int, NormalizedBox]] = {}
    for frame_id, person_id, a, b, c, d in frame[columns].itertuples(index=False):
        x1, y1, x2, y2 = (a, b, c, d) if box_format == "xyxy" else (a, b, a + c, b + d)
        box: NormalizedBox = (float(x1), float(y1), float(x2), float(y2))
        if not normalized:
            box = box_to_normalized(box, width, height)
        if scale != 1.0:
            box = expand_box(box, scale)
        boxes.setdefault(int(frame_id), {})[int(person_id)] = box
    return boxes


def boxes_from_tracks(
    tracks: Mapping[int, Track], width: int, height: int, scale: float = 1.0
) -> dict[int, dict[int, NormalizedBox]]:
    """Turn face tracks into per-frame head boxes for :meth:`GazeTargetWrapper.video_to_gaze`.

    Args:
        tracks: Tracks keyed by track id; the id becomes the person id.
        width: Frame width in pixels.
        height: Frame height in pixels.
        scale: Box expansion factor.  Face boxes are tighter than the head boxes
            gaze-target models are trained on, so values around ``1.3``-``1.5`` help.

    Returns:
        ``{frame_id: {person_id: normalized xyxy box}}``.

    """
    boxes: dict[int, dict[int, NormalizedBox]] = {}
    for track_id, track in tracks.items():
        for detection in track.detections:
            x1, y1, x2, y2 = (float(v) for v in detection.bb_xyxy)
            box = expand_box(box_to_normalized((x1, y1, x2, y2), width, height), scale)
            boxes.setdefault(detection.frame_id, {})[track_id] = box
    return boxes


def gaze_table(
    result: Mapping[str, torch.Tensor],
    fps: float | None = None,
    labels: Mapping[str, Sequence[str]] | None = None,
) -> "pd.DataFrame":
    """Flatten a :meth:`GazeTargetWrapper.video_to_gaze` result into a table.

    One row per (frame, person), ready for ``to_excel`` / ``to_csv``.  Columns:
    ``frame_id``, ``time_s`` (with ``fps``), ``person_id``, ``gaze_x``, ``gaze_y``
    (normalized, ``0`` = left/top), ``inout``, then one column per reducer.
    Reducers returning several values per row become ``<name>_<label>`` columns.
    Full heatmaps are not tabular and are left out.

    Args:
        result: Output of :meth:`GazeTargetWrapper.video_to_gaze`.
        fps: Frame rate of the source video; adds a ``time_s`` column.
        labels: Column suffixes for multi-valued reducers, by reducer name
            (default: ``0, 1, ...``).

    Returns:
        :class:`pandas.DataFrame` with one row per sample.

    """
    import pandas as pd  # noqa: PLC0415 - heavy, only needed for tabular export

    points = result["gaze_points"]
    table = pd.DataFrame({"frame_id": result["frame_ids"].numpy()})
    if fps is not None:
        table["time_s"] = result["frame_ids"].numpy() / fps
    table["person_id"] = result["person_ids"].numpy()
    table["gaze_x"] = points[:, 0].numpy()
    table["gaze_y"] = points[:, 1].numpy()
    skipped = {"frame_ids", "person_ids", "gaze_points", "heatmaps"}
    for name, values in result.items():
        if name in skipped:
            continue
        if values.ndim == 1:
            table[name] = values.numpy()
            continue
        suffixes = (labels or {}).get(name, [str(i) for i in range(values.shape[1])])
        for column, suffix in enumerate(suffixes):
            table[f"{name}_{suffix}"] = values[:, column].numpy()
    return table


def _frame_boxes(boxes: BoxSource, frame_id: int) -> PersonBoxes:
    """Head boxes of one frame from either kind of :data:`BoxSource`."""
    return boxes.get(frame_id, {}) if isinstance(boxes, Mapping) else boxes(frame_id)


class GazeTargetWrapper(ABC):
    """Base class of the gaze-target estimators.

    Subclasses implement :meth:`__call__` and :meth:`_to`; :meth:`video_to_gaze`
    is shared, so the models are interchangeable.
    """

    device: torch.device
    """Torch device used for model inference."""

    variant: str
    """Name of the loaded checkpoint variant."""

    autocast: bool
    """Whether the forward pass runs in reduced precision."""

    predicts_inout: bool
    """Whether the variant predicts an in/out-of-frame score."""

    @abstractmethod
    def __call__(self, frames, boxes: Sequence[Sequence[NormalizedBox | None]]) -> GazeTargetOutput:
        """Predict gaze targets for the given head boxes.

        Args:
            frames: Any input accepted by
                :func:`~exordium.video.core.io.to_uint8_tensor`.
            boxes: Per frame, normalized ``xyxy`` head box per person.

        Returns:
            :class:`GazeTargetOutput`.

        """

    @abstractmethod
    def _to(self, device: torch.device) -> None:
        """Move the model to ``device`` and update :attr:`device`."""

    def _autocast(self) -> torch.autocast:
        """Reduced-precision context: fp16 on CUDA, bf16 elsewhere."""
        dtype = torch.float16 if self.device.type == "cuda" else torch.bfloat16
        return torch.autocast(self.device.type, dtype=dtype, enabled=self.autocast)

    def _leave_mps(self, error: Exception) -> None:
        """Move the model to the CPU after an MPS failure; re-raise on other devices."""
        if self.device.type != "mps":
            raise error
        logger.warning(f"MPS failed ({error}); falling back to CPU.")
        self._to(torch.device("cpu"))

    def _sample_frame_ids(self, video: Video, fps: float | None) -> list[int]:
        """Frame indices to process: all, or the nearest frame every ``1 / fps`` seconds."""
        if fps is None or fps <= 0 or fps >= video.fps:
            return list(range(video.num_frames))
        times = torch.arange(0, video.num_frames / video.fps, 1 / fps, dtype=torch.float64)
        indices = torch.round(times * video.fps).long().clamp(max=video.num_frames - 1)
        return torch.unique(indices).tolist()

    def _predict_rows(
        self,
        video: Video,
        frame_ids: list[int],
        boxes: BoxSource,
        batch_size: int,
        store_heatmaps: bool,
        reducers: Mapping[str, Reducer],
    ) -> dict[str, torch.Tensor]:
        """Predict one row per (frame, person) for ``frame_ids``, all boxed."""
        columns: dict[str, list[torch.Tensor]] = {}

        def collect(name: str, value: torch.Tensor) -> None:
            columns.setdefault(name, []).append(value.cpu())

        for batch_ids in batch_iterator(frame_ids, batch_size):
            per_frame = [_frame_boxes(boxes, f) for f in batch_ids]
            frames = video.get_frames_at(batch_ids)
            people = [list(frame_boxes) for frame_boxes in per_frame]
            out = self(frames, [[fb[p] for p in ids] for fb, ids in zip(per_frame, people)])
            valid = out.valid
            rows_frame = torch.tensor(batch_ids).unsqueeze(1).expand_as(valid)[valid.cpu()]
            rows_person = torch.tensor(
                [p for ids, mask in zip(people, valid.tolist()) for p, ok in zip(ids, mask) if ok],
                dtype=torch.long,
            )
            heatmaps = out.heatmap[valid]
            collect("frame_ids", rows_frame)
            collect("person_ids", rows_person)
            collect("gaze_points", out.gaze_point()[valid])
            if out.inout is not None:
                collect("inout", out.inout[valid])
            if store_heatmaps:
                collect("heatmaps", heatmaps)
            for name, reducer in reducers.items():
                collect(name, reducer(heatmaps, rows_frame, rows_person))
        return {name: torch.cat(parts) for name, parts in columns.items()}

    @load_or_create("st")
    def video_to_gaze(
        self,
        video_path: str | Path,
        boxes: BoxSource,
        fps: float | None = None,
        batch_size: int = 8,
        store_heatmaps: bool = False,
        reducers: Mapping[str, Reducer] | None = None,
        chunk_frames: int = 256,
        chunk_dir: str | Path | None = None,
        verbose: bool = False,
        **_kwargs,
    ) -> dict[str, torch.Tensor]:
        """Predict gaze targets for every boxed person in a video.

        One row per (frame, person).  Frames without any box, and people the model
        marks as not ``valid``, are skipped, never guessed.  Pass
        ``output_path`` (and ``overwrite``) to cache the result as safetensors;
        pass ``chunk_dir`` to also persist progress every ``chunk_frames`` frames
        so an interrupted run resumes where it stopped.
        Chunk files carry a digest of their inputs, so changed boxes, variant or
        outputs recompute instead of reusing old chunks.

        Full heatmaps are large, so by default only gaze points and in/out scores
        are kept; use ``reducers`` for per-row values computed from the heatmaps
        (e.g. :func:`~exordium.video.face.gaze.base.mass_in_box` on a partner's
        box) or ``store_heatmaps`` to keep them all.

        Args:
            video_path: Input video.
            boxes: Head boxes per frame id (``{frame_id: {person_id: box}}`` or a
                callable returning that for one frame); see
                :func:`boxes_from_tracks`.
            fps: Subsample to about this rate in Hz.  ``None`` (default) or a
                non-positive value such as ``-1`` uses every frame, i.e. the video's
                own rate.
                ``frame_ids`` in the result always refer to the original video.
            batch_size: Frames per forward pass.
            store_heatmaps: Also return the ``(N, 64, 64)`` heatmaps.
            reducers: Named callables computing extra per-row columns.
            chunk_frames: Frames per resumable chunk.
            chunk_dir: Directory for chunk files; ``None`` disables resuming.
            verbose: Log progress per chunk.
            **_kwargs: Forwarded to ``load_or_create``.

        Returns:
            Dict of CPU tensors: ``frame_ids (N,)``, ``person_ids (N,)``,
            ``gaze_points (N, 2)`` (argmax), ``inout (N,)`` when the variant has
            one, ``heatmaps`` if requested, and one entry per reducer.

        """
        reducers = reducers or {}
        chunk_path = None if chunk_dir is None else Path(chunk_dir)
        parts: list[dict[str, torch.Tensor]] = []
        with Video(video_path) as video:
            wanted = [f for f in self._sample_frame_ids(video, fps) if _frame_boxes(boxes, f)]
            for number, chunk in enumerate(batch_iterator(wanted, chunk_frames)):
                saved = None
                if chunk_path is not None:
                    key = self._chunk_key(chunk, boxes, store_heatmaps, reducers)
                    saved = chunk_path / f"chunk_{number:06d}_{key}.st"
                if saved is not None and saved.exists():
                    parts.append(load_file(str(saved)))
                    continue
                if verbose:
                    logger.info(f"Gaze chunk {number}: frames {chunk[0]}..{chunk[-1]}")
                rows = self._predict_rows(video, chunk, boxes, batch_size, store_heatmaps, reducers)
                if saved is not None:
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    save_file(rows, str(saved))
                parts.append(rows)
        if not parts:
            return self._empty_result(store_heatmaps, reducers)
        return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}

    def _chunk_key(
        self,
        frame_ids: list[int],
        boxes: BoxSource,
        store_heatmaps: bool,
        reducers: Mapping[str, Reducer],
    ) -> str:
        """Short digest of everything that determines a chunk's rows.

        Part of the chunk file name, so a ``chunk_dir`` reused after changing the
        variant, boxes, frames or outputs never serves stale rows.
        """
        per_frame = [(f, sorted(_frame_boxes(boxes, f).items())) for f in frame_ids]
        state = (self.variant, store_heatmaps, sorted(reducers), per_frame)
        return hashlib.sha1(repr(state).encode()).hexdigest()[:10]

    def _empty_result(
        self, store_heatmaps: bool, reducers: Mapping[str, Reducer]
    ) -> dict[str, torch.Tensor]:
        """Result for a video with no boxed frames."""
        result = {
            "frame_ids": torch.zeros(0, dtype=torch.long),
            "person_ids": torch.zeros(0, dtype=torch.long),
            "gaze_points": torch.zeros(0, 2),
        }
        if self.predicts_inout:
            result["inout"] = torch.zeros(0)
        if store_heatmaps:
            result["heatmaps"] = torch.zeros(0, HEATMAP_SIZE, HEATMAP_SIZE)
        result.update({name: torch.zeros(0) for name in reducers})
        return result
