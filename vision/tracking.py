"""Modular ByteTrack person-tracking adapter using Ultralytics BYTETracker.

Important domain rule:
    A `track_id` is a temporary within-session tracking identifier only.
    It must NEVER be treated as a confirmed student identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence

import numpy as np

from vision.detection import PersonDetection


@dataclass(frozen=True)
class TrackedPerson:
    """Single tracked person returned for a video frame."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0


class _DetectionBatch:
    """Minimal NumPy-backed container matching Ultralytics BYTETracker expectations."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def __getitem__(self, mask) -> "_DetectionBatch":
        return _DetectionBatch(self.xywh[mask], self.conf[mask], self.cls[mask])


def _empty_batch() -> _DetectionBatch:
    return _DetectionBatch(
        np.empty((0, 4), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
    )


def _xyxy_to_xywh(xyxy: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] rows to center-format [cx, cy, w, h]."""
    w = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0])
    h = np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
    cx = xyxy[:, 0] + w * 0.5
    cy = xyxy[:, 1] + h * 0.5
    return np.stack([cx, cy, w, h], axis=1).astype(np.float32)


def _coerce_detections(
    detections: Sequence[PersonDetection] | np.ndarray | None,
) -> _DetectionBatch:
    if detections is None:
        return _empty_batch()

    if isinstance(detections, np.ndarray):
        if detections.size == 0:
            return _empty_batch()
        if detections.ndim != 2 or detections.shape[1] < 6:
            raise ValueError(
                "Detection ndarray must have shape (N, 6): [x1, y1, x2, y2, conf, class_id]."
            )
        arr = detections.astype(np.float32, copy=False)
        return _DetectionBatch(
            xywh=_xyxy_to_xywh(arr[:, :4]),
            conf=arr[:, 4],
            cls=arr[:, 5],
        )

    if len(detections) == 0:
        return _empty_batch()

    xyxy = np.asarray([d.bbox_xyxy for d in detections], dtype=np.float32)
    conf = np.asarray([d.confidence for d in detections], dtype=np.float32)
    cls = np.asarray([float(d.class_id) for d in detections], dtype=np.float32)
    return _DetectionBatch(xywh=_xyxy_to_xywh(xyxy), conf=conf, cls=cls)


class ByteTrackPersonTracker:
    """Persistent within-session person tracker backed by Ultralytics BYTETracker."""

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
        frame_rate: int = 30,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.fuse_score = fuse_score
        self.frame_rate = frame_rate
        self._tracker = self._build_tracker()

    def _build_tracker(self):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=self.track_high_thresh,
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=self.new_track_thresh,
            track_buffer=self.track_buffer,
            match_thresh=self.match_thresh,
            fuse_score=self.fuse_score,
        )
        return BYTETracker(args)

    def reset(self) -> None:
        """Reset all track states and IDs when starting a new classroom session."""
        from ultralytics.trackers.basetrack import BaseTrack

        if hasattr(self._tracker, "reset"):
            self._tracker.reset()
        BaseTrack._count = 0
        self._tracker = self._build_tracker()

    def update(
        self,
        frame: np.ndarray | None,
        detections: Sequence[PersonDetection] | np.ndarray | None,
    ) -> list[TrackedPerson]:
        """Update tracker state for one frame and return active tracked persons.

        Safely returns `[]` on invalid/empty frames or empty detections without crashing.
        """
        batch = _coerce_detections(detections)
        raw_tracks = self._tracker.update(batch, img=frame)
        if raw_tracks is None or len(raw_tracks) == 0:
            return []

        tracked: list[TrackedPerson] = []
        for row in raw_tracks:
            # Row format: [x1, y1, x2, y2, track_id, score, cls, idx]
            tracked.append(
                TrackedPerson(
                    bbox_xyxy=(
                        float(row[0]),
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                    ),
                    track_id=int(row[4]),
                    confidence=float(row[5]),
                    class_id=int(row[6]),
                )
            )
        return tracked
