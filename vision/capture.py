"""Reusable video-source abstraction for the classroom attendance system.

Implements `VideoSource` Protocol, `FramePacket`, `VideoMetadata`, and
`FileVideoSource` (backed by OpenCV `VideoCapture`). Designed so webcam and
RTSP stream adapters can be added later without changing the session runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Protocol, runtime_checkable

import cv2
import numpy as np


class VideoCaptureError(RuntimeError):
    """Base error for video-source operations."""


class VideoFileNotFoundError(VideoCaptureError, FileNotFoundError):
    """Raised when a configured local video file does not exist."""


class VideoOpenError(VideoCaptureError):
    """Raised when a video source cannot be opened or is unsupported."""


class FrameDecodeError(VideoCaptureError):
    """Raised when an open video source returns an unreadable or corrupt frame."""


class VideoSourceClosedError(VideoCaptureError):
    """Raised when attempting to read from a closed or unreleased video source."""


@dataclass(frozen=True)
class VideoMetadata:
    """Static metadata describing an opened video source."""

    source: str
    source_type: str  # "file" | "webcam" | "rtsp"
    width: int
    height: int
    fps: float
    frame_count: int | None
    backend_name: str | None = None


@dataclass(frozen=True)
class FramePacket:
    """Structured video frame emitted by a `VideoSource`."""

    frame: np.ndarray
    frame_index: int
    capture_timestamp: float
    source_timestamp_ms: float | None
    width: int
    height: int


@runtime_checkable
class VideoSource(Protocol):
    """Common interface for recorded files, webcams, and RTSP streams."""

    def open(self) -> None: ...
    def read(self) -> FramePacket | None: ...
    def is_open(self) -> bool: ...
    def release(self) -> None: ...
    def metadata(self) -> VideoMetadata: ...
    def __enter__(self) -> "VideoSource": ...
    def __exit__(self, exc_type, exc, tb) -> None: ...


class FileVideoSource:
    """OpenCV `VideoCapture` adapter for local recorded video files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._cap: cv2.VideoCapture | None = None
        self._frame_index: int = 0
        self._metadata: VideoMetadata | None = None

    def open(self) -> None:
        """Validate path availability and open the video file."""
        if self._cap is not None and self._cap.isOpened():
            return
        if not self.path.exists() or not self.path.is_file():
            raise VideoFileNotFoundError(f"Video file not found: {self.path}")

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise VideoOpenError(f"Could not open video file (unsupported or corrupt): {self.path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_count = raw_count if raw_count > 0 else None
        backend_name = None
        try:
            backend_name = cap.getBackendName()
        except Exception:
            backend_name = None

        if width <= 0 or height <= 0:
            cap.release()
            raise VideoOpenError(f"Video has invalid dimensions ({width}x{height}): {self.path}")

        self._cap = cap
        self._frame_index = 0
        self._metadata = VideoMetadata(
            source=str(self.path),
            source_type="file",
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            backend_name=backend_name,
        )

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def metadata(self) -> VideoMetadata:
        if self._metadata is None:
            raise VideoSourceClosedError("Video source is not open.")
        return self._metadata

    def read(self) -> FramePacket | None:
        """Read the next frame packet.

        Returns `None` on normal EOF. Raises `VideoSourceClosedError` if closed,
        or `FrameDecodeError` if a frame cannot be decoded or is empty/invalid.
        """
        if not self.is_open() or self._cap is None or self._metadata is None:
            raise VideoSourceClosedError("Cannot read from a closed video source.")

        meta = self._metadata
        ok, frame = self._cap.read()
        if not ok:
            # Normal EOF: at/after reported frame_count, or frame_count unknown.
            if meta.frame_count is None or self._frame_index >= meta.frame_count:
                return None
            # Premature read failure before expected EOF indicates a corrupt/truncated stream.
            raise FrameDecodeError(
                f"Failed to decode frame {self._frame_index} (expected {meta.frame_count} frames)."
            )

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            raise FrameDecodeError(f"Decoded frame {self._frame_index} is empty or invalid.")

        raw_pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        source_ts_ms = raw_pos_ms if raw_pos_ms >= 0.0 else None
        h, w = frame.shape[:2]

        packet = FramePacket(
            frame=frame,
            frame_index=self._frame_index,
            capture_timestamp=time.monotonic(),
            source_timestamp_ms=source_ts_ms,
            width=int(w),
            height=int(h),
        )
        self._frame_index += 1
        return packet

    def release(self) -> None:
        """Release underlying OpenCV capture resources safely (idempotent)."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def __enter__(self) -> "FileVideoSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
