from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.capture import (  # noqa: E402
    FileVideoSource,
    FrameDecodeError,
    FramePacket,
    VideoFileNotFoundError,
    VideoOpenError,
    VideoSource,
    VideoSourceClosedError,
)


def _write_synthetic_video(path: Path, *, num_frames: int = 5, width: int = 320, height: int = 240, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), i * 40, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_file_video_source_valid_read_eof_and_metadata(tmp_path: Path):
    vid = tmp_path / "synthetic.mp4"
    _write_synthetic_video(vid, num_frames=5, width=320, height=240, fps=10.0)

    src = FileVideoSource(vid)
    assert isinstance(src, VideoSource)
    assert not src.is_open()
    with pytest.raises(VideoSourceClosedError):
        src.read()

    src.open()
    assert src.is_open()
    meta = src.metadata()
    assert meta.source_type == "file"
    assert meta.width == 320
    assert meta.height == 240
    assert meta.fps > 0
    assert meta.frame_count == 5

    packets: list[FramePacket] = []
    while True:
        pkt = src.read()
        if pkt is None:
            break
        packets.append(pkt)

    assert len(packets) == 5
    assert [p.frame_index for p in packets] == [0, 1, 2, 3, 4]
    assert all(p.width == 320 and p.height == 240 for p in packets)
    assert all(
        packets[i].capture_timestamp >= packets[i - 1].capture_timestamp
        for i in range(1, len(packets))
    )
    assert all(p.source_timestamp_ms is None or p.source_timestamp_ms >= 0.0 for p in packets)

    # Normal EOF returns None repeatedly
    assert src.read() is None

    src.release()
    assert not src.is_open()
    # Idempotent release
    src.release()
    with pytest.raises(VideoSourceClosedError):
        src.read()


def test_context_manager_cleanup(tmp_path: Path):
    vid = tmp_path / "ctx.mp4"
    _write_synthetic_video(vid, num_frames=2)

    with FileVideoSource(vid) as src:
        assert src.is_open()
        first = src.read()
        assert first is not None and first.frame_index == 0

    assert not src.is_open()


def test_missing_and_invalid_video_errors(tmp_path: Path):
    with pytest.raises(VideoFileNotFoundError):
        FileVideoSource(tmp_path / "does_not_exist.mp4").open()

    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a real video file")
    with pytest.raises(VideoOpenError):
        FileVideoSource(bad).open()


def test_corrupt_frame_raises_decode_error(tmp_path: Path):
    vid = tmp_path / "short.mp4"
    _write_synthetic_video(vid, num_frames=3)

    class _FailingCapture:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return False, None

        def release(self) -> None:
            pass

    with FileVideoSource(vid) as src:
        orig_cap = src._cap
        src._cap = _FailingCapture()
        try:
            with pytest.raises(FrameDecodeError):
                src.read()
        finally:
            src._cap = orig_cap
