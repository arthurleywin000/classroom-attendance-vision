"""YOLO11 + ByteTrack person tracking pipeline demo (no face recognition).

Reads a video file or webcam stream, detects people with `YOLOPersonDetector`,
tracks them with `ByteTrackPersonTracker`, optionally writes an annotated output
video, and prints JSON latency/tracking summary metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.detection import YOLOPersonDetector  # noqa: E402
from vision.tracking import ByteTrackPersonTracker, TrackedPerson  # noqa: E402


def draw_tracks(frame: np.ndarray, tracks: list[TrackedPerson]) -> np.ndarray:
    """Render bounding boxes and temporary track IDs onto a copy of `frame`."""
    canvas = frame.copy()
    for t in tracks:
        x1, y1, x2, y2 = map(int, t.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 120), 2)
        label = f"ID {t.track_id} {t.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 120),
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_pipeline(
    source: str | int,
    *,
    model_path: Path = Path("vision/models/yolo11n.pt"),
    output_path: Path | None = None,
    conf_threshold: float = 0.25,
    imgsz: int = 640,
    max_frames: int | None = None,
) -> dict[str, object]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps_in, (width, height))

    detector = YOLOPersonDetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
        device="cpu",
    )
    load_sec = detector.load()
    tracker = ByteTrackPersonTracker(frame_rate=max(1, int(round(fps_in))))

    det_times_ms: list[float] = []
    trk_times_ms: list[float] = []
    total_times_ms: list[float] = []
    unique_ids: set[int] = set()
    per_frame_counts: list[int] = []
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            t_start = time.perf_counter()
            detections = detector.detect(frame)
            t_det = time.perf_counter()
            det_array = YOLOPersonDetector.to_tracker_array(detections)
            tracks = tracker.update(frame, det_array)
            t_end = time.perf_counter()

            det_times_ms.append((t_det - t_start) * 1000.0)
            trk_times_ms.append((t_end - t_det) * 1000.0)
            total_times_ms.append((t_end - t_start) * 1000.0)
            unique_ids.update(t.track_id for t in tracks)
            per_frame_counts.append(len(tracks))

            if writer is not None:
                writer.write(draw_tracks(frame, tracks))
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    avg_total_ms = float(np.mean(total_times_ms)) if total_times_ms else 0.0
    return {
        "source": str(source),
        "frames_processed": frame_idx,
        "detector_load_seconds": round(load_sec, 2),
        "avg_detection_ms": round(float(np.mean(det_times_ms)), 2) if det_times_ms else 0.0,
        "avg_tracking_ms": round(float(np.mean(trk_times_ms)), 2) if trk_times_ms else 0.0,
        "avg_total_ms": round(avg_total_ms, 2),
        "avg_fps": round(1000.0 / avg_total_ms, 2) if avg_total_ms > 0 else 0.0,
        "unique_track_ids": sorted(unique_ids),
        "num_unique_track_ids": len(unique_ids),
        "avg_tracks_per_frame": round(float(np.mean(per_frame_counts)), 2) if per_frame_counts else 0.0,
        "output_video": str(output_path) if output_path is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO11 + ByteTrack person tracking demo.")
    parser.add_argument("--video", type=str, required=True, help="Video path or camera index (e.g. 0).")
    parser.add_argument("--model", type=Path, default=Path("vision/models/yolo11n.pt"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    source: str | int = int(args.video) if args.video.isdigit() else args.video
    report = run_pipeline(
        source,
        model_path=args.model,
        output_path=args.output,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        max_frames=args.max_frames,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
