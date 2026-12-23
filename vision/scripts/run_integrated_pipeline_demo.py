"""Integrated prototype pipeline: YOLO -> ByteTrack -> InsightFace -> Association -> Matching.

Note: Does NOT mark attendance. Temporary `track_id` values are never treated as
student identities. Database matching is optional (`--enable-db-match`) and requires
an explicit provisional `--threshold` to emit `"matched"` / `"unknown"` decisions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import psutil

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.association import TrackFaceAssociation, associate_faces_to_tracks  # noqa: E402
from vision.detection import YOLOPersonDetector  # noqa: E402
from vision.face_recognition import InsightFaceAnalyzer  # noqa: E402
from vision.matching import IdentityMatchResult, PgVectorIdentityMatcher  # noqa: E402
from vision.tracking import ByteTrackPersonTracker  # noqa: E402


def draw_overlay(
    frame: np.ndarray,
    associations: list[TrackFaceAssociation],
    matches: dict[int, IdentityMatchResult],
) -> np.ndarray:
    """Draw person boxes, ByteTrack IDs, face boxes, and identity status."""
    canvas = frame.copy()
    for assoc in associations:
        x1, y1, x2, y2 = map(int, assoc.person_bbox_xyxy)
        match = matches.get(assoc.track_id)
        if assoc.status == "ambiguous":
            color = (0, 165, 255)  # Orange
            label = f"T{assoc.track_id} | ambiguous"
        elif assoc.status == "no_face":
            color = (180, 180, 180)  # Gray
            label = f"T{assoc.track_id} | no_face"
        elif match is not None and match.decision == "matched":
            color = (0, 200, 120)  # Green
            label = f"T{assoc.track_id} | {match.registration_number} ({match.similarity:.2f})"
        elif match is not None and match.decision == "needs_review":
            color = (0, 215, 255)  # Yellow
            label = f"T{assoc.track_id} | review"
        elif match is not None and match.decision == "unknown":
            color = (60, 60, 230)  # Red
            label = f"T{assoc.track_id} | unknown"
        else:
            color = (255, 190, 0)  # Cyan-blue
            label = f"T{assoc.track_id} | unresolved"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )
        if assoc.face is not None:
            fx1, fy1, fx2, fy2 = map(int, assoc.face.bbox_xyxy)
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (255, 220, 80), 1)
    return canvas


def run_integrated_demo(
    source: str | int,
    *,
    yolo_model: Path = Path("vision/models/yolo11n.pt"),
    model_pack: str = "buffalo_l",
    output_path: Path | None = None,
    conf_threshold: float = 0.25,
    imgsz: int = 640,
    enable_db_match: bool = False,
    similarity_threshold: float | None = None,
    margin_threshold: float = 0.05,
    max_frames: int | None = None,
) -> dict[str, object]:
    proc = psutil.Process()
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    detector = YOLOPersonDetector(
        model_path=yolo_model,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
        device="cpu",
    )
    yolo_load_s = detector.load()

    tracker = ByteTrackPersonTracker()

    face_analyzer = InsightFaceAnalyzer(model_pack=model_pack, providers=["CPUExecutionProvider"])
    insightface_load_s = face_analyzer.load()

    matcher = (
        PgVectorIdentityMatcher(
            similarity_threshold=similarity_threshold,
            margin_threshold=margin_threshold,
        )
        if enable_db_match
        else None
    )

    rss_loaded_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
        )

    t_yolo, t_trk, t_face, t_assoc, t_match, t_total = [], [], [], [], [], []
    frames_processed = 0
    total_faces = 0
    total_tracks = 0
    status_counts: dict[str, int] = {}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and frames_processed >= max_frames:
                break

            t0 = time.perf_counter()
            dets = detector.detect(frame)
            t1 = time.perf_counter()
            tracks = tracker.update(frame, YOLOPersonDetector.to_tracker_array(dets))
            t2 = time.perf_counter()
            faces = face_analyzer.detect_and_embed(frame)
            t3 = time.perf_counter()
            associations = associate_faces_to_tracks(tracks, faces)
            t4 = time.perf_counter()

            matches: dict[int, IdentityMatchResult] = {}
            for assoc in associations:
                status_counts[assoc.status] = status_counts.get(assoc.status, 0) + 1
                if assoc.face is not None and assoc.face.embedding is not None and matcher is not None:
                    matches[assoc.track_id] = matcher.match(assoc.face.embedding)
                elif assoc.face is not None:
                    matches[assoc.track_id] = IdentityMatchResult(decision="unresolved")
            t5 = time.perf_counter()

            t_yolo.append((t1 - t0) * 1000.0)
            t_trk.append((t2 - t1) * 1000.0)
            t_face.append((t3 - t2) * 1000.0)
            t_assoc.append((t4 - t3) * 1000.0)
            t_match.append((t5 - t4) * 1000.0)
            t_total.append((t5 - t0) * 1000.0)
            total_faces += len(faces)
            total_tracks += len(tracks)

            if writer is not None:
                writer.write(draw_overlay(frame, associations, matches))
            frames_processed += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    rss_end_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    avg_total_ms = float(np.mean(t_total)) if t_total else 0.0
    return {
        "source": str(source),
        "frames_processed": frames_processed,
        "db_matching_enabled": enable_db_match,
        "similarity_threshold": similarity_threshold,
        "yolo_load_s": round(yolo_load_s, 2),
        "insightface_load_s": round(insightface_load_s, 2),
        "avg_yolo_ms": round(float(np.mean(t_yolo)), 2) if t_yolo else 0.0,
        "avg_bytetrack_ms": round(float(np.mean(t_trk)), 2) if t_trk else 0.0,
        "avg_insightface_ms": round(float(np.mean(t_face)), 2) if t_face else 0.0,
        "avg_association_ms": round(float(np.mean(t_assoc)), 2) if t_assoc else 0.0,
        "avg_matching_ms": round(float(np.mean(t_match)), 2) if t_match else 0.0,
        "avg_total_ms": round(avg_total_ms, 2),
        "avg_fps": round(1000.0 / avg_total_ms, 2) if avg_total_ms > 0 else 0.0,
        "total_tracks_seen": total_tracks,
        "total_faces_seen": total_faces,
        "association_status_counts": status_counts,
        "rss_start_mb": rss_start_mb,
        "rss_after_load_mb": rss_loaded_mb,
        "rss_end_mb": rss_end_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run integrated YOLO + ByteTrack + InsightFace demo.")
    parser.add_argument("--source", required=True, help="Video path, image path, or camera index.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--enable-db-match", action="store_true")
    parser.add_argument("--threshold", type=float, default=None, help="Provisional cosine similarity threshold.")
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    src: str | int = int(args.source) if args.source.isdigit() else args.source
    report = run_integrated_demo(
        src,
        output_path=args.output,
        enable_db_match=args.enable_db_match,
        similarity_threshold=args.threshold,
        margin_threshold=args.margin,
        max_frames=args.max_frames,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
