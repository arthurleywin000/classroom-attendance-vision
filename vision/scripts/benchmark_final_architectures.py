"""Benchmark architectures A-D and recognition strides (1, 5, 10, 15) on CPU.

Uses a 15-frame synthetic smoke sequence built from Ultralytics' bundled
`zidane.jpg` (1280x720, 2 real faces) with a 2-frame blank gap at frames 7-8.
Clearly separated from real overhead classroom evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import psutil
from ultralytics.utils import ASSETS

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.detection import YOLOPersonDetector  # noqa: E402
from vision.face_first_tracking import FaceFirstTracker, FaceIdentityManager  # noqa: E402
from vision.hybrid_stride_pipeline import (  # noqa: E402
    HybridStridePipeline,
    build_optimized_insightface,
    detect_and_embed_fast,
)
from vision.matching import IdentityMatchResult  # noqa: E402
from vision.tracking import ByteTrackPersonTracker, TrackedPerson  # noqa: E402


def _verify_identity_ttl_unit() -> bool:
    """Verify confirmed identities expire after identity_ttl_frames without re-verification."""
    from vision.tracking import ByteTrackPersonTracker

    class _DummyDet:
        def detect(self, frame):
            return []

    pipe = HybridStridePipeline(
        _DummyDet(),  # type: ignore[arg-type]
        ByteTrackPersonTracker(),
        None,
        recognition_stride=5,
        identity_ttl_frames=3,
    )
    t1 = TrackedPerson(track_id=1, bbox_xyxy=(10, 10, 100, 200), confidence=0.9)
    pipe.identity_manager.update_track(t1, IdentityMatchResult("matched", "s1", "R1", "A", 0.8), frame_index=0, timestamp=0.0)
    pipe.identity_manager.update_track(t1, IdentityMatchResult("matched", "s1", "R1", "A", 0.82), frame_index=1, timestamp=0.1)
    pipe._last_verified_frame[1] = 1
    assert pipe.identity_manager.tracks[1].state == "identified"
    pipe._expire_stale_identities(frame_index=5)
    assert pipe.identity_manager.tracks[1].state == "temporarily_unidentified"
    assert pipe.identity_manager.tracks[1].assigned_student_id is None
    return True


def _summarize_hybrid(name: str, metrics_list, unique_ids: set[int]) -> dict[str, object]:
    avg_total = float(np.mean([m.total_ms for m in metrics_list]))
    return {
        "architecture": name,
        "frames": len(metrics_list),
        "rec_frames_run": sum(1 for m in metrics_list if m.ran_recognition),
        "avg_yolo_ms": round(float(np.mean([m.yolo_ms for m in metrics_list])), 2),
        "avg_track_ms": round(float(np.mean([m.track_ms for m in metrics_list])), 2),
        "avg_face_det_ms": round(float(np.mean([m.face_det_ms for m in metrics_list])), 2),
        "avg_face_rec_ms": round(float(np.mean([m.face_rec_ms for m in metrics_list])), 2),
        "avg_assoc_ms": round(float(np.mean([m.assoc_ms for m in metrics_list])), 2),
        "avg_total_ms": round(avg_total, 2),
        "avg_fps": round(1000.0 / avg_total, 2) if avg_total > 0 else 0.0,
        "unique_track_ids": sorted(unique_ids),
    }


def main() -> None:
    ttl_ok = _verify_identity_ttl_unit()
    proc = psutil.Process()
    rss_start = round(proc.memory_info().rss / (1024 * 1024), 2)

    # Load YOLO11n + optimized InsightFace (detection + recognition only)
    detector = YOLOPersonDetector(model_path=Path("vision/models/yolo11n.pt"), imgsz=640, device="cpu")
    yolo_load_s = detector.load()

    if_app_640, if_load_640 = build_optimized_insightface(
        "buffalo_l", det_size=(640, 640), intra_op_threads=4, inter_op_threads=1
    )
    rss_loaded = round(proc.memory_info().rss / (1024 * 1024), 2)

    zidane = cv2.imread(str(ASSETS / "zidane.jpg"))
    assert zidane is not None
    # 15 frames with 2-frame blank gap at frames 7-8
    frames = [np.zeros_like(zidane) if i in (7, 8) else zidane for i in range(15)]

    results: list[dict[str, object]] = []

    # A. InsightFace only (det_size=640, intra_op=4)
    a_det, a_rec = [], []
    for f in frames:
        _, d_ms, r_ms = detect_and_embed_fast(if_app_640, f)
        a_det.append(d_ms)
        a_rec.append(r_ms)
    a_tot = [d + r for d, r in zip(a_det, a_rec)]
    results.append(
        {
            "architecture": "A_insightface_only_640_t4",
            "frames": len(frames),
            "avg_face_det_ms": round(float(np.mean(a_det)), 2),
            "avg_face_rec_ms": round(float(np.mean(a_rec)), 2),
            "avg_total_ms": round(float(np.mean(a_tot)), 2),
            "avg_fps": round(1000.0 / float(np.mean(a_tot)), 2),
        }
    )

    # B. InsightFace + ByteTrack (every frame)
    ft = FaceFirstTracker()
    fm = FaceIdentityManager()
    b_det, b_rec, b_trk = [], [], []
    b_ids: set[int] = set()
    for idx, f in enumerate(frames):
        faces, d_ms, r_ms = detect_and_embed_fast(if_app_640, f)
        t0 = time.perf_counter()
        pairs = ft.update(f, faces)
        for trk, _ in pairs:
            b_ids.add(trk.track_id)
            fm.update_track(trk, None, frame_index=idx, timestamp=idx * 0.1)
        b_trk.append((time.perf_counter() - t0) * 1000.0)
        b_det.append(d_ms)
        b_rec.append(r_ms)
    b_tot = [d + r + t for d, r, t in zip(b_det, b_rec, b_trk)]
    results.append(
        {
            "architecture": "B_insightface_plus_bytetrack_640_t4",
            "frames": len(frames),
            "avg_face_det_ms": round(float(np.mean(b_det)), 2),
            "avg_face_rec_ms": round(float(np.mean(b_rec)), 2),
            "avg_track_ms": round(float(np.mean(b_trk)), 2),
            "avg_total_ms": round(float(np.mean(b_tot)), 2),
            "avg_fps": round(1000.0 / float(np.mean(b_tot)), 2),
            "unique_track_ids": sorted(b_ids),
        }
    )

    # C & D. YOLO11n + ByteTrack + periodic InsightFace (stride = 1, 5, 10, 15)
    for stride in (1, 5, 10, 15):
        pipe = HybridStridePipeline(
            detector,
            ByteTrackPersonTracker(),
            if_app_640,
            recognition_stride=stride,
            identity_ttl_frames=90,
        )
        m_list = []
        u_ids: set[int] = set()
        for idx, f in enumerate(frames):
            tracks, _, m = pipe.process_frame(f, idx, idx * 0.1)
            u_ids.update(t.track_id for t in tracks)
            m_list.append(m)
        label = (
            "C_hybrid_yolo_bytetrack_if_stride_1"
            if stride == 1
            else f"D_hybrid_yolo_bytetrack_if_stride_{stride}"
        )
        results.append(_summarize_hybrid(label, m_list, u_ids))

    rss_end = round(proc.memory_info().rss / (1024 * 1024), 2)
    print(
        json.dumps(
            {
                "identity_ttl_unit_test": ttl_ok,
                "yolo_load_s": round(yolo_load_s, 2),
                "insightface_load_640_t4_s": round(if_load_640, 2),
                "rss_start_mb": rss_start,
                "rss_after_load_mb": rss_loaded,
                "rss_end_mb": rss_end,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
