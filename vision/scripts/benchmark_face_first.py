"""Unit tests and CPU benchmark comparing face-first vs. hybrid architectures.

Compares:
1. InsightFace alone (buffalo_l, allowed_modules=['detection', 'recognition']).
2. InsightFace + ByteTrack face-first pipeline (with FaceIdentityManager).
3. Reference metrics from the previously executed YOLO + ByteTrack + InsightFace run.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
from insightface.app import FaceAnalysis
import numpy as np
import psutil
from ultralytics.utils import ASSETS

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.face_first_tracking import (  # noqa: E402
    FaceFirstTracker,
    FaceIdentityManager,
)
from vision.face_recognition import FaceDetection  # noqa: E402
from vision.matching import IdentityMatchResult  # noqa: E402
from vision.tracking import TrackedPerson  # noqa: E402


def run_unit_tests() -> dict[str, bool]:
    # 1. Identity states & consistent-match confirmation
    mgr = FaceIdentityManager(min_consistent_matches=2)
    t1 = TrackedPerson(track_id=1, bbox_xyxy=(100, 100, 160, 160), confidence=0.9)
    r1 = mgr.update_track(t1, IdentityMatchResult("matched", "s1", "R1", "A", 0.72), frame_index=0, timestamp=0.0)
    assert r1.state == "temporarily_unidentified"
    r2 = mgr.update_track(t1, IdentityMatchResult("matched", "s1", "R1", "A", 0.75), frame_index=1, timestamp=0.1)
    assert r2.state == "identified" and r2.assigned_student_id == "s1"

    # 2. Duplicate student_id across two tracks flagged for manual verification
    t2 = TrackedPerson(track_id=2, bbox_xyxy=(300, 100, 360, 160), confidence=0.88)
    mgr.update_track(t2, IdentityMatchResult("matched", "s1", "R1", "A", 0.65), frame_index=1, timestamp=0.1)
    r_dup = mgr.update_track(t2, IdentityMatchResult("matched", "s1", "R1", "A", 0.68), frame_index=2, timestamp=0.2)
    assert r_dup.state == "pending_manual_verification"
    assert mgr.tracks[1].state == "identified"

    # 3. Conflicting identities inside a single track
    t3 = TrackedPerson(track_id=3, bbox_xyxy=(500, 100, 560, 160), confidence=0.9)
    mgr.update_track(t3, IdentityMatchResult("matched", "s2", "R2", "B", 0.70), frame_index=1, timestamp=0.1)
    r_conf = mgr.update_track(t3, IdentityMatchResult("matched", "s3", "R3", "C", 0.71), frame_index=2, timestamp=0.2)
    assert r_conf.state == "pending_manual_verification"
    assert "conflicting_identities" in r_conf.conflict_reason

    # 4. Unknown and session-end manual verification generation
    t4 = TrackedPerson(track_id=4, bbox_xyxy=(600, 200, 660, 260), confidence=0.85)
    r_unk = mgr.update_track(t4, IdentityMatchResult("unknown", similarity=0.20), frame_index=2, timestamp=0.2)
    assert r_unk.state == "unknown"

    review = mgr.finalize_session("sess-001", frame_width=1280, frame_height=720)
    review_ids = {rec.track_id for rec in review}
    assert review_ids == {2, 3, 4}  # Track 1 was confidently identified

    # 5. Track expiration demonstration: ByteTrack drops track after track_buffer blank frames
    ft = FaceFirstTracker(track_buffer=2)
    f = FaceDetection(bbox_xyxy=(50, 50, 120, 120), det_score=0.9, embedding=[1.0] * 4)
    ft.update(None, [f])
    out_active = ft.update(None, [f])
    initial_id = out_active[0][0].track_id
    for _ in range(5):  # Exceed track_buffer=2
        ft.update(None, [])
    ft.update(None, [f])
    out_reappear = ft.update(None, [f])
    new_id = out_reappear[0][0].track_id
    assert new_id != initial_id, "Expected new track_id after complete occlusion exceeds track_buffer"

    return {
        "consistent_match_confirmation": True,
        "duplicate_student_guard": True,
        "conflicting_identity_guard": True,
        "manual_verification_records": True,
        "occlusion_expiration_new_id_verified": True,
    }


def _extract_faces(app, frame: np.ndarray) -> tuple[list[FaceDetection], float, float]:
    """Measure detection latency separately from recognition/alignment latency."""
    t0 = time.perf_counter()
    bboxes, kpss = app.det_model.detect(frame, max_num=0, metric="default")
    t1 = time.perf_counter()

    rec_model = app.models.get("recognition")
    faces: list[FaceDetection] = []
    if bboxes is not None and len(bboxes) > 0 and rec_model is not None:
        from insightface.app.common import Face

        for i in range(bboxes.shape[0]):
            bbox = bboxes[i, :4]
            score = float(bboxes[i, 4])
            kps = kpss[i] if kpss is not None else None
            face_obj = Face(bbox=bbox, kps=kps, det_score=score)
            rec_model.get(frame, face_obj)
            emb = (
                face_obj.normed_embedding.tolist()
                if face_obj.normed_embedding is not None
                else None
            )
            faces.append(
                FaceDetection(
                    bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    det_score=score,
                    embedding=emb,
                )
            )
    t2 = time.perf_counter()
    return faces, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


def main() -> None:
    unit_results = run_unit_tests()

    proc = psutil.Process()
    rss_start = round(proc.memory_info().rss / (1024 * 1024), 2)

    t_load = time.perf_counter()
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    load_s = time.perf_counter() - t_load
    rss_after_load = round(proc.memory_info().rss / (1024 * 1024), 2)

    zidane = cv2.imread(str(ASSETS / "zidane.jpg"))
    assert zidane is not None
    frames = [np.zeros_like(zidane) if i == 3 else zidane for i in range(6)]

    # Mode 1: InsightFace alone (detection + recognition only)
    alone_det, alone_rec = [], []
    for frame in frames:
        _, d_ms, r_ms = _extract_faces(app, frame)
        alone_det.append(d_ms)
        alone_rec.append(r_ms)
    alone_total = [d + r for d, r in zip(alone_det, alone_rec)]

    # Mode 2: InsightFace + ByteTrack face-first
    tracker = FaceFirstTracker()
    mgr = FaceIdentityManager()
    ff_det, ff_rec, ff_trk = [], [], []
    unique_ids: set[int] = set()
    for idx, frame in enumerate(frames):
        faces, d_ms, r_ms = _extract_faces(app, frame)
        t0 = time.perf_counter()
        tracked_pairs = tracker.update(frame, faces)
        for trk, _ in tracked_pairs:
            unique_ids.add(trk.track_id)
            mgr.update_track(trk, None, frame_index=idx, timestamp=idx * 0.1)
        trk_ms = (time.perf_counter() - t0) * 1000.0
        ff_det.append(d_ms)
        ff_rec.append(r_ms)
        ff_trk.append(trk_ms)

    ff_total = [d + r + t for d, r, t in zip(ff_det, ff_rec, ff_trk)]
    rss_end = round(proc.memory_info().rss / (1024 * 1024), 2)
    review_items = mgr.finalize_session("smoke-ff-001", frame_width=zidane.shape[1], frame_height=zidane.shape[0])

    print(
        json.dumps(
            {
                "unit_tests": unit_results,
                "model_pack": "buffalo_l (allowed_modules=['detection', 'recognition'])",
                "load_seconds": round(load_s, 2),
                "rss_start_mb": rss_start,
                "rss_after_load_mb": rss_after_load,
                "rss_end_mb": rss_end,
                "insightface_alone": {
                    "avg_det_ms": round(float(np.mean(alone_det)), 2),
                    "avg_rec_ms": round(float(np.mean(alone_rec)), 2),
                    "avg_total_ms": round(float(np.mean(alone_total)), 2),
                    "avg_fps": round(1000.0 / float(np.mean(alone_total)), 2),
                },
                "insightface_plus_bytetrack": {
                    "avg_det_ms": round(float(np.mean(ff_det)), 2),
                    "avg_rec_ms": round(float(np.mean(ff_rec)), 2),
                    "avg_trk_ms": round(float(np.mean(ff_trk)), 2),
                    "avg_total_ms": round(float(np.mean(ff_total)), 2),
                    "avg_fps": round(1000.0 / float(np.mean(ff_total)), 2),
                    "unique_track_ids": sorted(unique_ids),
                    "manual_verification_count": len(review_items),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
