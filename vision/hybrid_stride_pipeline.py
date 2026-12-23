"""Stride-aware hybrid YOLO11 + ByteTrack + periodic InsightFace pipeline.

Preserves all existing vision modules untouched. Uses:
- YOLO11n + ByteTrack every frame for continuous person tracking (even when
  students look down and faces disappear).
- InsightFace (`allowed_modules=['detection', 'recognition']`) on a configurable
  frame stride (`recognition_stride`) for identity verification.
- Identity TTL expiration (`identity_ttl_frames`) so unverified identities do
  not persist indefinitely.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.association import associate_faces_to_tracks  # noqa: E402
from vision.detection import YOLOPersonDetector  # noqa: E402
from vision.face_first_tracking import FaceIdentityManager, TrackIdentityRecord  # noqa: E402
from vision.face_recognition import FaceDetection  # noqa: E402
from vision.matching import IdentityMatchResult  # noqa: E402
from vision.tracking import ByteTrackPersonTracker, TrackedPerson  # noqa: E402


def build_optimized_insightface(
    model_pack: str = "buffalo_l",
    *,
    det_size: tuple[int, int] = (640, 640),
    intra_op_threads: int = 0,
    inter_op_threads: int = 1,
):
    """Load InsightFace with only `detection` and `recognition` modules on CPU.

    `intra_op_threads=0` uses ONNX Runtime default; positive values cap CPU thread
    usage to reduce contention with PyTorch/YOLO in the same process.
    """
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    sess_opts = ort.SessionOptions()
    if intra_op_threads > 0:
        sess_opts.intra_op_num_threads = intra_op_threads
    if inter_op_threads > 0:
        sess_opts.inter_op_num_threads = inter_op_threads

    t0 = time.perf_counter()
    app = FaceAnalysis(
        name=model_pack,
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
        sess_options=sess_opts,
    )
    app.prepare(ctx_id=-1, det_size=det_size)
    load_s = time.perf_counter() - t0
    return app, load_s


def detect_and_embed_fast(
    app,
    frame: np.ndarray,
    *,
    min_det_score: float = 0.50,
    min_face_size: int = 30,
) -> tuple[list[FaceDetection], float, float]:
    """Run InsightFace detection and recognition separately, returning (faces, det_ms, rec_ms)."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return [], 0.0, 0.0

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
            x1, y1, x2, y2 = (float(c) for c in bbox)
            if score < min_det_score or min(x2 - x1, y2 - y1) < min_face_size:
                continue
            kps = kpss[i] if kpss is not None else None
            face_obj = Face(bbox=bbox, kps=kps, det_score=score)
            rec_model.get(frame, face_obj)
            emb = None
            if face_obj.normed_embedding is not None:
                vec = np.asarray(face_obj.normed_embedding, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-12:
                    emb = (vec / norm).tolist()
            faces.append(
                FaceDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    det_score=score,
                    embedding=emb,
                )
            )
    t2 = time.perf_counter()
    return faces, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


@dataclass
class FrameStepMetrics:
    yolo_ms: float
    track_ms: float
    face_det_ms: float
    face_rec_ms: float
    assoc_ms: float
    total_ms: float
    ran_recognition: bool
    num_tracks: int
    num_faces: int


class HybridStridePipeline:
    """Runs YOLO11 + ByteTrack every frame and InsightFace on a configurable stride."""

    def __init__(
        self,
        detector: YOLOPersonDetector,
        tracker: ByteTrackPersonTracker,
        insightface_app,
        *,
        recognition_stride: int = 5,
        identity_ttl_frames: int = 90,
        min_det_score: float = 0.50,
    ) -> None:
        if recognition_stride < 1:
            raise ValueError("recognition_stride must be >= 1.")
        self.detector = detector
        self.tracker = tracker
        self.insightface_app = insightface_app
        self.recognition_stride = recognition_stride
        self.identity_ttl_frames = identity_ttl_frames
        self.min_det_score = min_det_score
        self.identity_manager = FaceIdentityManager(min_consistent_matches=2)
        self._last_verified_frame: dict[int, int] = {}

    def reset(self) -> None:
        self.tracker.reset()
        self.identity_manager.reset()
        self._last_verified_frame.clear()

    def _expire_stale_identities(self, frame_index: int) -> None:
        for tid, rec in list(self.identity_manager.tracks.items()):
            last_f = self._last_verified_frame.get(tid)
            if (
                rec.state == "identified"
                and last_f is not None
                and (frame_index - last_f) > self.identity_ttl_frames
            ):
                rec.state = "temporarily_unidentified"
                rec.assigned_student_id = None
                rec.conflict_reason = "identity_ttl_expired"

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp: float,
        *,
        matcher=None,
    ) -> tuple[Sequence[TrackedPerson], dict[int, TrackIdentityRecord], FrameStepMetrics]:
        t0 = time.perf_counter()
        dets = self.detector.detect(frame)
        t1 = time.perf_counter()
        tracks = self.tracker.update(frame, YOLOPersonDetector.to_tracker_array(dets))
        t2 = time.perf_counter()

        ran_rec = (frame_index % self.recognition_stride == 0) and len(tracks) > 0
        faces: list[FaceDetection] = []
        face_det_ms = 0.0
        face_rec_ms = 0.0
        assoc_ms = 0.0

        if ran_rec:
            faces, face_det_ms, face_rec_ms = detect_and_embed_fast(
                self.insightface_app, frame, min_det_score=self.min_det_score
            )
            ta = time.perf_counter()
            associations = associate_faces_to_tracks(tracks, faces)
            for assoc in associations:
                match = None
                if assoc.face is not None and assoc.face.embedding is not None:
                    match = matcher.match(assoc.face.embedding) if matcher is not None else IdentityMatchResult("unresolved")
                    self._last_verified_frame[assoc.track_id] = frame_index
                self.identity_manager.update_track(
                    next(t for t in tracks if t.track_id == assoc.track_id),
                    match,
                    frame_index=frame_index,
                    timestamp=timestamp,
                )
            assoc_ms = (time.perf_counter() - ta) * 1000.0
        else:
            for trk in tracks:
                # Keep existing track state alive without inventing a new identity
                if trk.track_id not in self.identity_manager.tracks:
                    self.identity_manager.update_track(
                        trk, None, frame_index=frame_index, timestamp=timestamp
                    )

        self._expire_stale_identities(frame_index)
        t_end = time.perf_counter()

        metrics = FrameStepMetrics(
            yolo_ms=(t1 - t0) * 1000.0,
            track_ms=(t2 - t1) * 1000.0,
            face_det_ms=face_det_ms,
            face_rec_ms=face_rec_ms,
            assoc_ms=assoc_ms,
            total_ms=(t_end - t0) * 1000.0,
            ran_recognition=ran_rec,
            num_tracks=len(tracks),
            num_faces=len(faces),
        )
        return tracks, self.identity_manager.tracks, metrics
