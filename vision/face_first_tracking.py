"""Face-first tracking, identity state management, and manual verification records.

Prototype module — does NOT modify existing YOLO, ByteTrack, or database schemas.
Reuses `ByteTrackPersonTracker` to track InsightFace face bounding boxes directly.

Identity states:
- identified
- temporarily_unidentified
- unknown
- pending_manual_verification
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

from vision.face_recognition import FaceDetection
from vision.matching import IdentityMatchResult
from vision.tracking import ByteTrackPersonTracker, TrackedPerson

IdentityState = Literal[
    "identified",
    "temporarily_unidentified",
    "unknown",
    "pending_manual_verification",
]


@dataclass(frozen=True)
class ManualVerificationRecord:
    """Design-stage manual verification record (not yet persisted to DB).

    Note: `approx_position_xy` is contextual location evidence only and must
    NEVER be used alone to assign a student identity.
    """

    session_id: str
    track_id: int
    approx_position_xy: tuple[float, float]
    first_seen_ts: float
    last_seen_ts: float
    evidence_frame_indices: tuple[int, ...]
    recognition_status: IdentityState
    teacher_verification_status: str = "pending"
    candidate_student_id: str | None = None
    reason: str = ""


@dataclass
class TrackIdentityRecord:
    """Mutable identity history for a single temporary face track."""

    track_id: int
    first_seen_ts: float
    last_seen_ts: float
    last_bbox_xyxy: tuple[float, float, float, float]
    frame_indices: list[int] = field(default_factory=list)
    observations: list[IdentityMatchResult] = field(default_factory=list)
    state: IdentityState = "temporarily_unidentified"
    assigned_student_id: str | None = None
    best_similarity: float | None = None
    conflict_reason: str = ""


def faces_to_tracker_array(faces: Sequence[FaceDetection]) -> np.ndarray:
    """Convert InsightFace detections into ByteTrack's (N, 6) ndarray format."""
    if not faces:
        return np.empty((0, 6), dtype=np.float32)
    return np.asarray(
        [(*f.bbox_xyxy, f.det_score, 0.0) for f in faces],
        dtype=np.float32,
    )


def _match_track_to_face(
    track_box: tuple[float, float, float, float],
    faces: Sequence[FaceDetection],
    min_iou: float = 0.30,
) -> FaceDetection | None:
    """Associate a ByteTrack face box back to the originating FaceDetection via IoU."""
    tx1, ty1, tx2, ty2 = track_box
    ta = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
    if ta <= 0.0:
        return None
    best_face = None
    best_iou = min_iou
    for face in faces:
        fx1, fy1, fx2, fy2 = face.bbox_xyxy
        fa = max(0.0, fx2 - fx1) * max(0.0, fy2 - fy1)
        if fa <= 0.0:
            continue
        ix1, iy1 = max(tx1, fx1), max(ty1, fy1)
        ix2, iy2 = min(tx2, fx2), min(ty2, fy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = ta + fa - inter
        iou = inter / union if union > 0 else 0.0
        if iou >= best_iou:
            best_iou = iou
            best_face = face
    return best_face


class FaceFirstTracker:
    """Adapts ByteTrack to track InsightFace face bounding boxes."""

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
    ) -> None:
        self._tracker = ByteTrackPersonTracker(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
        )

    def reset(self) -> None:
        self._tracker.reset()

    def update(
        self,
        frame: np.ndarray | None,
        faces: Sequence[FaceDetection],
    ) -> list[tuple[TrackedPerson, FaceDetection | None]]:
        det_arr = faces_to_tracker_array(faces)
        tracks = self._tracker.update(frame, det_arr)
        return [(t, _match_track_to_face(t.bbox_xyxy, faces)) for t in tracks]


class FaceIdentityManager:
    """Maintains identity history, prevents conflicts/duplicates, and creates review items."""

    def __init__(
        self,
        *,
        min_consistent_matches: int = 2,
        max_evidence_frames: int = 5,
    ) -> None:
        self.min_consistent_matches = min_consistent_matches
        self.max_evidence_frames = max_evidence_frames
        self.tracks: dict[int, TrackIdentityRecord] = {}

    def reset(self) -> None:
        self.tracks.clear()

    def update_track(
        self,
        track: TrackedPerson,
        match: IdentityMatchResult | None,
        *,
        frame_index: int,
        timestamp: float,
    ) -> TrackIdentityRecord:
        rec = self.tracks.get(track.track_id)
        if rec is None:
            rec = TrackIdentityRecord(
                track_id=track.track_id,
                first_seen_ts=timestamp,
                last_seen_ts=timestamp,
                last_bbox_xyxy=track.bbox_xyxy,
            )
            self.tracks[track.track_id] = rec
        else:
            rec.last_seen_ts = timestamp
            rec.last_bbox_xyxy = track.bbox_xyxy

        if len(rec.frame_indices) < self.max_evidence_frames:
            rec.frame_indices.append(frame_index)

        if match is None or match.decision == "unresolved":
            if rec.state != "identified":
                rec.state = "temporarily_unidentified"
            return rec

        rec.observations.append(match)
        if match.decision == "matched" and match.student_id is not None:
            matched_ids = [
                o.student_id
                for o in rec.observations
                if o.decision == "matched" and o.student_id is not None
            ]
            unique_ids = set(matched_ids)
            if len(unique_ids) > 1:
                rec.state = "pending_manual_verification"
                rec.assigned_student_id = None
                rec.conflict_reason = f"conflicting_identities:{sorted(unique_ids)}"
            elif len(matched_ids) >= self.min_consistent_matches:
                # Guard against duplicate student_id claimed by another track
                sim = match.similarity or 0.0
                duplicate_other = next(
                    (
                        other
                        for tid, other in self.tracks.items()
                        if tid != rec.track_id
                        and other.state == "identified"
                        and other.assigned_student_id == match.student_id
                    ),
                    None,
                )
                if duplicate_other is not None:
                    other_sim = duplicate_other.best_similarity or 0.0
                    if sim > other_sim:
                        duplicate_other.state = "pending_manual_verification"
                        duplicate_other.assigned_student_id = None
                        duplicate_other.conflict_reason = (
                            f"duplicate_student_claimed_by_track_{rec.track_id}"
                        )
                        rec.state = "identified"
                        rec.assigned_student_id = match.student_id
                        rec.best_similarity = sim
                        rec.conflict_reason = ""
                    else:
                        rec.state = "pending_manual_verification"
                        rec.assigned_student_id = None
                        rec.conflict_reason = (
                            f"duplicate_student_claimed_by_track_{duplicate_other.track_id}"
                        )
                else:
                    rec.state = "identified"
                    rec.assigned_student_id = match.student_id
                    rec.best_similarity = max(rec.best_similarity or 0.0, sim)
                    rec.conflict_reason = ""
            else:
                rec.state = "temporarily_unidentified"
        elif match.decision == "needs_review":
            if rec.state != "identified":
                rec.state = "pending_manual_verification"
                rec.conflict_reason = "ambiguous_similarity_margin"
        elif match.decision == "unknown":
            if rec.state not in ("identified", "pending_manual_verification"):
                rec.state = "unknown"
        return rec

    def finalize_session(
        self,
        session_id: str,
        *,
        frame_width: int,
        frame_height: int,
    ) -> list[ManualVerificationRecord]:
        """Generate manual verification records for tracks not confidently identified."""
        records: list[ManualVerificationRecord] = []
        fw = max(1.0, float(frame_width))
        fh = max(1.0, float(frame_height))
        for rec in sorted(self.tracks.values(), key=lambda r: r.track_id):
            if rec.state == "identified":
                continue
            x1, y1, x2, y2 = rec.last_bbox_xyxy
            norm_pos = (round(((x1 + x2) * 0.5) / fw, 4), round(((y1 + y2) * 0.5) / fh, 4))
            final_status: IdentityState = (
                "pending_manual_verification"
                if rec.state == "temporarily_unidentified"
                else rec.state
            )
            records.append(
                ManualVerificationRecord(
                    session_id=session_id,
                    track_id=rec.track_id,
                    approx_position_xy=norm_pos,
                    first_seen_ts=rec.first_seen_ts,
                    last_seen_ts=rec.last_seen_ts,
                    evidence_frame_indices=tuple(rec.frame_indices),
                    recognition_status=final_status,
                    teacher_verification_status="pending",
                    candidate_student_id=rec.assigned_student_id,
                    reason=rec.conflict_reason or "identity_not_established_by_session_end",
                )
            )
        return records
