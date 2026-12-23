"""Temporal attendance estimation module (decoupled from DB & face recognition).

Separates *identity* (who is this?) from *presence* (were they reliably present
across the session?). A single recognition event NEVER establishes attendance.
Institutional attendance thresholds are deliberately NOT hard-coded: if
`min_presence_duration_s` and `min_presence_ratio` are both `None`, finalized
tracks with confirmed identity remain `pending_manual_verification` until a
policy is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

AttendanceState = Literal[
    "unidentified",
    "temporarily_unidentified",
    "identified",
    "presence_confirmed",
    "pending_manual_verification",
    "absent",
    "rejected",
]


@dataclass(frozen=True)
class AttendancePolicy:
    """Configurable session-level attendance policy (no hard-coded institutional rules)."""

    min_consistent_matches: int = 2
    min_presence_duration_s: float | None = None
    min_presence_ratio: float | None = None
    session_duration_s: float | None = None
    max_gap_s: float = 5.0
    track_ttl_s: float = 15.0


@dataclass(frozen=True)
class ObservationEvent:
    """Single frame-level observation emitted by the hybrid vision pipeline."""

    track_id: int
    timestamp: float
    bbox_xyxy: tuple[float, float, float, float]
    frame_width: int
    frame_height: int
    student_id: str | None = None
    confidence: float | None = None
    identity_decision: str = "unresolved"  # matched | unknown | needs_review | unresolved
    association_status: str = "no_face"    # associated | no_face | ambiguous
    evidence_ref: str | None = None


@dataclass
class TrackTimeline:
    """Accumulated evidence and identity history for one temporary track."""

    track_id: int
    first_seen_ts: float
    last_seen_ts: float
    last_bbox_xyxy: tuple[float, float, float, float]
    frame_width: int
    frame_height: int
    segments: list[tuple[float, float]] = field(default_factory=list)
    matched_ids: list[str] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    state: AttendanceState = "unidentified"
    assigned_student_id: str | None = None
    ambiguous_seen: bool = False
    unknown_seen: bool = False
    needs_review_seen: bool = False
    conflict_reason: str = ""
    expired: bool = False


@dataclass(frozen=True)
class VerificationRequest:
    """Manual verification request generated for teacher review."""

    session_id: str
    track_ids: tuple[int, ...]
    student_id: str | None
    approx_position_xy: tuple[float, float]
    first_seen_ts: float
    last_seen_ts: float
    observed_duration_s: float
    reason: str
    recognition_status: AttendanceState
    evidence_refs: tuple[str, ...]
    teacher_verification_status: str = "pending"


@dataclass(frozen=True)
class StudentAttendanceDecision:
    """Final per-student attendance decision at session completion."""

    session_id: str
    student_id: str
    state: AttendanceState
    first_seen_ts: float | None
    last_seen_ts: float | None
    presence_duration_s: float
    presence_ratio: float | None
    avg_confidence: float | None
    track_ids: tuple[int, ...]
    reason: str = ""


def _merge_segments(segments: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or contiguous time intervals to avoid double-counting duration."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s[0], s[1]))
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def _segments_duration(segments: Sequence[tuple[float, float]]) -> float:
    return sum(max(0.0, end - start) for start, end in _merge_segments(segments))


def _norm_center(
    bbox: tuple[float, float, float, float], fw: int, fh: int
) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (
        round(((x1 + x2) * 0.5) / max(1.0, float(fw)), 4),
        round(((y1 + y2) * 0.5) / max(1.0, float(fh)), 4),
    )


class TemporalAttendanceEstimator:
    """Tracks temporal presence and identity states across a classroom session."""

    def __init__(self, session_id: str, policy: AttendancePolicy | None = None) -> None:
        self.session_id = session_id
        self.policy = policy or AttendancePolicy()
        self.tracks: dict[int, TrackTimeline] = {}
        self.rejected_tracks: set[int] = set()

    def reset(self, new_session_id: str | None = None) -> None:
        """Clear all state when starting a new classroom session."""
        if new_session_id is not None:
            self.session_id = new_session_id
        self.tracks.clear()
        self.rejected_tracks.clear()

    def expire_inactive_tracks(self, current_ts: float) -> list[int]:
        """Mark tracks inactive longer than `policy.track_ttl_s` as expired."""
        expired_ids: list[int] = []
        for tid, tl in self.tracks.items():
            if not tl.expired and (current_ts - tl.last_seen_ts) > self.policy.track_ttl_s:
                tl.expired = True
                expired_ids.append(tid)
        return expired_ids

    def reject_track(self, track_id: int, reason: str = "rejected_by_reviewer") -> None:
        """Explicitly mark a track as rejected (e.g., invalid/non-student detection)."""
        tl = self.tracks.get(track_id)
        if tl is not None:
            tl.state = "rejected"
            tl.assigned_student_id = None
            tl.conflict_reason = reason
            self.rejected_tracks.add(track_id)

    def _extend_track_segment(self, tl: TrackTimeline, ts: float) -> None:
        if not tl.segments:
            tl.segments.append((ts, ts))
            return
        last_start, last_end = tl.segments[-1]
        if (ts - last_end) <= self.policy.max_gap_s:
            tl.segments[-1] = (last_start, max(last_end, ts))
        else:
            tl.segments.append((ts, ts))

    def _active_duplicate_owner(
        self, track_id: int, student_id: str, current_ts: float
    ) -> TrackTimeline | None:
        for tid, other in self.tracks.items():
            if tid == track_id or other.expired or other.state == "rejected":
                continue
            if (current_ts - other.last_seen_ts) > self.policy.track_ttl_s:
                continue
            if other.assigned_student_id == student_id and other.state in (
                "identified",
                "presence_confirmed",
            ):
                return other
        return None

    def observe(self, event: ObservationEvent) -> TrackTimeline:
        """Ingest one frame-level observation and update the track's temporal/identity state."""
        tl = self.tracks.get(event.track_id)
        if tl is None:
            tl = TrackTimeline(
                track_id=event.track_id,
                first_seen_ts=event.timestamp,
                last_seen_ts=event.timestamp,
                last_bbox_xyxy=event.bbox_xyxy,
                frame_width=event.frame_width,
                frame_height=event.frame_height,
                state="unidentified",
            )
            self.tracks[event.track_id] = tl
        else:
            tl.last_seen_ts = max(tl.last_seen_ts, event.timestamp)
            tl.last_bbox_xyxy = event.bbox_xyxy
            tl.expired = False

        self._extend_track_segment(tl, event.timestamp)
        if event.evidence_ref and len(tl.evidence_refs) < 5:
            tl.evidence_refs.append(event.evidence_ref)

        if tl.state == "rejected":
            return tl

        if event.association_status == "ambiguous":
            tl.ambiguous_seen = True
            if tl.state not in ("identified", "presence_confirmed"):
                tl.state = "pending_manual_verification"
                tl.conflict_reason = "ambiguous_face_person_association"
            return tl

        if event.identity_decision == "needs_review":
            tl.needs_review_seen = True
            if tl.state not in ("identified", "presence_confirmed"):
                tl.state = "pending_manual_verification"
                tl.conflict_reason = "ambiguous_identity_margin"
            return tl

        if event.identity_decision == "unknown":
            tl.unknown_seen = True
            if tl.state not in ("identified", "presence_confirmed", "pending_manual_verification"):
                tl.state = "temporarily_unidentified"
            return tl

        if event.identity_decision == "matched" and event.student_id is not None:
            tl.matched_ids.append(event.student_id)
            if event.confidence is not None:
                tl.confidences.append(event.confidence)

            unique_ids = set(tl.matched_ids)
            if len(unique_ids) > 1:
                tl.state = "pending_manual_verification"
                tl.assigned_student_id = None
                tl.conflict_reason = f"conflicting_identities:{sorted(unique_ids)}"
                return tl

            if len(tl.matched_ids) >= self.policy.min_consistent_matches:
                dup = self._active_duplicate_owner(
                    event.track_id, event.student_id, event.timestamp
                )
                if dup is not None:
                    tl.state = "pending_manual_verification"
                    tl.assigned_student_id = None
                    tl.conflict_reason = f"duplicate_student_claimed_by_active_track_{dup.track_id}"
                    return tl
                tl.assigned_student_id = event.student_id
                if tl.state != "presence_confirmed":
                    tl.state = "identified"
                    tl.conflict_reason = ""
            else:
                if tl.state == "unidentified":
                    tl.state = "temporarily_unidentified"

        return tl

    def _meets_presence_policy(
        self, duration_s: float, ratio: float | None
    ) -> tuple[bool | None, str]:
        p = self.policy
        if p.min_presence_duration_s is None and p.min_presence_ratio is None:
            return None, "no_presence_threshold_configured"
        if p.min_presence_duration_s is not None and duration_s < p.min_presence_duration_s:
            return False, f"insufficient_duration:{duration_s:.1f}s<{p.min_presence_duration_s:.1f}s"
        if p.min_presence_ratio is not None:
            if ratio is None:
                return None, "session_duration_not_configured_for_ratio"
            if ratio < p.min_presence_ratio:
                return False, f"insufficient_ratio:{ratio:.2f}<{p.min_presence_ratio:.2f}"
        return True, "presence_policy_satisfied"

    def finalize_session(
        self,
        *,
        enrolled_student_ids: Sequence[str] = (),
    ) -> tuple[list[StudentAttendanceDecision], list[VerificationRequest]]:
        """Aggregate track timelines per student and emit decisions + manual review requests."""
        by_student: dict[str, list[TrackTimeline]] = {}
        verifications: list[VerificationRequest] = []
        decisions: list[StudentAttendanceDecision] = []

        for tl in sorted(self.tracks.values(), key=lambda t: t.track_id):
            if tl.state == "rejected":
                continue
            if tl.assigned_student_id is not None and tl.state in (
                "identified",
                "presence_confirmed",
            ):
                by_student.setdefault(tl.assigned_student_id, []).append(tl)
            else:
                reason = tl.conflict_reason
                if not reason:
                    if tl.unknown_seen:
                        reason = "unrecognized_face_unknown"
                    elif not tl.matched_ids:
                        reason = "face_never_clearly_visible"
                    else:
                        reason = "insufficient_consistent_matches"
                verifications.append(
                    VerificationRequest(
                        session_id=self.session_id,
                        track_ids=(tl.track_id,),
                        student_id=None,
                        approx_position_xy=_norm_center(
                            tl.last_bbox_xyxy, tl.frame_width, tl.frame_height
                        ),
                        first_seen_ts=tl.first_seen_ts,
                        last_seen_ts=tl.last_seen_ts,
                        observed_duration_s=round(_segments_duration(tl.segments), 2),
                        reason=reason,
                        recognition_status="pending_manual_verification",
                        evidence_refs=tuple(tl.evidence_refs),
                    )
                )

        # Evaluate each identified student across merged track timelines (handles reappearance)
        for student_id in sorted(by_student.keys()):
            tls = by_student[student_id]
            all_segments = [seg for tl in tls for seg in tl.segments]
            duration_s = round(_segments_duration(all_segments), 2)
            first_ts = min(tl.first_seen_ts for tl in tls)
            last_ts = max(tl.last_seen_ts for tl in tls)
            all_confs = [c for tl in tls for c in tl.confidences]
            avg_conf = round(sum(all_confs) / len(all_confs), 4) if all_confs else None
            ratio = (
                round(min(1.0, duration_s / self.policy.session_duration_s), 4)
                if self.policy.session_duration_s and self.policy.session_duration_s > 0
                else None
            )

            passed, policy_reason = self._meets_presence_policy(duration_s, ratio)
            if passed is True:
                final_state: AttendanceState = "presence_confirmed"
                for tl in tls:
                    tl.state = "presence_confirmed"
            else:
                final_state = "pending_manual_verification"
                verifications.append(
                    VerificationRequest(
                        session_id=self.session_id,
                        track_ids=tuple(tl.track_id for tl in tls),
                        student_id=student_id,
                        approx_position_xy=_norm_center(
                            tls[-1].last_bbox_xyxy, tls[-1].frame_width, tls[-1].frame_height
                        ),
                        first_seen_ts=first_ts,
                        last_seen_ts=last_ts,
                        observed_duration_s=duration_s,
                        reason=policy_reason,
                        recognition_status="pending_manual_verification",
                        evidence_refs=tuple(r for tl in tls for r in tl.evidence_refs)[:5],
                    )
                )

            decisions.append(
                StudentAttendanceDecision(
                    session_id=self.session_id,
                    student_id=student_id,
                    state=final_state,
                    first_seen_ts=first_ts,
                    last_seen_ts=last_ts,
                    presence_duration_s=duration_s,
                    presence_ratio=ratio,
                    avg_confidence=avg_conf,
                    track_ids=tuple(tl.track_id for tl in tls),
                    reason=policy_reason,
                )
            )

        # Mark enrolled students with zero evidence as absent
        observed_ids = set(by_student.keys())
        for sid in sorted(set(enrolled_student_ids) - observed_ids):
            decisions.append(
                StudentAttendanceDecision(
                    session_id=self.session_id,
                    student_id=sid,
                    state="absent",
                    first_seen_ts=None,
                    last_seen_ts=None,
                    presence_duration_s=0.0,
                    presence_ratio=0.0 if self.policy.session_duration_s else None,
                    avg_confidence=None,
                    track_ids=(),
                    reason="not_observed_in_session",
                )
            )

        return decisions, verifications
