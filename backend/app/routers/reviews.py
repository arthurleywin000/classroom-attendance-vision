from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import (
    AttendanceRecord,
    AttendanceSession,
    ManualVerificationRequest,
    Student,
    TrackingObservation,
    get_db,
)
from app.schemas import (
    ManualVerificationRequestResponse,
    ManualVerificationUpdate,
    SessionFinalizeRequest,
    SessionFinalizeResponse,
)

# Ensure repository root is importable for shared `vision.attendance_estimator`
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

router = APIRouter(tags=["reviews", "attendance"])


def _to_review_response(row: ManualVerificationRequest) -> ManualVerificationRequestResponse:
    return ManualVerificationRequestResponse(
        request_id=row.request_id,
        session_id=row.session_id,
        student_id=row.student_id,
        track_ids=list(row.track_ids or []),
        approx_position=row.approx_position,
        first_seen_at=row.first_seen_at,
        last_seen_at=row.last_seen_at,
        observed_duration_seconds=row.observed_duration.total_seconds(),
        reason=row.reason,
        recognition_status=row.recognition_status,
        teacher_verification_status=row.teacher_verification_status,
        evidence_refs=list(row.evidence_refs or []),
        reviewer_id=row.reviewer_id,
        reviewed_at=row.reviewed_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _map_state_to_db_status(state: str) -> str:
    if state == "presence_confirmed":
        return "present"
    if state == "absent":
        return "absent"
    return "needs_review"


_VALID_ASSOC_STATUSES = {"associated", "no_face", "ambiguous"}


def _is_valid_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _reconstruct_observation_event(obs: TrackingObservation, local_track_id: int, rel_ts: float):
    """Safely reconstruct a TemporalAttendanceEstimator ObservationEvent from persisted metadata.

    Handles legacy empty metadata `{}` and malformed values without crashing finalization.
    Never invents calibrated confidence from raw `identity_similarity`, and never assumes
    an observation with a `student_id` is unambiguous.
    """
    from vision.attendance_estimator import ObservationEvent

    raw_meta = obs.obs_metadata
    meta: dict[str, object] = raw_meta if isinstance(raw_meta, dict) else {}

    # 1. Bounding box
    bbox_xyxy: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    raw_bbox = meta.get("bbox_xyxy")
    if (
        isinstance(raw_bbox, (list, tuple))
        and len(raw_bbox) == 4
        and all(_is_valid_number(c) for c in raw_bbox)
    ):
        x1, y1, x2, y2 = (float(c) for c in raw_bbox)
        if x1 >= 0.0 and y1 >= 0.0 and x2 > x1 and y2 > y1:
            bbox_xyxy = (x1, y1, x2, y2)

    # 2. Frame dimensions
    raw_fw = meta.get("frame_width")
    raw_fh = meta.get("frame_height")
    frame_width = int(raw_fw) if isinstance(raw_fw, int) and not isinstance(raw_fw, bool) and raw_fw > 0 else 1
    frame_height = int(raw_fh) if isinstance(raw_fh, int) and not isinstance(raw_fh, bool) and raw_fh > 0 else 1

    # 3. Association status (preserve `ambiguous`; safe fallback for legacy empty metadata)
    raw_assoc = meta.get("association_status")
    if isinstance(raw_assoc, str) and raw_assoc in _VALID_ASSOC_STATUSES:
        association_status = raw_assoc
    else:
        association_status = (
            "associated"
            if (obs.recognition_status == "matched" and obs.student_id is not None)
            else "no_face"
        )

    # 4. Evidence reference
    raw_ev = meta.get("evidence_ref")
    evidence_ref = raw_ev if isinstance(raw_ev, str) and raw_ev.strip() else None

    # 5. Identity decision & student link (ambiguous observations must never confirm identity)
    if association_status == "ambiguous":
        identity_decision = "needs_review"
        student_id = None
    elif obs.recognition_status == "matched" and obs.student_id is not None:
        identity_decision = "matched"
        student_id = str(obs.student_id)
    elif obs.recognition_status == "unknown":
        identity_decision = "unknown"
        student_id = None
    elif obs.recognition_status == "needs_review":
        identity_decision = "needs_review"
        student_id = None
    else:
        identity_decision = "unresolved"
        student_id = None

    # 6. Keep calibrated confidence (`obs.confidence_score`) strictly separate from raw similarity.
    calibrated_confidence = (
        float(obs.confidence_score)
        if _is_valid_number(obs.confidence_score)
        else None
    )

    return ObservationEvent(
        track_id=local_track_id,
        timestamp=rel_ts,
        bbox_xyxy=bbox_xyxy,
        frame_width=frame_width,
        frame_height=frame_height,
        student_id=student_id,
        confidence=calibrated_confidence,
        identity_decision=identity_decision,
        association_status=association_status,
        evidence_ref=evidence_ref,
    )


@router.post(
    "/sessions/{session_id}/finalize",
    response_model=SessionFinalizeResponse,
    summary="Finalize attendance session (idempotent)",
    description=(
        "Aggregates persisted `tracking_observations` using `TemporalAttendanceEstimator`, "
        "persists confirmed attendance records and manual verification requests atomically, "
        "and avoids duplicating records on repeated calls. Does not invent institutional thresholds."
    ),
    responses={
        404: {"description": "Session not found."},
        503: {"description": "Database unavailable."},
    },
)
def finalize_session(
    session_id: UUID,
    payload: SessionFinalizeRequest | None = None,
    db: Session = Depends(get_db),
) -> SessionFinalizeResponse:
    from datetime import timedelta
    from vision.attendance_estimator import (
        AttendancePolicy,
        TemporalAttendanceEstimator,
    )

    body = payload or SessionFinalizeRequest()
    try:
        session_obj = db.get(AttendanceSession, session_id)
        if session_obj is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Session not found."
            )

        session_duration_s: float | None = None
        if session_obj.end_time is not None and session_obj.start_time is not None:
            session_duration_s = max(
                0.0, (session_obj.end_time - session_obj.start_time).total_seconds()
            )

        policy = AttendancePolicy(
            min_consistent_matches=body.min_consistent_matches,
            min_presence_duration_s=body.min_presence_duration_s,
            min_presence_ratio=body.min_presence_ratio,
            session_duration_s=session_duration_s,
            max_gap_s=body.max_gap_s,
            track_ttl_s=body.track_ttl_s,
        )
        estimator = TemporalAttendanceEstimator(str(session_id), policy)

        obs_rows = (
            db.execute(
                select(TrackingObservation)
                .where(TrackingObservation.session_id == session_id)
                .order_by(TrackingObservation.observation_timestamp.asc())
            )
            .scalars()
            .all()
        )

        # Map string track_id -> deterministic local integer index for estimator
        track_key_map: dict[str, int] = {}
        reverse_track_map: dict[int, str] = {}
        base_ts = session_obj.start_time

        for obs in obs_rows:
            if obs.track_id not in track_key_map:
                idx = len(track_key_map) + 1
                track_key_map[obs.track_id] = idx
                reverse_track_map[idx] = obs.track_id
            rel_ts = max(0.0, (obs.observation_timestamp - base_ts).total_seconds())
            estimator.observe(
                _reconstruct_observation_event(obs, track_key_map[obs.track_id], rel_ts)
            )

        decisions, review_reqs = estimator.finalize_session(
            enrolled_student_ids=[str(sid) for sid in body.enrolled_student_ids]
        )

        created_att = 0
        updated_att = 0
        for dec in decisions:
            sid_uuid = UUID(dec.student_id)
            mapped_status = _map_state_to_db_status(dec.state)
            first_dt = (
                base_ts + timedelta(seconds=dec.first_seen_ts)
                if dec.first_seen_ts is not None
                else None
            )
            last_dt = (
                base_ts + timedelta(seconds=dec.last_seen_ts)
                if dec.last_seen_ts is not None
                else None
            )
            existing = db.execute(
                select(AttendanceRecord).where(
                    AttendanceRecord.session_id == session_id,
                    AttendanceRecord.student_id == sid_uuid,
                )
            ).scalar_one_or_none()

            if existing is None:
                db.add(
                    AttendanceRecord(
                        session_id=session_id,
                        student_id=sid_uuid,
                        first_seen=first_dt,
                        last_seen=last_dt,
                        presence_duration=timedelta(seconds=dec.presence_duration_s),
                        attendance_status=mapped_status,
                        confidence_score=dec.avg_confidence,
                        verification_status=(
                            "auto_verified"
                            if dec.state == "presence_confirmed"
                            else "pending"
                        ),
                    )
                )
                created_att += 1
            elif existing.verification_status not in (
                "teacher_confirmed",
                "teacher_overridden",
            ):
                # Never overwrite finalized teacher review decisions on replay
                existing.first_seen = first_dt
                existing.last_seen = last_dt
                existing.presence_duration = timedelta(seconds=dec.presence_duration_s)
                existing.attendance_status = mapped_status
                existing.confidence_score = dec.avg_confidence
                existing.verification_status = (
                    "auto_verified" if dec.state == "presence_confirmed" else "pending"
                )
                updated_att += 1

        existing_pending = (
            db.execute(
                select(ManualVerificationRequest).where(
                    ManualVerificationRequest.session_id == session_id,
                    ManualVerificationRequest.teacher_verification_status == "pending",
                )
            )
            .scalars()
            .all()
        )
        existing_student_keys = {
            r.student_id for r in existing_pending if r.student_id is not None
        }
        existing_anon_keys = {
            (tuple(r.track_ids or []), r.reason)
            for r in existing_pending
            if r.student_id is None
        }

        created_reviews = 0
        for req in review_reqs:
            sid_uuid = UUID(req.student_id) if req.student_id else None
            track_id_strs = sorted(reverse_track_map.get(tid, str(tid)) for tid in req.track_ids)
            if sid_uuid is not None and sid_uuid in existing_student_keys:
                continue
            if sid_uuid is None and (tuple(track_id_strs), req.reason) in existing_anon_keys:
                continue

            db.add(
                ManualVerificationRequest(
                    session_id=session_id,
                    student_id=sid_uuid,
                    track_ids=track_id_strs,
                    approx_position={
                        "cx": req.approx_position_xy[0],
                        "cy": req.approx_position_xy[1],
                    },
                    first_seen_at=base_ts + timedelta(seconds=req.first_seen_ts),
                    last_seen_at=base_ts + timedelta(seconds=req.last_seen_ts),
                    observed_duration=timedelta(seconds=req.observed_duration_s),
                    reason=req.reason[:160],
                    recognition_status=req.recognition_status,
                    teacher_verification_status="pending",
                    evidence_refs=list(req.evidence_refs),
                )
            )
            if sid_uuid is not None:
                existing_student_keys.add(sid_uuid)
            else:
                existing_anon_keys.add((tuple(track_id_strs), req.reason[:160]))
            created_reviews += 1

        session_obj.session_status = "completed"
        db.commit()

        total_att = len(
            db.execute(
                select(AttendanceRecord.attendance_id).where(
                    AttendanceRecord.session_id == session_id
                )
            ).all()
        )
        total_pending = len(
            db.execute(
                select(ManualVerificationRequest.request_id).where(
                    ManualVerificationRequest.session_id == session_id,
                    ManualVerificationRequest.teacher_verification_status == "pending",
                )
            ).all()
        )
        return SessionFinalizeResponse(
            session_id=session_id,
            attendance_records_created=created_att,
            attendance_records_updated=updated_att,
            verification_requests_created=created_reviews,
            total_attendance_records=total_att,
            total_pending_reviews=total_pending,
        )
    except HTTPException:
        raise
    except (IntegrityError, SQLAlchemyError):
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session finalization could not be completed.",
        ) from None


@router.get(
    "/sessions/{session_id}/reviews",
    response_model=list[ManualVerificationRequestResponse],
    summary="List manual verification requests for a session",
    description="Returns review items for the given session, optionally filtered by status.",
    responses={404: {"description": "Session not found."}},
)
def list_session_reviews(
    session_id: UUID,
    verification_status: str | None = Query(
        default=None,
        alias="status",
        pattern="^(pending|confirmed|rejected)$",
        description="Optional filter: pending, confirmed, or rejected.",
    ),
    db: Session = Depends(get_db),
) -> list[ManualVerificationRequestResponse]:
    try:
        if db.get(AttendanceSession, session_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Session not found."
            )
        stmt = (
            select(ManualVerificationRequest)
            .where(ManualVerificationRequest.session_id == session_id)
            .order_by(
                ManualVerificationRequest.created_at.asc(),
                ManualVerificationRequest.request_id.asc(),
            )
        )
        if verification_status is not None:
            stmt = stmt.where(
                ManualVerificationRequest.teacher_verification_status == verification_status
            )
        rows = db.execute(stmt).scalars().all()
        return [_to_review_response(r) for r in rows]
    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.patch(
    "/reviews/{review_id}",
    response_model=ManualVerificationRequestResponse,
    summary="Submit teacher verification decision",
    description=(
        "Confirms or rejects a pending manual verification request. Authentication/RBAC is "
        "not yet implemented in this codebase — `reviewer_id` is currently recorded from the "
        "request payload as a documented limitation."
    ),
    responses={
        404: {"description": "Review request or student not found."},
        409: {"description": "Invalid transition or conflicting attendance record."},
        422: {"description": "Missing required confirmation fields."},
    },
)
def update_review_decision(
    review_id: UUID,
    payload: ManualVerificationUpdate,
    db: Session = Depends(get_db),
) -> ManualVerificationRequestResponse:
    try:
        review = db.get(ManualVerificationRequest, review_id)
        if review is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Review request not found."
            )

        target_status = payload.teacher_verification_status
        # Prevent repeated/invalid transitions once finalized
        if review.teacher_verification_status != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Review request is already {review.teacher_verification_status} and cannot be modified.",
            )

        if target_status == "pending":
            return _to_review_response(review)

        if not payload.reviewer_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="reviewer_id is required when confirming or rejecting a review.",
            )

        now = datetime.now(timezone.utc)
        if target_status == "confirmed":
            target_student_id = payload.student_id or review.student_id
            if target_student_id is None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="student_id is required to confirm an unidentified review request.",
                )
            if db.get(Student, target_student_id) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail="Student not found."
                )

            existing_att = db.execute(
                select(AttendanceRecord).where(
                    AttendanceRecord.session_id == review.session_id,
                    AttendanceRecord.student_id == target_student_id,
                )
            ).scalar_one_or_none()
            if existing_att is not None and existing_att.verification_status in (
                "teacher_confirmed",
                "teacher_overridden",
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Student already has a confirmed attendance record in this session.",
                )

            if existing_att is None:
                db.add(
                    AttendanceRecord(
                        session_id=review.session_id,
                        student_id=target_student_id,
                        first_seen=review.first_seen_at,
                        last_seen=review.last_seen_at,
                        presence_duration=review.observed_duration,
                        attendance_status="present",
                        verification_status="teacher_confirmed",
                    )
                )
            else:
                existing_att.first_seen = existing_att.first_seen or review.first_seen_at
                existing_att.last_seen = max(
                    existing_att.last_seen or review.last_seen_at, review.last_seen_at
                )
                existing_att.attendance_status = "present"
                existing_att.verification_status = "teacher_confirmed"

            review.student_id = target_student_id
            review.recognition_status = "identified"
            review.teacher_verification_status = "confirmed"
            review.reviewer_id = payload.reviewer_id
            review.reviewed_at = now
        elif target_status == "rejected":
            review.teacher_verification_status = "rejected"
            review.reviewer_id = payload.reviewer_id
            review.reviewed_at = now

        db.commit()
        db.refresh(review)
        return _to_review_response(review)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Review update conflicted with an existing record.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
