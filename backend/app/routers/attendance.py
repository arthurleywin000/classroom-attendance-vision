from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import AttendanceRecord, AttendanceSession, get_db
from app.schemas import AttendanceRecordResponse

router = APIRouter(prefix="/attendance", tags=["attendance"])


@router.get(
    "/{session_id}",
    response_model=list[AttendanceRecordResponse],
    summary="List attendance records for a session",
    description="Returns persisted attendance_records for the specified session UUID.",
    responses={
        404: {"description": "Session not found."},
        503: {"description": "Database unavailable."},
    },
)
def get_session_attendance(
    session_id: UUID, db: Session = Depends(get_db)
) -> list[AttendanceRecordResponse]:
    try:
        if db.get(AttendanceSession, session_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Session not found."
            )
        rows = (
            db.execute(
                select(AttendanceRecord)
                .where(AttendanceRecord.session_id == session_id)
                .order_by(AttendanceRecord.created_at.asc(), AttendanceRecord.student_id.asc())
            )
            .scalars()
            .all()
        )
        return [
            AttendanceRecordResponse(
                attendance_id=r.attendance_id,
                session_id=r.session_id,
                student_id=r.student_id,
                first_seen=r.first_seen,
                last_seen=r.last_seen,
                presence_duration_seconds=r.presence_duration.total_seconds(),
                attendance_status=r.attendance_status,
                confidence_score=r.confidence_score,
                verification_status=r.verification_status,
                created_at=r.created_at,
            )
            for r in rows
        ]
    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
