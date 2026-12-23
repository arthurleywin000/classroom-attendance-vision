from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import AttendanceSession, Classroom, get_db
from app.schemas import SessionCreate, SessionOut, SessionUpdate

router = APIRouter(prefix="/sessions", tags=["sessions"])

_ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "scheduled": {"active", "cancelled"},
    "active": {"completed", "cancelled"},
    "completed": set(),
    "cancelled": set(),
}


def _validate_transition(current: str, target: str) -> None:
    if current == target:
        return
    if target not in _ALLOWED_TRANSITIONS.get(current, set()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Invalid session transition from '{current}' to '{target}'.",
        )


@router.get("", response_model=list[SessionOut], summary="List attendance sessions")
def list_sessions(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    classroom_id: UUID | None = Query(default=None),
    session_status: str | None = Query(
        default=None,
        alias="status",
        pattern="^(scheduled|active|completed|cancelled)$",
    ),
    db: Session = Depends(get_db),
) -> list[SessionOut]:
    try:
        stmt = select(AttendanceSession).order_by(
            AttendanceSession.start_time.desc(), AttendanceSession.session_id.asc()
        )
        if classroom_id is not None:
            stmt = stmt.where(AttendanceSession.classroom_id == classroom_id)
        if session_status is not None:
            stmt = stmt.where(AttendanceSession.session_status == session_status)
        rows = db.execute(stmt.offset(skip).limit(limit)).scalars().all()
        return [SessionOut.model_validate(r) for r in rows]
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.post(
    "",
    response_model=SessionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create an attendance session",
    description="Creates a persisted attendance session linked to an existing classroom.",
    responses={404: {"description": "Referenced classroom not found."}},
)
def create_session(payload: SessionCreate, db: Session = Depends(get_db)) -> SessionOut:
    try:
        if db.get(Classroom, payload.classroom_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Classroom not found."
            )
        start_time = payload.start_time or datetime.now(timezone.utc)
        if payload.end_time is not None and payload.end_time < start_time:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="end_time must be >= start_time.",
            )
        item = AttendanceSession(
            classroom_id=payload.classroom_id,
            subject_name=payload.subject_name,
            instructor_name=payload.instructor_name,
            start_time=start_time,
            end_time=payload.end_time,
            session_status=payload.session_status,
        )
        db.add(item)
        db.commit()
        db.refresh(item)
        return SessionOut.model_validate(item)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Session creation violated a database constraint.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.get(
    "/{session_id}",
    response_model=SessionOut,
    summary="Get attendance session by ID",
    responses={404: {"description": "Session not found."}},
)
def get_session(session_id: UUID, db: Session = Depends(get_db)) -> SessionOut:
    try:
        item = db.get(AttendanceSession, session_id)
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    return SessionOut.model_validate(item)


@router.patch(
    "/{session_id}",
    response_model=SessionOut,
    summary="Update session metadata or status",
    responses={
        404: {"description": "Session not found."},
        409: {"description": "Invalid session lifecycle transition."},
    },
)
def update_session(
    session_id: UUID, payload: SessionUpdate, db: Session = Depends(get_db)
) -> SessionOut:
    try:
        item = db.get(AttendanceSession, session_id)
        if item is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
        updates = payload.model_dump(exclude_unset=True)
        if "session_status" in updates:
            _validate_transition(item.session_status, updates["session_status"])
        if "end_time" in updates and updates["end_time"] is not None:
            if updates["end_time"] < item.start_time:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="end_time must be >= start_time.",
                )
        for k, v in updates.items():
            setattr(item, k, v)
        if updates:
            db.commit()
            db.refresh(item)
        return SessionOut.model_validate(item)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Session update violated a database constraint.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.post(
    "/{session_id}/end",
    response_model=SessionOut,
    summary="End an active attendance session",
    description="Transitions an active session to 'completed' and records end_time if unset.",
    responses={
        404: {"description": "Session not found."},
        409: {"description": "Session cannot be ended from its current state."},
    },
)
def end_session(session_id: UUID, db: Session = Depends(get_db)) -> SessionOut:
    try:
        item = db.get(AttendanceSession, session_id)
        if item is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
        if item.session_status != "active":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Cannot end session in '{item.session_status}' state.",
            )
        now = datetime.now(timezone.utc)
        item.session_status = "completed"
        if item.end_time is None:
            item.end_time = max(now, item.start_time)
        db.commit()
        db.refresh(item)
        return SessionOut.model_validate(item)
    except HTTPException:
        raise
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
