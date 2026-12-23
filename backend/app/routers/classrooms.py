from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import AttendanceSession, Camera, Classroom, get_db
from app.schemas import ClassroomCreate, ClassroomResponse, ClassroomUpdate

router = APIRouter(prefix="/classrooms", tags=["classrooms"])


@router.post(
    "",
    response_model=ClassroomResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a classroom",
    responses={409: {"description": "Duplicate classroom name within building."}},
)
def create_classroom(payload: ClassroomCreate, db: Session = Depends(get_db)) -> ClassroomResponse:
    try:
        dup = db.execute(
            select(Classroom.classroom_id).where(
                Classroom.building == payload.building,
                Classroom.classroom_name == payload.classroom_name,
            )
        ).scalar_one_or_none()
        if dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A classroom with this name already exists in this building.",
            )
        room = Classroom(**payload.model_dump())
        db.add(room)
        db.commit()
        db.refresh(room)
        return ClassroomResponse.model_validate(room)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A classroom with this name already exists in this building.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.get("", response_model=list[ClassroomResponse], summary="List classrooms")
def list_classrooms(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    building: str | None = Query(default=None, min_length=1, max_length=120),
    db: Session = Depends(get_db),
) -> list[ClassroomResponse]:
    try:
        stmt = select(Classroom).order_by(
            Classroom.building.asc(),
            Classroom.classroom_name.asc(),
            Classroom.classroom_id.asc(),
        )
        if building is not None:
            stmt = stmt.where(Classroom.building == building.strip())
        rows = db.execute(stmt.offset(skip).limit(limit)).scalars().all()
        return [ClassroomResponse.model_validate(r) for r in rows]
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.get(
    "/{classroom_id}",
    response_model=ClassroomResponse,
    summary="Get classroom by ID",
    responses={404: {"description": "Classroom not found."}},
)
def get_classroom(classroom_id: UUID, db: Session = Depends(get_db)) -> ClassroomResponse:
    try:
        room = db.get(Classroom, classroom_id)
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
    if room is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Classroom not found.")
    return ClassroomResponse.model_validate(room)


@router.patch(
    "/{classroom_id}",
    response_model=ClassroomResponse,
    summary="Update classroom",
    responses={
        404: {"description": "Classroom not found."},
        409: {"description": "Duplicate classroom name within building."},
    },
)
def update_classroom(
    classroom_id: UUID, payload: ClassroomUpdate, db: Session = Depends(get_db)
) -> ClassroomResponse:
    try:
        room = db.get(Classroom, classroom_id)
        if room is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Classroom not found."
            )
        updates = payload.model_dump(exclude_unset=True)
        if updates:
            target_building = updates.get("building", room.building)
            target_name = updates.get("classroom_name", room.classroom_name)
            dup = db.execute(
                select(Classroom.classroom_id).where(
                    Classroom.building == target_building,
                    Classroom.classroom_name == target_name,
                    Classroom.classroom_id != classroom_id,
                )
            ).scalar_one_or_none()
            if dup is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A classroom with this name already exists in this building.",
                )
            for k, v in updates.items():
                setattr(room, k, v)
            db.commit()
            db.refresh(room)
        return ClassroomResponse.model_validate(room)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Classroom update conflicted with an existing record.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.delete(
    "/{classroom_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete classroom (only when unreferenced)",
    description="Deletes a classroom only if it has no dependent cameras or attendance sessions.",
    responses={
        404: {"description": "Classroom not found."},
        409: {"description": "Classroom has dependent cameras or sessions."},
    },
)
def delete_classroom(classroom_id: UUID, db: Session = Depends(get_db)) -> Response:
    try:
        room = db.get(Classroom, classroom_id)
        if room is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Classroom not found."
            )
        has_cam = db.execute(
            select(Camera.camera_id).where(Camera.classroom_id == classroom_id).limit(1)
        ).first()
        has_sess = db.execute(
            select(AttendanceSession.session_id)
            .where(AttendanceSession.classroom_id == classroom_id)
            .limit(1)
        ).first()
        if has_cam is not None or has_sess is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot delete classroom with dependent cameras or attendance sessions.",
            )
        db.delete(room)
        db.commit()
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete classroom with dependent cameras or attendance sessions.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
