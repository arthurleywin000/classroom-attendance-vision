from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import Camera, Classroom, get_db
from app.schemas import CameraCreate, CameraResponse, CameraUpdate

router = APIRouter(prefix="/cameras", tags=["cameras"])


@router.post(
    "",
    response_model=CameraResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a camera",
    responses={
        404: {"description": "Referenced classroom not found."},
        409: {"description": "Duplicate camera name in classroom."},
    },
)
def create_camera(payload: CameraCreate, db: Session = Depends(get_db)) -> CameraResponse:
    try:
        if db.get(Classroom, payload.classroom_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Classroom not found."
            )
        dup = db.execute(
            select(Camera.camera_id).where(
                Camera.classroom_id == payload.classroom_id,
                Camera.camera_name == payload.camera_name,
            )
        ).scalar_one_or_none()
        if dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A camera with this name already exists in this classroom.",
            )
        cam = Camera(**payload.model_dump())
        db.add(cam)
        db.commit()
        db.refresh(cam)
        return CameraResponse.model_validate(cam)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A camera with this name already exists in this classroom.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.get("", response_model=list[CameraResponse], summary="List cameras")
def list_cameras(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    classroom_id: UUID | None = Query(default=None),
    is_active: bool | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[CameraResponse]:
    try:
        stmt = select(Camera).order_by(Camera.camera_name.asc(), Camera.camera_id.asc())
        if classroom_id is not None:
            stmt = stmt.where(Camera.classroom_id == classroom_id)
        if is_active is not None:
            stmt = stmt.where(Camera.is_active.is_(is_active))
        rows = db.execute(stmt.offset(skip).limit(limit)).scalars().all()
        return [CameraResponse.model_validate(r) for r in rows]
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.get(
    "/{camera_id}",
    response_model=CameraResponse,
    summary="Get camera by ID",
    responses={404: {"description": "Camera not found."}},
)
def get_camera(camera_id: UUID, db: Session = Depends(get_db)) -> CameraResponse:
    try:
        cam = db.get(Camera, camera_id)
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
    if cam is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
    return CameraResponse.model_validate(cam)


@router.patch(
    "/{camera_id}",
    response_model=CameraResponse,
    summary="Update camera",
    responses={
        404: {"description": "Camera or referenced classroom not found."},
        409: {"description": "Duplicate camera name in classroom."},
    },
)
def update_camera(
    camera_id: UUID, payload: CameraUpdate, db: Session = Depends(get_db)
) -> CameraResponse:
    try:
        cam = db.get(Camera, camera_id)
        if cam is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
        updates = payload.model_dump(exclude_unset=True)
        if updates:
            target_room = updates.get("classroom_id", cam.classroom_id)
            target_name = updates.get("camera_name", cam.camera_name)
            if "classroom_id" in updates and db.get(Classroom, target_room) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail="Classroom not found."
                )
            dup = db.execute(
                select(Camera.camera_id).where(
                    Camera.classroom_id == target_room,
                    Camera.camera_name == target_name,
                    Camera.camera_id != camera_id,
                )
            ).scalar_one_or_none()
            if dup is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A camera with this name already exists in this classroom.",
                )
            for k, v in updates.items():
                setattr(cam, k, v)
            db.commit()
            db.refresh(cam)
        return CameraResponse.model_validate(cam)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Camera update conflicted with an existing record.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.delete(
    "/{camera_id}",
    response_model=CameraResponse,
    summary="Deactivate camera (soft delete)",
    description="Sets is_active=false while preserving historical tracking_observations references.",
    responses={404: {"description": "Camera not found."}},
)
def deactivate_camera(camera_id: UUID, db: Session = Depends(get_db)) -> CameraResponse:
    try:
        cam = db.get(Camera, camera_id)
        if cam is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
        if cam.is_active:
            cam.is_active = False
            db.commit()
            db.refresh(cam)
        return CameraResponse.model_validate(cam)
    except HTTPException:
        raise
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
