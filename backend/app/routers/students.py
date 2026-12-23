from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import Student, get_db
from app.schemas import (
    StudentCreate,
    StudentDeleteResponse,
    StudentListResponse,
    StudentResponse,
    StudentUpdate,
)

router = APIRouter(prefix="/students", tags=["students"])


def _escape_like_pattern(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _raise_conflict_if_duplicate(
    db: Session,
    *,
    registration_number: str | None = None,
    email: str | None = None,
    exclude_student_id: UUID | None = None,
) -> None:
    """Proactively reject duplicate registration_number or email before committing."""
    if registration_number is not None:
        stmt = select(Student.student_id).where(
            Student.registration_number == registration_number
        )
        if exclude_student_id is not None:
            stmt = stmt.where(Student.student_id != exclude_student_id)
        if db.execute(stmt).scalar_one_or_none() is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A student with this registration_number already exists.",
            )

    if email is not None:
        stmt = select(Student.student_id).where(Student.email == email)
        if exclude_student_id is not None:
            stmt = stmt.where(Student.student_id != exclude_student_id)
        if db.execute(stmt).scalar_one_or_none() is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A student with this email already exists.",
            )


@router.post(
    "",
    response_model=StudentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new student",
    description="Creates a new student record with unique registration_number (and optional unique email).",
    responses={
        409: {"description": "Duplicate registration_number or email."},
        503: {"description": "Database unavailable."},
    },
)
def create_student(payload: StudentCreate, db: Session = Depends(get_db)) -> StudentResponse:
    try:
        _raise_conflict_if_duplicate(
            db,
            registration_number=payload.registration_number,
            email=payload.email,
        )
        student = Student(**payload.model_dump())
        db.add(student)
        db.commit()
        db.refresh(student)
        return StudentResponse.model_validate(student)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A student with this registration_number or email already exists.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.get(
    "",
    response_model=StudentListResponse,
    summary="List registered students",
    description=(
        "Returns a deterministically ordered, paginated list of students with optional "
        "name/registration_number search and active/inactive filtering."
    ),
    responses={503: {"description": "Database unavailable."}},
)
def list_students(
    skip: int = Query(default=0, ge=0, description="Number of matching records to skip."),
    limit: int = Query(
        default=50, ge=1, le=200, description="Maximum number of records to return."
    ),
    search: str | None = Query(
        default=None,
        min_length=1,
        max_length=160,
        description="Case-insensitive substring search against full_name or registration_number.",
    ),
    is_active: bool | None = Query(
        default=None,
        description="Filter by active (true) or inactive (false) students.",
    ),
    db: Session = Depends(get_db),
) -> StudentListResponse:
    filters = []
    if is_active is not None:
        filters.append(Student.is_active.is_(is_active))
    if search is not None and search.strip():
        pattern = _escape_like_pattern(search.strip())
        filters.append(
            or_(
                Student.full_name.ilike(pattern, escape="\\"),
                Student.registration_number.ilike(pattern, escape="\\"),
            )
        )

    try:
        count_stmt = select(func.count()).select_from(Student).where(*filters)
        total = db.execute(count_stmt).scalar_one()

        items_stmt = (
            select(Student)
            .where(*filters)
            .order_by(
                Student.created_at.asc(),
                Student.registration_number.asc(),
                Student.student_id.asc(),
            )
            .offset(skip)
            .limit(limit)
        )
        rows = db.execute(items_stmt).scalars().all()
        return StudentListResponse(
            items=[StudentResponse.model_validate(row) for row in rows],
            total=total,
            skip=skip,
            limit=limit,
        )
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.get(
    "/{student_id}",
    response_model=StudentResponse,
    summary="Get student by ID",
    description="Retrieves a single student record by its UUID primary key.",
    responses={
        404: {"description": "Student not found."},
        503: {"description": "Database unavailable."},
    },
)
def get_student(student_id: UUID, db: Session = Depends(get_db)) -> StudentResponse:
    try:
        student = db.get(Student, student_id)
    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None

    if student is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Student not found."
        )
    return StudentResponse.model_validate(student)


@router.patch(
    "/{student_id}",
    response_model=StudentResponse,
    summary="Update student profile",
    description="Partially updates permitted student profile fields without modifying student_id.",
    responses={
        404: {"description": "Student not found."},
        409: {"description": "Duplicate registration_number or email."},
        503: {"description": "Database unavailable."},
    },
)
def update_student(
    student_id: UUID, payload: StudentUpdate, db: Session = Depends(get_db)
) -> StudentResponse:
    try:
        student = db.get(Student, student_id)
        if student is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Student not found."
            )

        updates = payload.model_dump(exclude_unset=True)
        if updates:
            _raise_conflict_if_duplicate(
                db,
                registration_number=updates.get("registration_number"),
                email=updates.get("email"),
                exclude_student_id=student_id,
            )
            for field_name, value in updates.items():
                setattr(student, field_name, value)
            db.commit()
            db.refresh(student)

        return StudentResponse.model_validate(student)
    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A student with this registration_number or email already exists.",
        ) from None
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None


@router.delete(
    "/{student_id}",
    response_model=StudentDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Soft-delete student",
    description="Deactivates a student by setting is_active=false while preserving the database record.",
    responses={
        404: {"description": "Student not found."},
        503: {"description": "Database unavailable."},
    },
)
def soft_delete_student(
    student_id: UUID, db: Session = Depends(get_db)
) -> StudentDeleteResponse:
    try:
        student = db.get(Student, student_id)
        if student is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Student not found."
            )

        if student.is_active:
            student.is_active = False
            db.commit()
            db.refresh(student)

        return StudentDeleteResponse(
            student_id=student.student_id,
            registration_number=student.registration_number,
            is_active=student.is_active,
            message="Student deactivated (soft-deleted).",
        )
    except HTTPException:
        raise
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation could not be completed.",
        ) from None
