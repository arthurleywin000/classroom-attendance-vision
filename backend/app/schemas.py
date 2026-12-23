from datetime import datetime
import re
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_REG_NUM_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,39}$")
_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _clean_registration_number(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) < 2 or not _REG_NUM_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "registration_number must be 2-40 characters and contain only letters, digits, '.', '_', '-', or '/'."
        )
    return cleaned


def _clean_full_name(value: str) -> str:
    cleaned = " ".join(value.strip().split())
    if len(cleaned) < 2:
        raise ValueError("full_name must contain at least 2 non-whitespace characters.")
    return cleaned


def _clean_optional_email(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("email cannot be blank; omit it or send null to clear.")
    if len(cleaned) > 255 or not _EMAIL_PATTERN.fullmatch(cleaned):
        raise ValueError("email must be a valid email address.")
    return cleaned


def _clean_optional_department(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        raise ValueError("department cannot be blank; omit it or send null to clear.")
    return cleaned


class StudentCreate(BaseModel):
    """Payload to register a new student."""

    model_config = ConfigDict(extra="forbid")

    registration_number: str = Field(
        ...,
        min_length=2,
        max_length=40,
        description="Unique institutional student registration identifier.",
        examples=["CS2026-001"],
    )
    full_name: str = Field(
        ...,
        min_length=2,
        max_length=160,
        description="Student's full name.",
        examples=["Aarav Sharma"],
    )
    email: str | None = Field(
        default=None,
        max_length=255,
        description="Optional unique email address.",
        examples=["aarav.sharma@example.edu"],
    )
    department: str | None = Field(
        default=None,
        max_length=120,
        description="Academic department name.",
        examples=["AI & Data Science"],
    )
    semester: int | None = Field(
        default=None,
        ge=1,
        le=16,
        description="Current academic semester (1-16).",
        examples=[6],
    )
    is_active: bool = Field(
        default=True,
        description="Whether the student is active for attendance tracking.",
    )

    @field_validator("registration_number")
    @classmethod
    def validate_registration_number(cls, value: str) -> str:
        return _clean_registration_number(value)

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str) -> str:
        return _clean_full_name(value)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        return _clean_optional_email(value)

    @field_validator("department")
    @classmethod
    def validate_department(cls, value: str | None) -> str | None:
        return _clean_optional_department(value)

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> "StudentUpdate":
        for field_name in ("registration_number", "full_name", "is_active"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        return self


class StudentUpdate(BaseModel):
    """Partial update payload for permitted student profile fields."""

    model_config = ConfigDict(extra="forbid")

    registration_number: str | None = Field(
        default=None,
        min_length=2,
        max_length=40,
        description="Updated unique student registration identifier.",
    )
    full_name: str | None = Field(
        default=None,
        min_length=2,
        max_length=160,
        description="Updated full name.",
    )
    email: str | None = Field(
        default=None,
        max_length=255,
        description="Updated email address (pass null to clear).",
    )
    department: str | None = Field(
        default=None,
        max_length=120,
        description="Updated department name (pass null to clear).",
    )
    semester: int | None = Field(
        default=None,
        ge=1,
        le=16,
        description="Updated semester (1-16; pass null to clear).",
    )
    is_active: bool | None = Field(
        default=None,
        description="Updated active/inactive status.",
    )

    @field_validator("registration_number")
    @classmethod
    def validate_registration_number(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_registration_number(value)

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_full_name(value)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        return _clean_optional_email(value)

    @field_validator("department")
    @classmethod
    def validate_department(cls, value: str | None) -> str | None:
        return _clean_optional_department(value)

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> "StudentUpdate":
        for field_name in ("registration_number", "full_name", "is_active"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        return self


class StudentResponse(BaseModel):
    """Public student metadata representation (never exposes face embeddings)."""

    model_config = ConfigDict(from_attributes=True)

    student_id: UUID
    registration_number: str
    full_name: str
    email: str | None
    department: str | None
    semester: int | None
    is_active: bool
    created_at: datetime


class StudentListResponse(BaseModel):
    """Paginated list of students."""

    items: list[StudentResponse]
    total: int = Field(ge=0)
    skip: int = Field(ge=0)
    limit: int = Field(ge=1)


class StudentDeleteResponse(BaseModel):
    """Confirmation payload returned after soft-deleting a student."""

    student_id: UUID
    registration_number: str
    is_active: bool
    message: str


class ClassroomCreate(BaseModel):
    """Payload to create a physical classroom."""

    model_config = ConfigDict(extra="forbid")

    classroom_name: str = Field(..., min_length=1, max_length=120)
    building: str = Field(..., min_length=1, max_length=120)
    capacity: int = Field(..., gt=0, le=10000)

    @field_validator("classroom_name", "building")
    @classmethod
    def strip_required(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class ClassroomUpdate(BaseModel):
    """Partial update payload for a classroom."""

    model_config = ConfigDict(extra="forbid")

    classroom_name: str | None = Field(default=None, min_length=1, max_length=120)
    building: str | None = Field(default=None, min_length=1, max_length=120)
    capacity: int | None = Field(default=None, gt=0, le=10000)

    @field_validator("classroom_name", "building")
    @classmethod
    def strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> "ClassroomUpdate":
        for field_name in ("classroom_name", "building", "capacity"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        return self


class ClassroomResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    classroom_id: UUID
    classroom_name: str
    building: str
    capacity: int
    created_at: datetime


class CameraCreate(BaseModel):
    """Payload to register a camera inside an existing classroom."""

    model_config = ConfigDict(extra="forbid")

    classroom_id: UUID
    camera_name: str = Field(..., min_length=1, max_length=120)
    camera_type: str = Field(default="overhead_rgb", min_length=1, max_length=40)
    configuration: dict[str, object] = Field(default_factory=dict)
    is_active: bool = True

    @field_validator("camera_name", "camera_type")
    @classmethod
    def strip_required(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class CameraUpdate(BaseModel):
    """Partial update payload for a camera."""

    model_config = ConfigDict(extra="forbid")

    classroom_id: UUID | None = None
    camera_name: str | None = Field(default=None, min_length=1, max_length=120)
    camera_type: str | None = Field(default=None, min_length=1, max_length=40)
    configuration: dict[str, object] | None = None
    is_active: bool | None = None

    @field_validator("camera_name", "camera_type")
    @classmethod
    def strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> "CameraUpdate":
        for field_name in ("classroom_id", "camera_name", "camera_type", "configuration", "is_active"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        return self


class CameraResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    camera_id: UUID
    classroom_id: UUID
    camera_name: str
    camera_type: str
    configuration: dict[str, object]
    is_active: bool


class SessionCreate(BaseModel):
    """Payload to create an attendance session in an existing classroom."""

    model_config = ConfigDict(extra="forbid")

    classroom_id: UUID
    subject_name: str = Field(..., min_length=1, max_length=160)
    instructor_name: str = Field(..., min_length=1, max_length=160)
    start_time: datetime | None = None
    end_time: datetime | None = None
    session_status: Literal["scheduled", "active"] = "scheduled"

    @field_validator("subject_name", "instructor_name")
    @classmethod
    def strip_required(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_times(self) -> "SessionCreate":
        if self.start_time is not None and self.end_time is not None and self.end_time < self.start_time:
            raise ValueError("end_time must be >= start_time.")
        return self


class SessionUpdate(BaseModel):
    """Partial update payload for session metadata or validated lifecycle status transition."""

    model_config = ConfigDict(extra="forbid")

    subject_name: str | None = Field(default=None, min_length=1, max_length=160)
    instructor_name: str | None = Field(default=None, min_length=1, max_length=160)
    end_time: datetime | None = None
    session_status: Literal["scheduled", "active", "completed", "cancelled"] | None = None

    @field_validator("subject_name", "instructor_name")
    @classmethod
    def strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> "SessionUpdate":
        for field_name in ("subject_name", "instructor_name", "session_status"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        return self


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    session_id: UUID
    classroom_id: UUID
    subject_name: str
    instructor_name: str
    start_time: datetime
    end_time: datetime | None
    session_status: Literal["scheduled", "active", "completed", "cancelled"]


class AttendanceOut(BaseModel):
    session_id: str
    student_id: str
    presence_ratio: float = Field(ge=0, le=1)
    status: Literal["present", "absent", "needs_review"]


class SessionFinalizeRequest(BaseModel):
    """Optional configurable attendance policy for session finalization."""

    model_config = ConfigDict(extra="forbid")

    min_consistent_matches: int = Field(default=2, ge=1, le=100)
    min_presence_duration_s: float | None = Field(default=None, ge=0)
    min_presence_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    max_gap_s: float = Field(default=5.0, ge=0)
    track_ttl_s: float = Field(default=15.0, ge=0)
    enrolled_student_ids: list[UUID] = Field(default_factory=list)


class AttendanceRecordResponse(BaseModel):
    """Persisted attendance record returned by GET /api/attendance/{session_id}."""

    model_config = ConfigDict(from_attributes=True)

    attendance_id: UUID
    session_id: UUID
    student_id: UUID
    first_seen: datetime | None
    last_seen: datetime | None
    presence_duration_seconds: float
    attendance_status: str
    confidence_score: float | None
    verification_status: str
    created_at: datetime


class ManualVerificationRequestResponse(BaseModel):
    """Persisted manual verification queue record (no public image URLs exposed)."""

    model_config = ConfigDict(from_attributes=True)

    request_id: UUID
    session_id: UUID
    student_id: UUID | None
    track_ids: list[str]
    approx_position: dict[str, float] | None
    first_seen_at: datetime
    last_seen_at: datetime
    observed_duration_seconds: float
    reason: str
    recognition_status: str
    teacher_verification_status: str
    evidence_refs: list[str]
    reviewer_id: str | None
    reviewed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class ManualVerificationUpdate(BaseModel):
    """Teacher decision payload for PATCH /api/reviews/{review_id}."""

    model_config = ConfigDict(extra="forbid")

    teacher_verification_status: Literal["pending", "confirmed", "rejected"]
    student_id: UUID | None = Field(
        default=None,
        description="Student UUID to confirm (required when confirming if not already linked).",
    )
    reviewer_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
        description="Reviewer identifier (placeholder until authentication/RBAC is implemented).",
    )


class SessionFinalizeResponse(BaseModel):
    """Summary returned by POST /api/sessions/{session_id}/finalize."""

    session_id: UUID
    attendance_records_created: int
    attendance_records_updated: int
    verification_requests_created: int
    total_attendance_records: int
    total_pending_reviews: int
