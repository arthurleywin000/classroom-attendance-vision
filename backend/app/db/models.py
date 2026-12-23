from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Interval,
    SmallInteger,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.settings import settings


class Student(Base):
    """Enrolled student identity metadata (no raw images stored)."""

    __tablename__ = "students"
    __table_args__ = (
        CheckConstraint("semester IS NULL OR (semester >= 1 AND semester <= 16)", name="semester_range"),
    )

    student_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    registration_number: Mapped[str] = mapped_column(String(40), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    department: Mapped[str | None] = mapped_column(String(120), nullable=True)
    semester: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    face_embeddings: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )
    tracking_observations: Mapped[list["TrackingObservation"]] = relationship(back_populates="student")
    attendance_records: Mapped[list["AttendanceRecord"]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )
    manual_verification_requests: Mapped[list["ManualVerificationRequest"]] = relationship(
        back_populates="student"
    )


class Classroom(Base):
    """Physical classroom monitored by one or more cameras."""

    __tablename__ = "classrooms"
    __table_args__ = (
        UniqueConstraint("building", "classroom_name", name="building_classroom_name"),
        CheckConstraint("capacity > 0", name="capacity_positive"),
    )

    classroom_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    classroom_name: Mapped[str] = mapped_column(String(120), nullable=False)
    building: Mapped[str] = mapped_column(String(120), nullable=False)
    capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    cameras: Mapped[list["Camera"]] = relationship(back_populates="classroom")
    attendance_sessions: Mapped[list["AttendanceSession"]] = relationship(back_populates="classroom")


class Camera(Base):
    """Camera device assigned to a classroom (metadata & non-secret config only)."""

    __tablename__ = "cameras"
    __table_args__ = (
        UniqueConstraint("classroom_id", "camera_name", name="classroom_camera_name"),
        Index("ix_cameras_classroom_id", "classroom_id"),
    )

    camera_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    classroom_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("classrooms.classroom_id", ondelete="RESTRICT"),
        nullable=False,
    )
    camera_name: Mapped[str] = mapped_column(String(120), nullable=False)
    camera_type: Mapped[str] = mapped_column(
        String(40), nullable=False, server_default=text("'overhead_rgb'")
    )
    configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))

    classroom: Mapped["Classroom"] = relationship(back_populates="cameras")
    tracking_observations: Mapped[list["TrackingObservation"]] = relationship(back_populates="camera")


class AttendanceSession(Base):
    """Scheduled or active lecture session for a classroom."""

    __tablename__ = "attendance_sessions"
    __table_args__ = (
        CheckConstraint("end_time IS NULL OR end_time >= start_time", name="end_after_start"),
        CheckConstraint(
            "session_status IN ('scheduled', 'active', 'completed', 'cancelled')",
            name="valid_session_status",
        ),
        Index("ix_attendance_sessions_classroom_start", "classroom_id", "start_time"),
        Index("ix_attendance_sessions_status", "session_status"),
    )

    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    classroom_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("classrooms.classroom_id", ondelete="RESTRICT"),
        nullable=False,
    )
    subject_name: Mapped[str] = mapped_column(String(160), nullable=False)
    instructor_name: Mapped[str] = mapped_column(String(160), nullable=False)
    start_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    end_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    session_status: Mapped[str] = mapped_column(
        String(30), nullable=False, server_default=text("'scheduled'")
    )

    classroom: Mapped["Classroom"] = relationship(back_populates="attendance_sessions")
    tracking_observations: Mapped[list["TrackingObservation"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    attendance_records: Mapped[list["AttendanceRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    manual_verification_requests: Mapped[list["ManualVerificationRequest"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class FaceEmbedding(Base):
    """Enrolled facial feature vector for similarity search (pgvector + HNSW)."""

    __tablename__ = "face_embeddings"
    __table_args__ = (
        CheckConstraint(
            "quality_score IS NULL OR (quality_score >= 0.0 AND quality_score <= 1.0)",
            name="quality_score_range",
        ),
        Index("ix_face_embeddings_student_id", "student_id"),
        Index("ix_face_embeddings_model", "model_name", "model_version"),
        Index(
            "ix_face_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={
                "m": settings.hnsw_m,
                "ef_construction": settings.hnsw_ef_construction,
            },
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    embedding_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    student_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("students.student_id", ondelete="CASCADE"),
        nullable=False,
    )
    embedding: Mapped[list[float]] = mapped_column(
        Vector(settings.embedding_dimension), nullable=False
    )
    model_name: Mapped[str] = mapped_column(
        String(80), nullable=False, server_default=text("'ArcFace'")
    )
    model_version: Mapped[str] = mapped_column(
        String(80), nullable=False, server_default=text("'buffalo_l'")
    )
    quality_score: Mapped[float | None] = mapped_column(Float(precision=24), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    student: Mapped["Student"] = relationship(back_populates="face_embeddings")


class TrackingObservation(Base):
    """Temporary track-level observation metadata (track_id != student identity)."""

    __tablename__ = "tracking_observations"
    __table_args__ = (
        CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0.0 AND confidence_score <= 1.0)",
            name="confidence_score_range",
        ),
        CheckConstraint(
            "recognition_status IN ('unresolved', 'matched', 'unknown', 'needs_review', 'rejected_low_quality')",
            name="valid_recognition_status",
        ),
        Index("ix_tracking_observations_session_ts", "session_id", "observation_timestamp"),
        Index("ix_tracking_observations_session_track", "session_id", "track_id"),
        Index("ix_tracking_observations_student_id", "student_id"),
        Index("ix_tracking_observations_status", "recognition_status"),
    )

    observation_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("attendance_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    camera_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("cameras.camera_id", ondelete="RESTRICT"),
        nullable=False,
    )
    track_id: Mapped[str] = mapped_column(String(80), nullable=False)
    student_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("students.student_id", ondelete="SET NULL"),
        nullable=True,
    )
    confidence_score: Mapped[float | None] = mapped_column(Float(precision=24), nullable=True)
    observation_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    recognition_status: Mapped[str] = mapped_column(
        String(30), nullable=False, server_default=text("'unresolved'")
    )
    # Mapped to DB column "metadata" because `metadata` is reserved on SQLAlchemy DeclarativeBase.
    obs_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    session: Mapped["AttendanceSession"] = relationship(back_populates="tracking_observations")
    camera: Mapped["Camera"] = relationship(back_populates="tracking_observations")
    student: Mapped["Student | None"] = relationship(back_populates="tracking_observations")


class AttendanceRecord(Base):
    """Session-level student attendance summary and verification state."""

    __tablename__ = "attendance_records"
    __table_args__ = (
        UniqueConstraint("session_id", "student_id", name="session_student"),
        CheckConstraint(
            "last_seen IS NULL OR first_seen IS NULL OR last_seen >= first_seen",
            name="last_seen_after_first_seen",
        ),
        CheckConstraint(
            "presence_duration >= INTERVAL '0 seconds'",
            name="presence_duration_non_negative",
        ),
        CheckConstraint(
            "attendance_status IN ('present', 'absent', 'late', 'needs_review')",
            name="valid_attendance_status",
        ),
        CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0.0 AND confidence_score <= 1.0)",
            name="confidence_score_range",
        ),
        CheckConstraint(
            "verification_status IN ('pending', 'auto_verified', 'teacher_confirmed', 'teacher_overridden')",
            name="valid_verification_status",
        ),
        Index("ix_attendance_records_session_id", "session_id"),
        Index("ix_attendance_records_student_id", "student_id"),
        Index("ix_attendance_records_status", "attendance_status"),
        Index("ix_attendance_records_verification", "verification_status"),
    )

    attendance_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("attendance_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    student_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("students.student_id", ondelete="CASCADE"),
        nullable=False,
    )
    first_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    presence_duration: Mapped[timedelta] = mapped_column(
        Interval, nullable=False, server_default=text("'0 seconds'::interval")
    )
    attendance_status: Mapped[str] = mapped_column(
        String(30), nullable=False, server_default=text("'needs_review'")
    )
    confidence_score: Mapped[float | None] = mapped_column(Float(precision=24), nullable=True)
    verification_status: Mapped[str] = mapped_column(
        String(30), nullable=False, server_default=text("'pending'")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    session: Mapped["AttendanceSession"] = relationship(back_populates="attendance_records")
    student: Mapped["Student"] = relationship(back_populates="attendance_records")


class ManualVerificationRequest(Base):
    """Teacher manual verification queue item for unresolved or conflicting attendance cases.

    Note: No user/auth model exists yet, so `reviewer_id` stores an external reviewer
    identifier string. `approx_position` is contextual only and must never assign identity.
    """

    __tablename__ = "manual_verification_requests"
    __table_args__ = (
        CheckConstraint("last_seen_at >= first_seen_at", name="last_seen_after_first_seen"),
        CheckConstraint(
            "observed_duration >= INTERVAL '0 seconds'",
            name="observed_duration_non_negative",
        ),
        CheckConstraint(
            "recognition_status IN ('unidentified', 'temporarily_unidentified', 'unknown', 'pending_manual_verification', 'identified')",
            name="valid_recognition_status",
        ),
        CheckConstraint(
            "teacher_verification_status IN ('pending', 'confirmed', 'rejected')",
            name="valid_teacher_verification_status",
        ),
        Index(
            "ix_manual_verification_requests_session_status",
            "session_id",
            "teacher_verification_status",
        ),
        Index("ix_manual_verification_requests_student_id", "student_id"),
        Index(
            "uq_mvr_pending_session_student",
            "session_id",
            "student_id",
            unique=True,
            postgresql_where=text(
                "student_id IS NOT NULL AND teacher_verification_status = 'pending'"
            ),
        ),
    )

    request_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("attendance_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    student_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("students.student_id", ondelete="SET NULL"),
        nullable=True,
    )
    track_ids: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    approx_position: Mapped[dict[str, float] | None] = mapped_column(JSONB, nullable=True)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_duration: Mapped[timedelta] = mapped_column(
        Interval, nullable=False, server_default=text("'0 seconds'::interval")
    )
    reason: Mapped[str] = mapped_column(String(160), nullable=False)
    recognition_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        server_default=text("'pending_manual_verification'"),
    )
    teacher_verification_status: Mapped[str] = mapped_column(
        String(30), nullable=False, server_default=text("'pending'")
    )
    evidence_refs: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    reviewer_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    session: Mapped["AttendanceSession"] = relationship(
        back_populates="manual_verification_requests"
    )
    student: Mapped["Student | None"] = relationship(
        back_populates="manual_verification_requests"
    )
