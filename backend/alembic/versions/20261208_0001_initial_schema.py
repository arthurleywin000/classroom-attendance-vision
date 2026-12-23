"""Initial classroom attendance schema with pgvector HNSW index.

Revision ID: 20261208_0001
Revises:
Create Date: 2026-12-08 06:42:00.000000

"""
from typing import Sequence, Union

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.settings import settings

# revision identifiers, used by Alembic.
revision: str = "20261208_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "students",
        sa.Column(
            "student_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("registration_number", sa.String(length=40), nullable=False),
        sa.Column("full_name", sa.String(length=160), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=True),
        sa.Column("department", sa.String(length=120), nullable=True),
        sa.Column("semester", sa.SmallInteger(), nullable=True),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "semester IS NULL OR (semester >= 1 AND semester <= 16)",
            name=op.f("ck_students_semester_range"),
        ),
        sa.PrimaryKeyConstraint("student_id", name=op.f("pk_students")),
        sa.UniqueConstraint("email", name=op.f("uq_students_email")),
        sa.UniqueConstraint("registration_number", name=op.f("uq_students_registration_number")),
    )

    op.create_table(
        "classrooms",
        sa.Column(
            "classroom_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("classroom_name", sa.String(length=120), nullable=False),
        sa.Column("building", sa.String(length=120), nullable=False),
        sa.Column("capacity", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("capacity > 0", name=op.f("ck_classrooms_capacity_positive")),
        sa.PrimaryKeyConstraint("classroom_id", name=op.f("pk_classrooms")),
        sa.UniqueConstraint("building", "classroom_name", name="building_classroom_name"),
    )

    op.create_table(
        "cameras",
        sa.Column(
            "camera_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("classroom_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("camera_name", sa.String(length=120), nullable=False),
        sa.Column(
            "camera_type",
            sa.String(length=40),
            server_default=sa.text("'overhead_rgb'"),
            nullable=False,
        ),
        sa.Column(
            "configuration",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["classroom_id"],
            ["classrooms.classroom_id"],
            name=op.f("fk_cameras_classroom_id_classrooms"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("camera_id", name=op.f("pk_cameras")),
        sa.UniqueConstraint("classroom_id", "camera_name", name="classroom_camera_name"),
    )
    op.create_index("ix_cameras_classroom_id", "cameras", ["classroom_id"], unique=False)

    op.create_table(
        "attendance_sessions",
        sa.Column(
            "session_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("classroom_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("subject_name", sa.String(length=160), nullable=False),
        sa.Column("instructor_name", sa.String(length=160), nullable=False),
        sa.Column(
            "start_time",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("end_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "session_status",
            sa.String(length=30),
            server_default=sa.text("'scheduled'"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "end_time IS NULL OR end_time >= start_time",
            name=op.f("ck_attendance_sessions_end_after_start"),
        ),
        sa.CheckConstraint(
            "session_status IN ('scheduled', 'active', 'completed', 'cancelled')",
            name=op.f("ck_attendance_sessions_valid_session_status"),
        ),
        sa.ForeignKeyConstraint(
            ["classroom_id"],
            ["classrooms.classroom_id"],
            name=op.f("fk_attendance_sessions_classroom_id_classrooms"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("session_id", name=op.f("pk_attendance_sessions")),
    )
    op.create_index(
        "ix_attendance_sessions_classroom_start",
        "attendance_sessions",
        ["classroom_id", "start_time"],
        unique=False,
    )
    op.create_index(
        "ix_attendance_sessions_status",
        "attendance_sessions",
        ["session_status"],
        unique=False,
    )

    op.create_table(
        "face_embeddings",
        sa.Column(
            "embedding_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("embedding", Vector(settings.embedding_dimension), nullable=False),
        sa.Column(
            "model_name",
            sa.String(length=80),
            server_default=sa.text("'ArcFace'"),
            nullable=False,
        ),
        sa.Column(
            "model_version",
            sa.String(length=80),
            server_default=sa.text("'buffalo_l'"),
            nullable=False,
        ),
        sa.Column("quality_score", sa.Float(precision=24), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "quality_score IS NULL OR (quality_score >= 0.0 AND quality_score <= 1.0)",
            name=op.f("ck_face_embeddings_quality_score_range"),
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_face_embeddings_student_id_students"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("embedding_id", name=op.f("pk_face_embeddings")),
    )
    op.create_index(
        "ix_face_embeddings_student_id", "face_embeddings", ["student_id"], unique=False
    )
    op.create_index(
        "ix_face_embeddings_model",
        "face_embeddings",
        ["model_name", "model_version"],
        unique=False,
    )
    op.create_index(
        "ix_face_embeddings_embedding_hnsw",
        "face_embeddings",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={
            "m": settings.hnsw_m,
            "ef_construction": settings.hnsw_ef_construction,
        },
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "tracking_observations",
        sa.Column(
            "observation_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("camera_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("track_id", sa.String(length=80), nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("confidence_score", sa.Float(precision=24), nullable=True),
        sa.Column(
            "observation_timestamp",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "recognition_status",
            sa.String(length=30),
            server_default=sa.text("'unresolved'"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0.0 AND confidence_score <= 1.0)",
            name=op.f("ck_tracking_observations_confidence_score_range"),
        ),
        sa.CheckConstraint(
            "recognition_status IN ('unresolved', 'matched', 'unknown', 'needs_review', 'rejected_low_quality')",
            name=op.f("ck_tracking_observations_valid_recognition_status"),
        ),
        sa.ForeignKeyConstraint(
            ["camera_id"],
            ["cameras.camera_id"],
            name=op.f("fk_tracking_observations_camera_id_cameras"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["attendance_sessions.session_id"],
            name=op.f("fk_tracking_observations_session_id_attendance_sessions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_tracking_observations_student_id_students"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("observation_id", name=op.f("pk_tracking_observations")),
    )
    op.create_index(
        "ix_tracking_observations_session_ts",
        "tracking_observations",
        ["session_id", "observation_timestamp"],
        unique=False,
    )
    op.create_index(
        "ix_tracking_observations_session_track",
        "tracking_observations",
        ["session_id", "track_id"],
        unique=False,
    )
    op.create_index(
        "ix_tracking_observations_student_id",
        "tracking_observations",
        ["student_id"],
        unique=False,
    )
    op.create_index(
        "ix_tracking_observations_status",
        "tracking_observations",
        ["recognition_status"],
        unique=False,
    )

    op.create_table(
        "attendance_records",
        sa.Column(
            "attendance_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "presence_duration",
            sa.Interval(),
            server_default=sa.text("'0 seconds'::interval"),
            nullable=False,
        ),
        sa.Column(
            "attendance_status",
            sa.String(length=30),
            server_default=sa.text("'needs_review'"),
            nullable=False,
        ),
        sa.Column("confidence_score", sa.Float(precision=24), nullable=True),
        sa.Column(
            "verification_status",
            sa.String(length=30),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "last_seen IS NULL OR first_seen IS NULL OR last_seen >= first_seen",
            name=op.f("ck_attendance_records_last_seen_after_first_seen"),
        ),
        sa.CheckConstraint(
            "presence_duration >= INTERVAL '0 seconds'",
            name=op.f("ck_attendance_records_presence_duration_non_negative"),
        ),
        sa.CheckConstraint(
            "attendance_status IN ('present', 'absent', 'late', 'needs_review')",
            name=op.f("ck_attendance_records_valid_attendance_status"),
        ),
        sa.CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0.0 AND confidence_score <= 1.0)",
            name=op.f("ck_attendance_records_confidence_score_range"),
        ),
        sa.CheckConstraint(
            "verification_status IN ('pending', 'auto_verified', 'teacher_confirmed', 'teacher_overridden')",
            name=op.f("ck_attendance_records_valid_verification_status"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["attendance_sessions.session_id"],
            name=op.f("fk_attendance_records_session_id_attendance_sessions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_attendance_records_student_id_students"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("attendance_id", name=op.f("pk_attendance_records")),
        sa.UniqueConstraint("session_id", "student_id", name="session_student"),
    )
    op.create_index(
        "ix_attendance_records_session_id", "attendance_records", ["session_id"], unique=False
    )
    op.create_index(
        "ix_attendance_records_student_id", "attendance_records", ["student_id"], unique=False
    )
    op.create_index(
        "ix_attendance_records_status", "attendance_records", ["attendance_status"], unique=False
    )
    op.create_index(
        "ix_attendance_records_verification",
        "attendance_records",
        ["verification_status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_attendance_records_verification", table_name="attendance_records")
    op.drop_index("ix_attendance_records_status", table_name="attendance_records")
    op.drop_index("ix_attendance_records_student_id", table_name="attendance_records")
    op.drop_index("ix_attendance_records_session_id", table_name="attendance_records")
    op.drop_table("attendance_records")

    op.drop_index("ix_tracking_observations_status", table_name="tracking_observations")
    op.drop_index("ix_tracking_observations_student_id", table_name="tracking_observations")
    op.drop_index("ix_tracking_observations_session_track", table_name="tracking_observations")
    op.drop_index("ix_tracking_observations_session_ts", table_name="tracking_observations")
    op.drop_table("tracking_observations")

    op.drop_index(
        "ix_face_embeddings_embedding_hnsw",
        table_name="face_embeddings",
        postgresql_using="hnsw",
    )
    op.drop_index("ix_face_embeddings_model", table_name="face_embeddings")
    op.drop_index("ix_face_embeddings_student_id", table_name="face_embeddings")
    op.drop_table("face_embeddings")

    op.drop_index("ix_attendance_sessions_status", table_name="attendance_sessions")
    op.drop_index("ix_attendance_sessions_classroom_start", table_name="attendance_sessions")
    op.drop_table("attendance_sessions")

    op.drop_index("ix_cameras_classroom_id", table_name="cameras")
    op.drop_table("cameras")

    op.drop_table("classrooms")
    op.drop_table("students")
