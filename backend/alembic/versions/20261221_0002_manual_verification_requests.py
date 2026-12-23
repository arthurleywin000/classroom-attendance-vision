"""Add manual_verification_requests table for teacher attendance review.

Revision ID: 20261221_0002
Revises: 20261208_0001
Create Date: 2026-12-21 11:21:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "20261221_0002"
down_revision: Union[str, Sequence[str], None] = "20261208_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "manual_verification_requests",
        sa.Column(
            "request_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("student_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "track_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("approx_position", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "observed_duration",
            sa.Interval(),
            server_default=sa.text("'0 seconds'::interval"),
            nullable=False,
        ),
        sa.Column("reason", sa.String(length=160), nullable=False),
        sa.Column(
            "recognition_status",
            sa.String(length=30),
            server_default=sa.text("'pending_manual_verification'"),
            nullable=False,
        ),
        sa.Column(
            "teacher_verification_status",
            sa.String(length=30),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column(
            "evidence_refs",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("reviewer_id", sa.String(length=120), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "last_seen_at >= first_seen_at",
            name=op.f("ck_manual_verification_requests_last_seen_after_first_seen"),
        ),
        sa.CheckConstraint(
            "observed_duration >= INTERVAL '0 seconds'",
            name=op.f("ck_manual_verification_requests_observed_duration_non_negative"),
        ),
        sa.CheckConstraint(
            "recognition_status IN ('unidentified', 'temporarily_unidentified', 'unknown', 'pending_manual_verification', 'identified')",
            name=op.f("ck_manual_verification_requests_valid_recognition_status"),
        ),
        sa.CheckConstraint(
            "teacher_verification_status IN ('pending', 'confirmed', 'rejected')",
            name=op.f("ck_manual_verification_requests_valid_teacher_verification_status"),
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["attendance_sessions.session_id"],
            name=op.f("fk_manual_verification_requests_session_id_attendance_sessions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["student_id"],
            ["students.student_id"],
            name=op.f("fk_manual_verification_requests_student_id_students"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("request_id", name=op.f("pk_manual_verification_requests")),
    )
    op.create_index(
        "ix_manual_verification_requests_session_status",
        "manual_verification_requests",
        ["session_id", "teacher_verification_status"],
        unique=False,
    )
    op.create_index(
        "ix_manual_verification_requests_student_id",
        "manual_verification_requests",
        ["student_id"],
        unique=False,
    )
    op.create_index(
        "uq_mvr_pending_session_student",
        "manual_verification_requests",
        ["session_id", "student_id"],
        unique=True,
        postgresql_where=sa.text(
            "student_id IS NOT NULL AND teacher_verification_status = 'pending'"
        ),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_mvr_pending_session_student",
        table_name="manual_verification_requests",
        postgresql_where=sa.text(
            "student_id IS NOT NULL AND teacher_verification_status = 'pending'"
        ),
    )
    op.drop_index(
        "ix_manual_verification_requests_student_id",
        table_name="manual_verification_requests",
    )
    op.drop_index(
        "ix_manual_verification_requests_session_status",
        table_name="manual_verification_requests",
    )
    op.drop_table("manual_verification_requests")
