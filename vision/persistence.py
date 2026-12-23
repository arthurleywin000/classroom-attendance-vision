"""Batched observation persistence adapter: Vision outputs -> PostgreSQL.

Reuses the existing SQLAlchemy `session_scope()` infrastructure and ORM models
(`AttendanceSession`, `Camera`, `TrackingObservation`). Never creates a second
database engine and never stores raw face images or video blobs.

Schema note: The current `tracking_observations` table does not yet have
`metadata JSONB`, `bbox_xyxy`, `similarity_score`, `association_status`, or
`evidence_ref` columns. Those fields are preserved on `VisionObservationRecord`
and tracked in `FlushResult.unpersisted_extra_fields` instead of being silently
dropped. See `docs/vision_persistence.md` for the proposed minimal migration.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import UUID

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from app.db import AttendanceSession, Camera, TrackingObservation, session_scope  # noqa: E402

VALID_RECOGNITION_STATUSES = {
    "unresolved",
    "matched",
    "unknown",
    "needs_review",
    "rejected_low_quality",
}
VALID_ASSOCIATION_STATUSES = {"associated", "no_face", "ambiguous"}


class PersistenceValidationError(ValueError):
    """Raised when an observation or session/camera relationship fails validation."""


class PersistenceBufferFullError(RuntimeError):
    """Raised when the bounded retry/batch buffer cannot accept new observations."""


@dataclass(frozen=True)
class VisionObservationRecord:
    """Structured vision observation ready for validation and persistence."""

    session_id: UUID
    camera_id: UUID
    observation_timestamp: datetime
    track_id: int | str
    bbox_xyxy: tuple[float, float, float, float] | None = None
    frame_width: int | None = None
    frame_height: int | None = None
    student_id: UUID | None = None
    recognition_status: str = "unresolved"
    identity_similarity: float | None = None
    calibrated_confidence: float | None = None
    association_status: str = "no_face"
    evidence_ref: str | None = None
    track_metadata: dict[str, object] | None = None


@dataclass
class FlushResult:
    """Outcome summary returned by `ObservationBatchWriter.flush()`."""

    persisted: int = 0
    skipped_duplicates: int = 0
    buffered_remaining: int = 0
    failed: bool = False
    error: str | None = None
    unpersisted_extra_fields: set[str] = field(default_factory=set)


def normalize_track_id(track_id: int | str) -> str:
    """Convert an integer or string tracker ID to a stable string identifier."""
    if isinstance(track_id, bool):
        raise PersistenceValidationError("track_id cannot be a boolean.")
    value = str(track_id).strip()
    if not value or len(value) > 80:
        raise PersistenceValidationError("track_id must be 1-80 non-blank characters.")
    return value


def validate_observation(record: VisionObservationRecord) -> None:
    """Validate timestamp, statuses, scores, and optional bounding-box geometry."""
    if record.observation_timestamp.tzinfo is None:
        raise PersistenceValidationError("observation_timestamp must be timezone-aware.")
    normalize_track_id(record.track_id)

    if record.recognition_status not in VALID_RECOGNITION_STATUSES:
        raise PersistenceValidationError(
            f"Invalid recognition_status '{record.recognition_status}'."
        )
    if record.association_status not in VALID_ASSOCIATION_STATUSES:
        raise PersistenceValidationError(
            f"Invalid association_status '{record.association_status}'."
        )

    if record.identity_similarity is not None and not (-1.0 <= record.identity_similarity <= 1.0):
        raise PersistenceValidationError("identity_similarity must be within [-1.0, 1.0].")
    if record.calibrated_confidence is not None and not (0.0 <= record.calibrated_confidence <= 1.0):
        raise PersistenceValidationError("calibrated_confidence must be within [0.0, 1.0].")

    if record.bbox_xyxy is not None:
        x1, y1, x2, y2 = record.bbox_xyxy
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise PersistenceValidationError("bbox_xyxy must satisfy 0 <= x1 < x2 and 0 <= y1 < y2.")
        if record.frame_width is not None and x2 > record.frame_width:
            raise PersistenceValidationError("bbox_xyxy x2 exceeds frame_width.")
        if record.frame_height is not None and y2 > record.frame_height:
            raise PersistenceValidationError("bbox_xyxy y2 exceeds frame_height.")

    if record.track_metadata is not None:
        if not isinstance(record.track_metadata, dict):
            raise PersistenceValidationError("track_metadata must be a dict if provided.")
        try:
            json.dumps(record.track_metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise PersistenceValidationError(
                f"track_metadata must be JSON-serializable without NaN/Inf: {exc}"
            ) from exc


def _build_metadata_dict(record: VisionObservationRecord) -> dict[str, object]:
    """Assemble JSON-serializable observation metadata without losing optional fields."""
    meta: dict[str, object] = {
        "association_status": record.association_status,
    }
    if record.bbox_xyxy is not None:
        meta["bbox_xyxy"] = [float(c) for c in record.bbox_xyxy]
    if record.frame_width is not None:
        meta["frame_width"] = int(record.frame_width)
    if record.frame_height is not None:
        meta["frame_height"] = int(record.frame_height)
    if record.identity_similarity is not None:
        meta["identity_similarity"] = float(record.identity_similarity)
    if record.evidence_ref is not None:
        meta["evidence_ref"] = record.evidence_ref
    if record.track_metadata:
        meta["track_metadata"] = record.track_metadata
    # Final JSON serializability guarantee (also rejects NaN/Infinity).
    try:
        json.dumps(meta, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PersistenceValidationError(
            f"Observation metadata is not JSON-serializable: {exc}"
        ) from exc
    return meta


def _map_to_orm_fields(
    record: VisionObservationRecord,
) -> tuple[TrackingObservation, set[str]]:
    """Map VisionObservationRecord onto `tracking_observations` including `metadata` JSONB."""
    # Preserve ambiguity explicitly by escalating to `needs_review` in existing CHECK enum.
    db_status = record.recognition_status
    if record.association_status == "ambiguous":
        db_status = "needs_review"

    # Keep calibrated confidence strictly separate from raw cosine similarity.
    # Never invent calibrated confidence from a clamped similarity value.
    db_confidence: float | None = (
        float(record.calibrated_confidence)
        if record.calibrated_confidence is not None
        else None
    )

    # Never persist a student_id link unless status is `matched` and association is unambiguous.
    db_student_id = (
        record.student_id
        if (db_status == "matched" and record.association_status != "ambiguous")
        else None
    )

    orm_row = TrackingObservation(
        session_id=record.session_id,
        camera_id=record.camera_id,
        track_id=normalize_track_id(record.track_id),
        student_id=db_student_id,
        confidence_score=db_confidence,
        observation_timestamp=record.observation_timestamp,
        recognition_status=db_status,
        obs_metadata=_build_metadata_dict(record),
    )
    return orm_row, set()


def validate_session_and_camera(session_id: UUID, camera_id: UUID) -> None:
    """Verify session is active, camera is active, and camera belongs to session's classroom."""
    with session_scope() as db:
        sess = db.get(AttendanceSession, session_id)
        if sess is None:
            raise PersistenceValidationError(f"Attendance session not found: {session_id}")
        if sess.session_status != "active":
            raise PersistenceValidationError(
                f"Attendance session {session_id} must be 'active', got '{sess.session_status}'."
            )
        cam = db.get(Camera, camera_id)
        if cam is None:
            raise PersistenceValidationError(f"Camera not found: {camera_id}")
        if not cam.is_active:
            raise PersistenceValidationError(f"Camera {camera_id} is inactive.")
        if cam.classroom_id != sess.classroom_id:
            raise PersistenceValidationError(
                f"Camera {camera_id} does not belong to session {session_id}'s classroom."
            )


class ObservationBatchWriter:
    """Bounded, deduplicating, transaction-safe batched writer for `tracking_observations`."""

    def __init__(
        self,
        session_id: UUID,
        camera_id: UUID,
        *,
        batch_size: int = 20,
        max_buffer_size: int = 500,
        max_dedup_keys: int = 5000,
        validate_on_init: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if max_buffer_size < batch_size:
            raise ValueError("max_buffer_size must be >= batch_size.")

        self.session_id = session_id
        self.camera_id = camera_id
        self.batch_size = batch_size
        self.max_buffer_size = max_buffer_size
        self.max_dedup_keys = max_dedup_keys
        self._buffer: deque[VisionObservationRecord] = deque()
        self._seen_keys: deque[tuple] = deque(maxlen=max_dedup_keys)
        self._seen_set: set[tuple] = set()
        self.skipped_duplicates = 0

        if validate_on_init:
            validate_session_and_camera(session_id, camera_id)

    def _dedup_key(self, record: VisionObservationRecord) -> tuple:
        return (
            record.session_id,
            record.camera_id,
            normalize_track_id(record.track_id),
            record.observation_timestamp.isoformat(),
            record.student_id,
            record.recognition_status,
            record.association_status,
        )

    def _remember_key(self, key: tuple) -> None:
        if len(self._seen_keys) == self.max_dedup_keys:
            oldest = self._seen_keys.popleft()
            self._seen_set.discard(oldest)
        self._seen_keys.append(key)
        self._seen_set.add(key)

    def enqueue(self, record: VisionObservationRecord) -> FlushResult | None:
        """Validate, deduplicate, and buffer an observation; auto-flushes at `batch_size`."""
        if record.session_id != self.session_id or record.camera_id != self.camera_id:
            raise PersistenceValidationError(
                "Observation session_id/camera_id does not match writer binding."
            )
        validate_observation(record)

        key = self._dedup_key(record)
        if key in self._seen_set:
            self.skipped_duplicates += 1
            return None

        if len(self._buffer) >= self.max_buffer_size:
            raise PersistenceBufferFullError(
                f"Observation buffer full ({self.max_buffer_size}); flush or retry before enqueueing."
            )

        self._buffer.append(record)
        self._remember_key(key)
        if len(self._buffer) >= self.batch_size:
            return self.flush()
        return None

    def flush(self) -> FlushResult:
        """Persist buffered observations in timestamp order inside one DB transaction.

        On database failure, the transaction rolls back and records remain buffered
        at the front of the queue so no observations are silently lost.
        """
        if not self._buffer:
            return FlushResult(
                persisted=0,
                skipped_duplicates=self.skipped_duplicates,
                buffered_remaining=0,
            )

        batch = sorted(self._buffer, key=lambda r: r.observation_timestamp)
        self._buffer.clear()

        orm_rows: list[TrackingObservation] = []
        extra_fields: set[str] = set()
        for rec in batch:
            row, extras = _map_to_orm_fields(rec)
            orm_rows.append(row)
            extra_fields.update(extras)

        try:
            with session_scope() as db:
                db.add_all(orm_rows)
            return FlushResult(
                persisted=len(orm_rows),
                skipped_duplicates=self.skipped_duplicates,
                buffered_remaining=len(self._buffer),
                unpersisted_extra_fields=extra_fields,
            )
        except SQLAlchemyError as exc:
            # Re-queue failed batch at front so observations are never silently lost.
            for rec in reversed(batch):
                self._buffer.appendleft(rec)
            return FlushResult(
                persisted=0,
                skipped_duplicates=self.skipped_duplicates,
                buffered_remaining=len(self._buffer),
                failed=True,
                error=type(exc).__name__,
                unpersisted_extra_fields=extra_fields,
            )

    def close(self) -> FlushResult:
        """Flush any remaining buffered observations at session end."""
        return self.flush()

    def __enter__(self) -> "ObservationBatchWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
