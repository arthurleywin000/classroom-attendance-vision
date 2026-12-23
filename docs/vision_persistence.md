# Vision-to-PostgreSQL Persistence Adapter

**Date:** 2026-12-21  
**Module:** [vision/persistence.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/persistence.py)  
**Test Suite:** [backend/tests/test_vision_persistence.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/tests/test_vision_persistence.py)

---

## 1. Architecture & Data Flow

```mermaid
flowchart LR
    A[HybridStridePipeline Outputs] --> B[VisionObservationRecord]
    B --> C[ObservationBatchWriter<br/>Validate + Dedup + Bounded Buffer]
    C -->|batch_size or close()| D[app.db.session_scope()]
    D --> E[(tracking_observations)]
    D -->|SQLAlchemyError| F[Rollback & Re-queue at Front]
```

- Reuses the existing SQLAlchemy `session_scope()` and `TrackingObservation`, `AttendanceSession`, and `Camera` ORM models (no second engine).
- Never stores raw face images or video blobs in PostgreSQL.

---

## 2. Actual Field Mapping (`VisionObservationRecord` → `tracking_observations`)

| Vision Field | DB Column | Notes |
| :--- | :--- | :--- |
| `session_id` | `session_id` | Validated existing & `active` `attendance_sessions` row |
| `camera_id` | `camera_id` | Validated existing, `is_active=True`, matching `classroom_id` |
| `observation_timestamp` | `observation_timestamp` | Must be timezone-aware; sorted ascending per batch |
| `track_id` (`int \| str`) | `track_id` (`VARCHAR(80)`) | Converted via `normalize_track_id()` (rejects bool/blank) |
| `student_id` | `student_id` (nullable) | Only persisted when `db_status == 'matched'` and unambiguous |
| `recognition_status` | `recognition_status` | `ambiguous` association escalates to `needs_review` |
| `calibrated_confidence` | `confidence_score` (`[0, 1]`) | Stored **only** when calibrated confidence is supplied; never invented from raw similarity |
| `identity_similarity`, `bbox_xyxy`, `frame_width`, `frame_height`, `association_status`, `evidence_ref`, `track_metadata` | `metadata` (`JSONB NOT NULL DEFAULT '{}'::jsonb`) | Persisted in full (`TrackingObservation.obs_metadata` in Python to avoid collision with `Base.metadata`); validated JSON-serializable without `NaN`/`Infinity` |

---

## 3. Batching, Deduplication & Failure Recovery

- **Batching:** Buffers records in memory up to `batch_size` (default `20`), flushes in timestamp order inside one transaction, and flushes remainder via `close()` / context manager.
- **Bounded memory:** Raises `PersistenceBufferFullError` when `len(buffer) >= max_buffer_size` (default `500`).
- **Deduplication:** Bounded FIFO key cache (`max_dedup_keys=5000`) skips identical `(session_id, camera_id, track_id, timestamp, student_id, recognition_status, association_status)` records.
- **Failure recovery:** On `SQLAlchemyError`, rolls back the transaction and re-queues the failed batch at the front of the deque (`FlushResult.failed=True`, `error=<ExceptionType>`).

---

## 4. Migration Applied (`20261221_0003`)

Applied via Alembic migration [20261221_0003_tracking_obs_metadata.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/alembic/versions/20261221_0003_tracking_obs_metadata.py) (revises `20261221_0002`, historical migrations untouched):

```sql
ALTER TABLE tracking_observations
    ADD COLUMN metadata JSONB NOT NULL DEFAULT '{}'::jsonb;
```

Upgrade, downgrade (`20261221_0002`), and re-upgrade to `20261221_0003 (head)` were executed and verified against live PostgreSQL 16.16.

`POST /api/sessions/{session_id}/finalize` now consumes `TrackingObservation.obs_metadata` via `_reconstruct_observation_event()` so real normalized seat positions, `ambiguous` association flags, and `evidence_refs` survive into `manual_verification_requests` while remaining backward-compatible with empty `{}` legacy rows and keeping `identity_similarity` separate from `confidence_score`.
