# Vision-to-Backend Integration Architecture & Contract

**Date:** 2026-12-21  
**Status:** Design Specification Only — **no integration code or schema changes implemented yet.**

---

## 1. Component & Data-Flow Diagram

```mermaid
flowchart TD
    Cam["Overhead Camera / Video File<br/>(OpenCV VideoCapture)"] --> Worker["Vision Session Worker<br/>(HybridStridePipeline)"]
    subgraph Vision["Vision Subsystem (CPU)"]
        Worker --> YOLO["YOLOPersonDetector<br/>(yolo11n.pt, every frame)"]
        YOLO --> BT["ByteTrackPersonTracker<br/>(every frame, track_id: int)"]
        Worker -->|"stride = 10"| IF["InsightFace buffalo_l<br/>(det+rec only, intra_op=4)"]
        BT --> Assoc["associate_faces_to_tracks<br/>(1-to-1 + ambiguity guard)"]
        IF --> Assoc
        Assoc --> Match["PgVectorIdentityMatcher<br/>(cosine <=> top-K + margin)"]
        BT --> Est["TemporalAttendanceEstimator<br/>(in-memory session state)"]
        Match --> Est
    end

    subgraph Backend["FastAPI + PostgreSQL (localhost:5433)"]
        DB_Sess[("attendance_sessions")]
        DB_Emb[("face_embeddings<br/>vector(512) + HNSW")]
        DB_Obs[("tracking_observations")]
        DB_Att[("attendance_records")]
        DB_Rev[("manual_verification_requests")]
        API_Fin["POST /api/sessions/{id}/finalize"]
        API_Att["GET /api/attendance/{id}"]
        API_Rev["GET /api/sessions/{id}/reviews<br/>PATCH /api/reviews/{id}"]
    end

    Match <-->|"read active templates"| DB_Emb
    Worker -->|"batched writes (per stride / interval)"| DB_Obs
    DB_Sess --- DB_Obs
    API_Fin -->|"reads"| DB_Obs
    API_Fin -->|"idempotent upsert"| DB_Att
    API_Fin -->|"idempotent insert"| DB_Rev
    API_Att --> DB_Att
    API_Rev <--> DB_Rev
```

---

## 2. Module Responsibility Table

| Module | Actual Input | Actual Output | Ownership |
| :--- | :--- | :--- | :--- |
| [vision/detection.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/detection.py) (`YOLOPersonDetector`) | `np.ndarray` BGR frame | `list[PersonDetection]` (`bbox_xyxy`, `confidence`, `class_id=0`) | Person localization every frame |
| [vision/tracking.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/tracking.py) (`ByteTrackPersonTracker`) | `frame`, `(N, 6)` `[x1,y1,x2,y2,conf,cls]` | `list[TrackedPerson]` (`track_id: int`, `bbox_xyxy`, `confidence`, `class_id`) | Temporary within-session body continuity |
| [vision/face_recognition.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/face_recognition.py) (`InsightFaceAnalyzer`) | `np.ndarray` BGR frame | `list[FaceDetection]` (`bbox_xyxy`, `det_score`, `embedding: list[float] \| None`, `landmarks`) | Face detection + 512-D L2-normalized embedding (on stride) |
| [vision/association.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/association.py) (`associate_faces_to_tracks`) | `tracks`, `faces` | `list[TrackFaceAssociation]` (`track_id`, `person_bbox_xyxy`, `face`, `containment_ratio`, `status`: `associated \| no_face \| ambiguous`) | 1-to-1 geometric linking with overlap ambiguity guard |
| [vision/matching.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/matching.py) (`PgVectorIdentityMatcher`) | 512-D embedding | `IdentityMatchResult` (`decision`, `student_id`, `registration_number`, `full_name`, `similarity`, `second_best_similarity`, `margin`) | Open-set pgvector lookup + per-student dedup + margin check |
| [vision/hybrid_stride_pipeline.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/hybrid_stride_pipeline.py) (`HybridStridePipeline`) | `frame`, `frame_index`, `timestamp`, optional `matcher` | `(tracks, identity_manager.tracks, FrameStepMetrics)` | Orchestrates YOLO + BT every frame and IF on `recognition_stride` |
| [vision/face_first_tracking.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/face_first_tracking.py) (`FaceIdentityManager`) | `TrackedPerson`, `IdentityMatchResult` | `TrackIdentityRecord` / `ManualVerificationRecord` | Per-track state, duplicate/conflict guards |
| [vision/attendance_estimator.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/attendance_estimator.py) (`TemporalAttendanceEstimator`) | `ObservationEvent` | `(list[StudentAttendanceDecision], list[VerificationRequest])` | Session presence segments, TTL expiry, final decisions |
| [backend/app/db/session.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/db/session.py) | env `DATABASE_URL` / `POSTGRES_*` | Pooled `Engine`, `get_db()`, `session_scope()` | Transaction-safe DB connectivity |
| [backend/app/routers/reviews.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/routers/reviews.py) | `SessionFinalizeRequest`, `ManualVerificationUpdate` | `SessionFinalizeResponse`, `ManualVerificationRequestResponse` | Idempotent finalization & teacher review updates |
| [backend/app/routers/attendance.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/routers/attendance.py) | `session_id: UUID` | `list[AttendanceRecordResponse]` | Read persisted session attendance |
| [backend/app/routers/sessions.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/routers/sessions.py) | `SessionCreate` | `SessionOut` | **Currently an in-memory stub (`_store`) — see Compatibility Gaps** |

*(Preserved untouched: [vision/interfaces.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/interfaces.py) defines Protocols matching these boundaries.)*

---

## 3. Exact Field Mapping: Vision Outputs → Existing Database Schema

| Vision Output / Runtime Concept | Target Table & Column | Type / Constraint | Transformation / Notes |
| :--- | :--- | :--- | :--- |
| Session identifier (worker arg) | `tracking_observations.session_id` | `UUID NOT NULL FK` | Must exist in `attendance_sessions` |
| Camera identifier (worker arg) | `tracking_observations.camera_id` | `UUID NOT NULL FK` | Must exist in `cameras` |
| `TrackedPerson.track_id` (`int`) | `tracking_observations.track_id` | `VARCHAR(80) NOT NULL` | Cast explicitly: `str(track_id)` |
| `IdentityMatchResult.student_id` (`str \| None`) | `tracking_observations.student_id` | `UUID NULL FK` | `UUID(student_id)` only when `decision == "matched"`; else `None` |
| `IdentityMatchResult.similarity` (`float \| None`) | `tracking_observations.confidence_score` | `REAL NULL CHECK [0,1]` | Clamp/validate `similarity` into `[0.0, 1.0]` before persist |
| Frame UTC timestamp | `tracking_observations.observation_timestamp` | `TIMESTAMPTZ NOT NULL` | `session.start_time + timedelta(seconds=rel_ts)` |
| `IdentityMatchResult.decision` / assoc status | `tracking_observations.recognition_status` | `VARCHAR(30) NOT NULL CHECK` | Map: `matched`, `unknown`, `needs_review`, `unresolved`, `rejected_low_quality` |
| `StudentAttendanceDecision.student_id` | `attendance_records.student_id` | `UUID NOT NULL FK` | Unique with `session_id` |
| `first_seen_ts` / `last_seen_ts` | `attendance_records.first_seen` / `last_seen` | `TIMESTAMPTZ NULL` | Offset from `attendance_sessions.start_time` |
| `presence_duration_s` | `attendance_records.presence_duration` | `INTERVAL NOT NULL >= 0` | `timedelta(seconds=presence_duration_s)` |
| `StudentAttendanceDecision.state` | `attendance_records.attendance_status` | `VARCHAR(30) CHECK` | `presence_confirmed -> present`, `absent -> absent`, else `needs_review` |
| `avg_confidence` | `attendance_records.confidence_score` | `REAL NULL CHECK [0,1]` | Average matched cosine similarity |
| Verification outcome | `attendance_records.verification_status` | `VARCHAR(30) CHECK` | `auto_verified` / `pending` / `teacher_confirmed` / `teacher_overridden` |
| `VerificationRequest.track_ids` | `manual_verification_requests.track_ids` | `JSONB NOT NULL` | List of string track IDs |
| `VerificationRequest.approx_position_xy` | `manual_verification_requests.approx_position` | `JSONB NULL` | `{"cx": float, "cy": float}` *(hint only — never assigns identity)* |
| `VerificationRequest.evidence_refs` | `manual_verification_requests.evidence_refs` | `JSONB NOT NULL` | Private/internal artifact pointers only (no public URLs) |
| `FaceDetection.embedding` (enrolment only) | `face_embeddings.embedding` | `VECTOR(512) NOT NULL` | L2-normalized `float32[512]`, HNSW `vector_cosine_ops` |

---

## 4. Integration Contract Details

- **Frame metadata & timestamps:** Worker attaches monotonic `frame_index`, UTC wall-clock `captured_at`, `frame_width`, and `frame_height` to every frame. Never rely on processing completion time for `observation_timestamp`.
- **Session ID propagation:** A persisted `attendance_sessions.session_id` (and `cameras.camera_id`) must be created before the vision worker starts and passed explicitly into every `ObservationEvent` and batch insert.
- **Embedding representation:** L2-normalized 512-D `float32` list matching `settings.embedding_dimension` (`512`). Never store raw face crops or full videos in PostgreSQL.
- **Unresolved identity handling:** `track_id` is **never** mapped to a `student_id` from seat position alone. Low-confidence, `unknown`, `needs_review`, or `ambiguous` observations persist `student_id=NULL`.
- **Error handling & cleanup:**
  - Camera read failure (`not ok`): log and apply bounded retry/backoff; finalize cleanly on EOF or stop signal.
  - DB write failure: buffer failed batch in memory (capped ring buffer) and retry; do not crash the live tracking loop on a transient DB hiccup.
  - On session shutdown (`finally:`): release `cv2.VideoCapture`, reset tracker & estimator state, flush pending observation batch, and optionally trigger `POST /api/sessions/{session_id}/finalize`.

---

## 5. Compatibility Gaps Identified (Schema & API)

1. **`sessions.py` is still an in-memory stub:** [backend/app/routers/sessions.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/routers/sessions.py) stores sessions in `_store` instead of PostgreSQL `attendance_sessions`, while `finalize`, `attendance`, and `reviews` endpoints require real rows in `attendance_sessions`.
2. **Missing `classrooms` & `cameras` CRUD endpoints:** Required foreign keys for `attendance_sessions` and `tracking_observations` currently have no REST API endpoints.
3. **Lost fields on `tracking_observations`:** The existing table has **no columns** for:
   - `bbox_xyxy` / `frame_width` / `frame_height` (needed so `POST /api/sessions/{id}/finalize` populates real `approx_position` instead of `(0.0, 0.0)`)
   - `association_status` (`associated`, `no_face`, `ambiguous`) — `CHECK` constraint only covers `recognition_status`
   - `evidence_ref` (optional pointer to a cropped/masked review artifact)
   - *Optional future migration:* add a single nullable `metadata JSONB` column (or `bbox` + `association_status` columns) to `tracking_observations`.
4. **No observation-ingestion HTTP endpoint:** Either write directly from the local worker via `session_scope()` (recommended for single-laptop prototype) or add `POST /api/sessions/{session_id}/observations` later for distributed camera workers.
5. **Cosine similarity range guard:** PostgreSQL CHECK enforces `confidence_score BETWEEN 0.0 AND 1.0`, whereas theoretical cosine similarity spans `[-1.0, 1.0]`. Negative similarities must be clamped to `0.0` (or stored as `NULL`) when writing `tracking_observations`.
6. **Authentication/RBAC absent:** `PATCH /api/reviews/{review_id}` still accepts `reviewer_id` from the request body.
7. **Concurrent anonymous pending reviews:** Adding `SELECT ... FOR UPDATE` on `attendance_sessions` inside `finalize_session` will serialize concurrent finalization calls for anonymous review deduplication.

---

## 6. Performance & Reliability Strategy (Current Laptop CPU)

Measured baseline (18-core CPU, 15.6 GB RAM, no GPU):
- **Hybrid `YOLO11n` + `ByteTrack` (every frame) + `InsightFace buffalo_l` (`det+rec`, `intra_op=4`, `recognition_stride=10`):** **`2.56 FPS`** (`~391 ms/frame`, `~724 MB` RSS).
- **Recommended initial persistence strategy:**
  - Do **not** write a PostgreSQL row on every frame for every track.
  - Persist `tracking_observations` **on recognition-stride frames, identity state changes, and track creation/expiration**, flushing in small batches (e.g., every 10–30 rows or 5 seconds) via `session_scope()`.
  - Keep `TemporalAttendanceEstimator` active in memory during the session for zero-latency tracking continuity, while persisting the sampled observations so `POST /api/sessions/{id}/finalize` can replay and finalize idempotently.

---

## 7. Proposed Implementation Sequence (Small Independent Tasks)

1. **DB-backed `classrooms`, `cameras`, and `sessions` routers** (replace in-memory `sessions.py` stub; add rollback-isolated tests).
2. **Optional small Alembic migration** adding `metadata JSONB` (or `bbox_xyxy` + `association_status` + `evidence_ref`) to `tracking_observations` and `SELECT ... FOR UPDATE` in `finalize_session`.
3. **Observation writer adapter (`vision/persistence.py`)** mapping `HybridStridePipeline` outputs to batched `TrackingObservation` rows with clamping, `str(track_id)`, retry buffering, and clean shutdown flush.
4. **End-to-end session runner script (`vision/scripts/run_attendance_session.py`)** wiring camera/video capture → `HybridStridePipeline` → `PgVectorIdentityMatcher` → batched persistence → `POST /api/sessions/{id}/finalize`.
5. **Authentication & RBAC layer** (before exposing `PATCH /api/reviews/{review_id}` or any frontend deployment beyond localhost).
6. **Real classroom calibration & evaluation** using consented volunteer enrolments and overhead classroom clips.

---

## 8. Unresolved Technical Decisions

1. **Direct DB write vs. HTTP ingestion** for `tracking_observations` (direct `session_scope()` is simpler and faster for single-laptop prototype; HTTP endpoint is cleaner for future multi-camera edge workers).
2. **Evidence storage policy** for `evidence_refs` (local encrypted folder vs. no frame crops stored, and retention period).
3. **Calibrated `similarity_threshold`, `margin_threshold`, `min_presence_duration_s`, and `min_presence_ratio`** (must wait for consented overhead footage + institutional attendance policy).
4. **Authentication mechanism** (JWT / session cookie / SSO) for teachers reviewing pending requests.
5. **Whether to add `metadata JSONB` to `tracking_observations`** or keep the current table untouched and pass `approx_position` only from the in-memory session runner.
