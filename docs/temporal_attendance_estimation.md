# Temporal Attendance Estimation Module

**Date:** 2026-12-21  
**Status:** Modular estimation logic and synthetic unit tests complete. **No database migrations modified and no real classroom attendance fabricated.**

---

## 1. Architecture & Core Principle

Implemented in [vision/attendance_estimator.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/attendance_estimator.py), completely decoupled from database persistence, YOLO, ByteTrack, and InsightFace.

**Core separation:**
- **Identity** answers *"Who is associated with this observation?"* (`matched`, `unknown`, `needs_review`, `unresolved`).
- **Presence** answers *"Was this identified student reliably present across the session?"* (accumulated merged time segments, gap handling, configurable policy).
- A single face recognition match **never** marks attendance (`presence_confirmed`).

```mermaid
flowchart LR
    A[Hybrid Pipeline ObservationEvent] --> B[TemporalAttendanceEstimator<br/>TrackTimeline per track_id]
    B --> C[Identity Consistency &<br/>Duplicate/Conflict Guards]
    B --> D[Merged Presence Segments<br/>max_gap_s + track_ttl_s]
    C --> E[finalize_session<br/>Configurable AttendancePolicy]
    D --> E
    E -->|Policy satisfied| F[StudentAttendanceDecision<br/>presence_confirmed]
    E -->|Never observed| G[StudentAttendanceDecision<br/>absent]
    E -->|Unidentified / conflict /<br/>insufficient duration / no policy| H[VerificationRequest<br/>Teacher Review Queue]
```

---

## 2. Attendance States & Transitions

All 7 supported states (`AttendanceState`):
1. `unidentified` — newly created track with no face/identity evidence yet.
2. `temporarily_unidentified` — single match or temporary `unknown` / below-threshold state awaiting more evidence.
3. `identified` — `>= min_consistent_matches` agreeing matches on one track with no conflict or active duplicate owner.
4. `presence_confirmed` — `identified` **and** merged session presence satisfies the configured `AttendancePolicy` at finalization.
5. `pending_manual_verification` — conflicting IDs, duplicate active-track claims, ambiguous face-person association, ambiguous similarity margin, insufficient duration, or no policy configured.
6. `absent` — enrolled student with zero confirmed observations during the session.
7. `rejected` — explicitly dismissed track (e.g., false positive non-student object).

---

## 3. Configurable Policy Rules (`AttendancePolicy`)

No institutional attendance thresholds are hard-coded:
- `min_consistent_matches` (default `2`)
- `min_presence_duration_s` (`None` — must be configured)
- `min_presence_ratio` (`None` — optional `0.0–1.0` ratio of `session_duration_s`)
- `session_duration_s` (`None` — total lecture length)
- `max_gap_s` (`5.0` — temporary detection gaps `<= max_gap_s` stay within one presence segment)
- `track_ttl_s` (`15.0` — inactive tracks marked `expired=True`; reappearing students get merged across `track_id`s once identity is re-confirmed)

If both `min_presence_duration_s` and `min_presence_ratio` are `None`, finalization refuses to invent a threshold and emits `pending_manual_verification` (`no_presence_threshold_configured`).

---

## 4. Database Schema & API Integration (Implemented)

Added **one** new table via Alembic migration [20261221_0002_manual_verification_requests.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/alembic/versions/20261221_0002_manual_verification_requests.py) (revising `20261208_0001`, historical migration untouched):
- ORM model: `ManualVerificationRequest` in [backend/app/db/models.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/db/models.py).
- Partial unique index `uq_mvr_pending_session_student` prevents duplicate pending reviews for the same `(session_id, student_id)` (`student_id IS NOT NULL AND teacher_verification_status = 'pending'`).
- Application-level dedup prevents duplicate anonymous pending requests for the same `(session_id, track_ids, reason)`.
- **Implemented API endpoints** ([backend/app/routers/attendance.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/routers/attendance.py), [backend/app/routers/reviews.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/routers/reviews.py)):
  - `POST /api/sessions/{session_id}/finalize` — idempotent finalization calling `TemporalAttendanceEstimator`, reconstructing `bbox_xyxy`, `frame_width`, `frame_height`, `association_status`, and `evidence_ref` from `TrackingObservation.obs_metadata` (keeping `identity_similarity` strictly separate from calibrated `confidence_score`, handling legacy `{}` and malformed metadata safely, and preserving prior teacher decisions).
  - `GET /api/attendance/{session_id}` — returns persisted `attendance_records` (`404` if session absent).
  - `GET /api/sessions/{session_id}/reviews?status=pending|confirmed|rejected` — lists session verification requests.
  - `PATCH /api/reviews/{review_id}` — teacher confirm/reject with state-transition lock (`409` if already resolved) and duplicate-confirmed-student protection (`409`).
- **Security limitation:** Authentication/RBAC is **not yet implemented**; `reviewer_id` is currently recorded from the request body as a placeholder until auth is added.

---

## 5. Synthetic Unit & Offline Verification Results

*(Live PostgreSQL execution of migration `20261221_0002` and `test_finalize_idempotency_and_review_workflow` awaits Docker Desktop startup.)*
- `alembic upgrade 20261208_0001:20261221_0002 --sql` — exited `0` (verified `CREATE TABLE`, B-tree indexes, partial unique index, version update).
- `alembic downgrade 20261221_0002:20261208_0001 --sql` — exited `0` (verified reverse-order drops).
- `pytest -m "not integration" -v` — **`10 passed, 0 failed`** in `3.15s` (includes `test_manual_verification_ddl_and_partial_unique_index` and `test_openapi_registers_approved_attendance_and_review_routes`).
- `vision/scripts/test_attendance_estimator.py` — **`9/9 passed`**.

---

## 6. Limitations
- Not yet wired to FastAPI routers or PostgreSQL persistence (awaiting review of proposed schema above).
- Real classroom presence accuracy, optimal `min_presence_duration_s`/`min_presence_ratio`, and `max_gap_s` must be calibrated with consented overhead classroom footage and institutional policy.
