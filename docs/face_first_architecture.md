# Face-First Attendance Architecture (InsightFace + ByteTrack)

**Date:** 2026-12-21  
**Status:** Prototype evaluated on CPU; existing YOLO hybrid modules and database schema preserved untouched.

---

## 1. Architecture Diagram & Data Flow

```mermaid
flowchart LR
    A[Video Frame] --> B[InsightFace SCRFD<br/>allowed_modules: detection, recognition]
    B --> C[FaceFirstTracker<br/>ByteTrack on face boxes]
    B --> D[ArcFace 512-D Embedding]
    C --> E[FaceIdentityManager<br/>State + Conflict + Dedup Guards]
    D --> F[pgvector Cosine Matching<br/>Configurable Threshold]
    F --> E
    E -->|identified| G[Confirmed Session Identity]
    E -->|unresolved / unknown / conflict<br/>at session end| H[ManualVerificationRecord<br/>Teacher Review Queue]
```

**New Prototype Module:** [vision/face_first_tracking.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/face_first_tracking.py)  
**Benchmark Script:** [vision/scripts/benchmark_face_first.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/scripts/benchmark_face_first.py)

---

## 2. Identity State Transitions

States implemented in `FaceIdentityManager`:
- **`temporarily_unidentified`**: Initial state for a new face track, or when a threshold is unset (`unresolved`) or fewer than `min_consistent_matches` (default `2`) consistent matches have been seen.
- **`identified`**: Assigned only when `>= min_consistent_matches` agreeing `"matched"` observations exist, with no conflicting identity inside the track and no duplicate claim across another active track.
- **`unknown`**: Below the calibrated similarity threshold (open-set rejection).
- **`pending_manual_verification`**: Triggered by conflicting student IDs inside one track, duplicate `student_id` claims across two active tracks, ambiguous similarity margins (`needs_review`), or any track remaining `temporarily_unidentified` at session end.

```mermaid
stateDiagram-v2
    [*] --> temporarily_unidentified
    temporarily_unidentified --> identified : ">= 2 consistent matches & no conflict/dup"
    temporarily_unidentified --> unknown : "similarity < threshold"
    temporarily_unidentified --> pending_manual_verification : "conflict / ambiguous margin / session end"
    identified --> pending_manual_verification : "conflicting ID or stronger duplicate track"
```

---

## 3. Tracking Limitations & Recovery Strategy

**Verified ByteTrack limitation (`occlusion_expiration_new_id_verified`):**
- ByteTrack uses motion (Kalman filter + IoU) on face bounding boxes.
- During a **short** gap (≤ `track_buffer` frames), ByteTrack can retain the track ID.
- When a face disappears **longer than `track_buffer`** (e.g., student looks down at a laptop/notebook or turns away in an overhead camera view), ByteTrack expires the track and assigns a **new `track_id`** upon reappearance.
- **Recovery strategy required:**
  1. **Embedding-based re-identification (primary for face-first):** When a new face track becomes visible and matches an already-enrolled `student_id`, merge its presence timeline into the student's session record (never by `track_id` alone).
  2. **Body-track bridge (why YOLO still matters overhead):** When faces are continuously hidden (downward head pose), only a **person/body detector + tracker** can maintain presence continuity between visible-face moments.

---

## 4. Manual Verification Workflow (Design Only — No Schema Changes)

`ManualVerificationRecord` dataclass (emitted by `FaceIdentityManager.finalize_session()`):
- `session_id`: lecture session identifier
- `track_id`: temporary ByteTrack face track ID
- `approx_position_xy`: normalized `(cx, cy)` frame coordinate *(contextual hint only — **never** used alone to assign identity)*
- `first_seen_ts` / `last_seen_ts`: observed time span
- `evidence_frame_indices`: capped list of representative frame indices (for teacher review UI)
- `recognition_status`: final identity state (`unknown` / `pending_manual_verification`)
- `teacher_verification_status`: `"pending"` (teacher confirms / overrides / dismisses)
- `candidate_student_id` & `reason`: optional hint + conflict/ambiguity reason

**Proposed future DB / API additions (not applied yet):**
- Extend a dedicated `manual_verification_requests` table (linking `session_id`, `track_id`, `approx_position` JSONB, timestamps, evidence URI, `recognition_status`, `teacher_verification_status`, `reviewer_id`, `reviewed_at`) via a future Alembic migration after overhead validation.
- Proposed REST endpoints: `GET /api/sessions/{session_id}/reviews` and `PATCH /api/reviews/{review_id}`.

---

## 5. Performance Comparison (CPU, 6-Frame Smoke Sequence)

All runs executed on the same 6-frame `1280×720` sequence (5× bundled `zidane.jpg` with 2 real faces + 1× blank frame). *(Smoke test only — not classroom accuracy.)*

| Pipeline | Load Time | Det Latency | Rec Latency | Track Latency | Total Latency | FPS | Peak RSS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. InsightFace alone** (`buffalo_l`, `det+rec` only) | `7.25 s` | `877.77 ms` | `2087.38 ms` | — | `2965.15 ms` | **`0.34`** | `645.27 MB` |
| **2. InsightFace + ByteTrack** (`det+rec` only) | `7.25 s` | `810.34 ms` | `1871.03 ms` | `5.16 ms` | **`2686.53 ms`** | **`0.37`** | **`645.27 MB`** |
| **3. YOLO11n + ByteTrack + InsightFace** (all 5 `buffalo_l` modules)* | `13.58 s` | `1231.45 ms` (YOLO) | `9165.06 ms` (IF all 5) | `4.28 ms` | `10405.38 ms` | `0.10` | `911.68 MB` |

*\*Hybrid reference taken from the prior executed run documented in [docs/insightface_integration.md](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/docs/insightface_integration.md).*

**Unit tests passed (synthetic):** `consistent_match_confirmation`, `duplicate_student_guard`, `conflicting_identity_guard`, `manual_verification_records`, and `occlusion_expiration_new_id_verified`.

---

## 6. Comparison & Recommendation for Overhead-Camera Classrooms

| Dimension | Face-First (InsightFace + ByteTrack) | Hybrid (YOLO11 + ByteTrack + InsightFace) |
| :--- | :--- | :--- |
| **CPU Speed & RAM** | **~3.9× faster (`0.37 FPS`), ~266 MB less RAM** | Slower (`0.10 FPS`, thread contention) |
| **Visible-face ID tracking** | Clean, simpler (no face-to-body association step) | Requires geometric association |
| **Head-down / occluded continuity** | **Weak** — loses tracks whenever face disappears > `track_buffer` | **Strong** — body box persists while student writes/reads |
| **Presence duration estimation** | Underestimates presence when faces face away | More accurate across whole lecture |
| **Implementation complexity** | Lower | Higher |

**Recommendation:**
- Use **Face-First (`allowed_modules=['detection', 'recognition']`)** for **CPU prototyping, enrolment, and quick front/elevated-angle validation** where speed and simplicity matter most.
- For the **final overhead-camera classroom attendance system**, keep the **YOLO11 + ByteTrack option preserved** because students frequently look down or turn away from an overhead camera; combining body continuity with periodic (stride-based) `allowed_modules=['detection', 'recognition']` InsightFace queries gives the best balance of presence accuracy and CPU efficiency.
