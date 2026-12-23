# End-to-End Video Attendance Runner — Design Specification

**Date:** 2026-12-21  
**Target Script (NOT implemented yet):** `vision/scripts/run_attendance_session.py`  
**Status:** Design specification only — no existing code, models, migrations, or APIs modified.

---

## 1. Execution Flow Diagram

```mermaid
flowchart TD
    Args["CLI / Config<br/>(video, session_id, camera_id, stride, batch)"] --> Val["ObservationBatchWriter.__init__<br/>validate_session_and_camera()"]
    Val --> Src["VideoSource Adapter<br/>(FileVideoSource initially;<br/>Webcam/RTSP future)"]
    Src -->|"read() -> FramePacket"| Pipe["Hybrid Vision Loop<br/>(YOLO11n + ByteTrack every frame;<br/>InsightFace det+rec on stride)"]
    Pipe --> Match["PgVectorIdentityMatcher<br/>(configurable provisional threshold)"]
    Match --> Est["TemporalAttendanceEstimator<br/>(in-memory session state only)"]
    Match --> Build["Build VisionObservationRecord<br/>(with bbox, similarity, association_status)"]
    Build --> Writer["ObservationBatchWriter.enqueue()<br/>(dedup + bounded buffer + batched flush)"]
    Writer --> DB[("PostgreSQL<br/>tracking_observations + metadata JSONB")]
    Pipe -->|"EOF / Ctrl+C / Error"| Clean["finally: writer.close() + src.release()<br/>+ print JSON runtime metrics"]
    Clean --> Manual["STOP — No Auto-Finalization<br/>(explicit POST /api/sessions/{id}/finalize)"]
```

---

## 2. Module Responsibility Table & Exact Interface Contracts

| Component | Exact Constructor / Signature | Return Value | Failure / Error Conditions |
| :--- | :--- | :--- | :--- |
| `YOLOPersonDetector` (`vision/detection.py`) | `(model_path, conf_threshold=0.25, imgsz=640, device="cpu", person_class_id=0)` → `.load()`, `.detect(frame)` | `list[PersonDetection]` | Invalid `conf_threshold`/`imgsz` → `ValueError`; `None`/empty/2D frame → `[]` |
| `ByteTrackPersonTracker` (`vision/tracking.py`) | `(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.6, track_buffer=30, match_thresh=0.8, fuse_score=True, frame_rate=30)` → `.update(frame, det_array)`, `.reset()` | `list[TrackedPerson]` (`track_id: int`) | Bad ndarray shape (not `(N,6)`) → `ValueError`; empty/None → `[]` |
| `build_optimized_insightface` (`vision/hybrid_stride_pipeline.py`) | `(model_pack="buffalo_l", det_size=(640,640), intra_op_threads=4, inter_op_threads=1)` | `(FaceAnalysis, load_s)` | Missing weights / ONNX error |
| `detect_and_embed_fast` (`vision/hybrid_stride_pipeline.py`) | `(app, frame, min_det_score=0.50, min_face_size=30)` | `(list[FaceDetection], det_ms, rec_ms)` | `None`/empty frame → `([], 0.0, 0.0)` |
| `associate_faces_to_tracks` (`vision/association.py`) | `(tracks, faces, min_containment=0.60, upper_body_ratio=0.65, ambiguity_margin=0.15)` | `list[TrackFaceAssociation]` | Empty tracks/faces handled safely |
| `PgVectorIdentityMatcher` (`vision/matching.py`) | `(similarity_threshold=None, margin_threshold=0.05, top_k=10, model_name="ArcFace")` → `.match(embedding)` | `IdentityMatchResult` | DB error propagates; `threshold=None` → `unresolved` |
| `TemporalAttendanceEstimator` (`vision/attendance_estimator.py`) | `(session_id, policy=None)` → `.observe(ObservationEvent)`, `.expire_inactive_tracks(ts)`, `.reset()` | `TrackTimeline` | In-memory only (no DB writes) |
| `ObservationBatchWriter` (`vision/persistence.py`) | `(session_id, camera_id, batch_size=20, max_buffer_size=500, max_dedup_keys=5000, validate_on_init=True)` → `.enqueue(rec)`, `.flush()`, `.close()` | `FlushResult \| None` | Invalid session/camera/bbox/JSON → `PersistenceValidationError`; full buffer → `PersistenceBufferFullError`; DB error → rolls back & re-queues |
| `AttendanceSession` (`backend/app/db/models.py`) | Managed via `/api/sessions` | `session_status`: `scheduled \| active \| completed \| cancelled` | Must be `active` before runner starts |
| `POST /api/sessions/{id}/finalize` (`backend/app/routers/reviews.py`) | `SessionFinalizeRequest` | `SessionFinalizeResponse` | **Invoked explicitly by operator/API — NEVER automatically by runner** |

---

## 3. Video Source Abstraction (OpenCV `VideoCapture`)

Define a minimal Protocol inside the future runner (or `vision/capture.py`):
- `FramePacket(frame_index: int, captured_at: datetime, rel_timestamp_s: float, width: int, height: int, frame: np.ndarray)`
- `VideoSource` Protocol: `open() -> None`, `read() -> FramePacket | None`, `release() -> None`, `fps: float`.
- **Phase 1:** `FileVideoSource(path)` — computes deterministic `rel_timestamp_s = frame_index / fps` and `captured_at = session_start_time + timedelta(seconds=rel_timestamp_s)`.
- **Future (no runner rewrite):** `WebcamVideoSource(index)` and `RtspVideoSource(url)` using wall-clock UTC `captured_at` and bounded reconnect backoff.

---

## 4. Session Lifecycle

1. Parse CLI configuration and resolve `DATABASE_URL` / `POSTGRES_*` from existing `.env` (zero hardcoded credentials).
2. Construct `ObservationBatchWriter(session_id, camera_id, validate_on_init=True)` — fails fast if session is missing/not `active`, camera is missing/inactive, or camera does not belong to the session's classroom.
3. Open `VideoSource` and load `YOLOPersonDetector`, `ByteTrackPersonTracker`, `build_optimized_insightface()`, `PgVectorIdentityMatcher`, and `TemporalAttendanceEstimator`.
4. Loop over frames:
   - Read frame (`frames_read += 1`); skip corrupted/empty frames (`frames_skipped += 1`).
   - Run YOLO11n + ByteTrack every frame; run InsightFace + `associate_faces_to_tracks()` + `PgVectorIdentityMatcher` on `frame_index % recognition_stride == 0`.
   - Update `TemporalAttendanceEstimator.observe(...)` and call `expire_inactive_tracks(rel_ts)`.
   - On stride frames, identity state changes, or newly seen/expired tracks, construct `VisionObservationRecord` and call `writer.enqueue(record)`.
5. On EOF, `KeyboardInterrupt` (Ctrl+C), or unrecoverable error:
   - Enter `finally:` block: call `writer.close()` (flushes remaining buffered observations), call `source.release()`, reset tracker/estimator state, and print JSON runtime summary.
   - **Never** call `POST /api/sessions/{session_id}/finalize` automatically.

---

## 5. Error Handling & Recovery Matrix

| Failure Mode | Runner Behaviour |
| :--- | :--- |
| Invalid / inactive session or mismatched camera | Fail fast before opening video or loading ML models (`PersistenceValidationError`). |
| Video cannot be opened | Exit non-zero with clear error before loading models or starting DB writes. |
| Corrupted / unreadable frame mid-video | Increment `frames_skipped`, log warning, continue up to configurable consecutive-error cap (e.g. `30`). |
| Video ends normally (EOF) | Flush remaining observations via `writer.close()`, release capture, print metrics, exit `0`. |
| Database temporarily unavailable | `ObservationBatchWriter.flush()` rolls back and re-queues failed batch; runner continues tracking until buffer approaches capacity. |
| Buffer reaches capacity (`PersistenceBufferFullError`) | Stop enqueueing / pause or exit non-zero cleanly, attempting one final `flush()` and logging exact unpersisted count (never silently drop). |
| Model inference failure on a single frame | Catch per-frame exception, increment `inference_errors`, skip frame (exit if consecutive failures exceed cap). |
| User interruption (`Ctrl+C`) | Catch `KeyboardInterrupt`, flush buffered observations via `writer.close()`, release `VideoCapture`, print partial metrics, exit cleanly. |

---

## 6. Runtime Metrics Reported (JSON Summary)

- `frames_read`, `frames_processed`, `frames_skipped`, `inference_errors`
- `avg_yolo_ms`, `avg_track_ms`, `avg_insightface_det_ms`, `avg_insightface_rec_ms`, `avg_assoc_ms`, `avg_db_flush_ms`
- `avg_fps`, `peak_rss_mb` (via `psutil`)
- `observations_persisted`, `observations_skipped_duplicates`, `observations_buffered_unflushed`
- `exit_reason` (`eof | interrupted | buffer_full | error`)

---

## 7. Configuration Parameters (CLI Flags / Defaults)

| Option | Default | Notes |
| :--- | :--- | :--- |
| `--video` | *(required)* | Path to local recorded video file |
| `--session-id` | *(required)* | Existing active `attendance_sessions.session_id` UUID |
| `--camera-id` | *(required)* | Existing active `cameras.camera_id` UUID matching session classroom |
| `--recognition-stride` | `10` | CPU baseline recommendation (`5–15` tunable) |
| `--yolo-model` | `vision/models/yolo11n.pt` | Pretrained CPU checkpoint |
| `--yolo-conf` | `0.25` | Minimum YOLO person detection confidence |
| `--imgsz` | `640` | Processing resolution |
| `--intra-op-threads` | `4` | ONNX Runtime CPU thread cap |
| `--similarity-threshold` | `None` | Provisional threshold; `None` keeps matches `unresolved` |
| `--batch-size` | `20` | Observations per DB commit |
| `--max-buffer-size` | `500` | Bounded retry buffer cap |
| `--max-frames` | `None` | Optional smoke-test cap |

---

## 8. Compatibility Issues Identified

1. **`HybridStridePipeline.process_frame()` return shape:** Currently returns `(tracks, identity_manager.tracks, metrics)` without per-frame `associations` or `matches`. The runner should call the existing lower-level building blocks directly (zero modification to `hybrid_stride_pipeline.py`) or later add a small non-breaking `process_frame_detailed()` method.
2. **`reviews.py` finalization replay of `metadata` JSONB:** `POST /api/sessions/{id}/finalize` currently reconstructs `bbox_xyxy=(0,0,0,0)` and `association_status="associated" if student_id else "no_face"` instead of reading `obs.obs_metadata`. Updating `reviews.py` to read `obs.obs_metadata` is recommended as a separate tiny follow-up task so teacher review items retain real seat positions and `ambiguous` flags.
3. **Auth/RBAC:** Remains unimplemented on `PATCH /api/reviews/{review_id}`; do not expose review endpoints publicly.

---

## 9. Testing Strategy & Implementation Sequence

1. **Implement `vision/capture.py`** (`VideoSource` Protocol + `FileVideoSource`) with unit tests on temp MP4 + missing/corrupt files.
2. **Implement `vision/scripts/run_attendance_session.py`** reusing `YOLOPersonDetector`, `ByteTrackPersonTracker`, `build_optimized_insightface`, `detect_and_embed_fast`, `associate_faces_to_tracks`, `PgVectorIdentityMatcher`, `TemporalAttendanceEstimator`, and `ObservationBatchWriter`.
3. **Automated verification:**
   - Unit tests: invalid session/camera fail-fast, Ctrl+C graceful flush, buffer-full handling, JSON metrics emission, no auto-finalization.
   - Live integration smoke test on a short synthetic MP4 against `classroom-attendance-db` (with full cleanup afterward).
4. **Follow-up (separate approval):** update `reviews.py` `finalize_session` to read `TrackingObservation.obs_metadata` (`bbox_xyxy`, `association_status`, `evidence_ref`).
