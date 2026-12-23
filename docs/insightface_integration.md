# InsightFace Integration & Face-to-Person Association

**Date:** 2026-12-21  
**Status:** Modular integration and synthetic unit tests complete. **Attendance marking is deliberately not implemented.**

---

## 1. Architecture & Data Flow

```mermaid
flowchart LR
    A[Video / Image Frame] --> B[YOLOPersonDetector<br/>vision/detection.py]
    B --> C[ByteTrackPersonTracker<br/>vision/tracking.py]
    A --> D[InsightFaceAnalyzer<br/>vision/face_recognition.py]
    C --> E[associate_faces_to_tracks<br/>vision/association.py]
    D --> E
    E --> F[PgVectorIdentityMatcher<br/>vision/matching.py]
    F --> G[Status Overlay Only<br/>No Attendance Marked]
```

### New Modules Created
- **[vision/face_recognition.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/face_recognition.py):**
  - `FaceDetection` dataclass (`bbox_xyxy`, `det_score`, `embedding`, `landmarks`).
  - `InsightFaceAnalyzer`: loads cached `buffalo_l` **once** via `CPUExecutionProvider`, configurable `det_size`, `min_det_score`, and `min_face_size`, returns L2-normalized 512-D embeddings, and safely returns `[]` on `None`/empty/invalid/no-face frames.
- **[vision/association.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/association.py):**
  - `TrackFaceAssociation` dataclass (`track_id`, `person_bbox_xyxy`, `face`, `containment_ratio`, `status`: `associated | no_face | ambiguous`).
  - `associate_faces_to_tracks()`: checks intersection-over-face-area (`min_containment=0.60`), enforces face-center in upper body (`upper_body_ratio=0.65`), flags overlapping contending tracks within `ambiguity_margin=0.15` as `ambiguous` without forcing an assignment, and uses Hungarian assignment (`linear_sum_assignment`) for strict 1-to-1 matching.
- **[vision/matching.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/matching.py):**
  - `IdentityMatchResult` dataclass (`decision`: `matched | unknown | needs_review | unresolved`, student metadata, `similarity`, `second_best_similarity`, `margin`).
  - `decide_identity()`: collapses multiple enrolled embeddings per `student_id` to each student's best score (preventing duplicate student entries from distorting margin checks). Leaves decisions `"unresolved"` when `similarity_threshold is None` so no threshold is invented before calibration.
  - `match_against_gallery()`: pure NumPy matcher for offline evaluation and unit tests.
  - `PgVectorIdentityMatcher`: queries PostgreSQL + `pgvector` using the existing [backend/app/db/vector_search.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/db/vector_search.py) helper without schema changes.
- **[vision/scripts/run_integrated_pipeline_demo.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/scripts/run_integrated_pipeline_demo.py):**
  - End-to-end demo script drawing person boxes, temporary ByteTrack IDs, face boxes, and identity status labels (`matched`, `unknown`, `needs_review`, `ambiguous`, `no_face`, `unresolved`). Database matching is opt-in via `--enable-db-match --threshold <provisional>`.

---

## 2. Test Results

### A. Synthetic Unit Tests (`ALL_PASSED`)
Run separately from real recognition validation:
- Empty frames and no faces (`None`, `[]`, empty arrays) → safely return `[]` / `no_face`.
- Multiple faces & multiple tracked people → clean 1-to-1 association with no duplicate face assignment.
- Ambiguous overlapping person boxes sharing a single face → both tracks flagged `ambiguous`, face withheld.
- Identity matching:
  - Multiple enrolled embeddings for one student deduplicated properly.
  - `similarity_threshold=None` → `unresolved` (refuses to guess a threshold).
  - Below threshold → `unknown`.
  - Close top-1/top-2 distinct students (`< margin_threshold`) → `needs_review`.
  - Clear above-threshold match → `matched`.
- Tracker `reset()` restarts IDs cleanly at `[1]`.

### B. Integrated CPU Benchmark (6-Frame Smoke Video)
**Input:** 5 frames of bundled `zidane.jpg` (`1280×720`, 2 people with clear faces) + 1 blank frame.  
*(Smoke test only — DB matching disabled; does not measure classroom accuracy.)*

| Metric | Measured Value |
| :--- | :--- |
| Frames processed | `6` |
| YOLO11n load / InsightFace `buffalo_l` load | `0.21 s` / `13.37 s` |
| Avg YOLO11n detection latency | `1231.45 ms` |
| Avg ByteTrack update latency | `4.28 ms` |
| Avg InsightFace (`buffalo_l`) latency | **`9165.06 ms`** |
| Avg association latency | `4.57 ms` |
| Avg total pipeline latency | `10405.38 ms` (**`0.10 FPS`**) |
| Total tracks / faces / `associated` | `10` / `10` / `10` (0 on blank frame) |
| Process RSS (start → loaded → end) | `259.34 → 672.43 → 911.68 MB` |
| Annotated output video | Verified (`177,382 bytes`, temp dir cleaned) |

---

## 3. Observed Limitations & Optimizations for Next Stage

1. **CPU throughput bottleneck (`0.10 FPS`):** Full-frame `buffalo_l` runs all 5 ONNX models (`det_10g`, `w600k_r50`, `1k3d68`, `2d106det`, `genderage`) and shares CPU threads with PyTorch (`yolo11n`).
   - **Recommended fixes:** Pass `allowed_modules=["detection", "recognition"]` to `FaceAnalysis`, run face recognition on a **keyframe stride** (e.g., every 5–10 frames per active track) rather than every frame, configure ONNX/PyTorch thread counts (`OMP_NUM_THREADS`), and benchmark `buffalo_s`.
2. **Threshold calibration pending:** No real cosine similarity threshold has been chosen yet because consented volunteer photos and overhead classroom footage have not been collected.
3. **Live `PgVectorIdentityMatcher` test pending:** Docker Desktop is currently stopped, so end-to-end DB matching inside `run_integrated_pipeline_demo.py --enable-db-match` remains pending until PostgreSQL is started and real volunteers are enrolled.
4. **Deprecation warning:** InsightFace `2.1` emits a scikit-image `FutureWarning` on `SimilarityTransform.estimate` in `face_align.py` (non-blocking).
