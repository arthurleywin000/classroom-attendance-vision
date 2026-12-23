# ByteTrack Person Tracking Integration

**Date:** 2026-12-21  
**Backend / DB / InsightFace status:** Untouched and verified compatible (`insightface 2.1`, `torch 2.16.0+cpu`, `ultralytics 8.4.251`, `lap 0.5.14`).

---

## 1. Architecture & Implementation

Implemented without duplicating ByteTrack source code by wrapping Ultralytics' built-in `BYTETracker` (which automatically uses `lap==0.5.14` prebuilt wheel for Python 3.13 Windows):

- **[vision/tracking.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/tracking.py):**
  - `TrackedPerson` dataclass: `track_id: int`, `bbox_xyxy`, `confidence`, `class_id`.
  - `ByteTrackPersonTracker`:
    - Accepts either `list[PersonDetection]` or `(N, 6)` `np.ndarray` (`[x1, y1, x2, y2, conf, class_id]` from `YOLOPersonDetector.to_tracker_array()`).
    - Converts `[x1, y1, x2, y2]` to center `[cx, cy, w, h]` for Ultralytics `BYTETracker.update(results, img=frame)`.
    - Returns `[]` safely for `None`, empty arrays, or zero detections.
    - `reset()` clears tracker state and resets `BaseTrack._count = 0` so IDs restart cleanly per classroom session.
  - **Core safety rule:** `track_id` is a temporary within-session track identifier only — **never** a student identity.
- **[vision/scripts/run_yolo_bytetrack_demo.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/scripts/run_yolo_bytetrack_demo.py):**
  - Reads a video file or camera index, runs `YOLOPersonDetector` (`yolo11n.pt`), passes detections to `ByteTrackPersonTracker`, optionally saves an annotated output video (`draw_tracks()`), and emits JSON latency/tracking metrics.
  - Deliberately excludes InsightFace face recognition.

---

## 2. Default Tracker Parameters

| Parameter | Default | Role |
| :--- | :--- | :--- |
| `track_high_thresh` | `0.5` | First-stage high-confidence association threshold |
| `track_low_thresh` | `0.1` | Second-stage low-confidence recovery threshold |
| `new_track_thresh` | `0.6` | Minimum score to start a new track |
| `track_buffer` | `30` | Frames to keep lost tracks before removal |
| `match_thresh` | `0.8` | IoU matching cost threshold |
| `fuse_score` | `True` | Fuse detection score into IoU cost matrix |

*(Note: Ultralytics `8.4.251` `BYTETracker.__init__(args)` accepts only `args` — no `frame_rate` keyword argument.)*

---

## 3. Smoke-Test & Benchmark Results (CPU)

**Input:** Temporary 25-frame panning MP4 (`750×1080`, 15 FPS) generated from Ultralytics' bundled `bus.jpg`, including a **2-frame blank occlusion gap** at frames 12–13.  
*(Smoke test only — does not represent real overhead classroom tracking accuracy.)*

| Metric | Measured Value |
| :--- | :--- |
| Frames processed | `25` |
| Warm YOLO11n load time | `0.13 s` |
| Avg YOLO11n detection latency | `258.09 ms` |
| Avg ByteTrack update latency | **`2.36 ms`** (~0.9% of total) |
| Avg total pipeline latency | `260.46 ms` |
| Avg throughput | **`3.84 FPS`** |
| Unique track IDs | `[1, 2, 3]` (`3` total) |
| Avg tracks per frame | `2.76` (includes 2 blank frames) |
| Observed extra IDs / switches across 2-frame gap | `0` extra track IDs spawned |
| Annotated output video | Verified (`807,565 bytes`) |

**Unit checks passed:**
- Empty inputs (`None`, `[]`, `(0, 6)` array) return `[]` without error.
- Distinct IDs assigned to multiple people.
- On `frame_id > 1`, ByteTrack confirms new tracks after 2 consecutive detections (reducing 1-frame flickers) and persists IDs across a 1-frame empty gap.
- `reset()` clears track state and restarts IDs cleanly at `{1, 2}`.

---

## 4. Limitations & Future Integration Requirements

- **No ground-truth classroom MOT sequences yet:** MOTA, IDF1, and real ID-switch rates cannot be claimed until evaluated on consented overhead classroom clips using [vision/scripts/evaluate_tracking.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/scripts/evaluate_tracking.py).
- **Motion-only association:** ByteTrack uses Kalman filter + IoU without appearance embeddings, so prolonged heavy occlusion or students swapping seats may cause ID switches.
- **CPU latency bottleneck:** YOLO11n detection accounts for ~99% of frame latency (`258.09 ms` vs. `2.36 ms` tracking).
- **Next integration stage:** Face-to-person association (`vision/association.py`) linking InsightFace detections to `TrackedPerson.bbox_xyxy` inside a single-frame pipeline, followed by quality-weighted track-level evidence fusion once consented classroom video and volunteer photos are available.

---

## 5. Demo Usage

```powershell
backend\.venv\Scripts\python.exe vision\scripts\run_yolo_bytetrack_demo.py --video <path_to_video.mp4> --output vision\runs\track_demo.mp4 --conf 0.25 --imgsz 640
```
