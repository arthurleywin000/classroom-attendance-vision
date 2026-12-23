# Final Vision Architecture Evaluation

**Date:** 2026-12-21  
**Hardware:** Windows 11, Python 3.13.2, 18 logical CPU cores, 15.6 GB RAM, **no NVIDIA GPU / CUDA**.  
**New Modules:** [vision/hybrid_stride_pipeline.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/hybrid_stride_pipeline.py), [vision/scripts/benchmark_final_architectures.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/scripts/benchmark_final_architectures.py). *(All prior modules, DB migrations, and backend files preserved untouched.)*

---

## 1. Key Optimisations Applied

1. **Module pruning:** Loaded InsightFace `buffalo_l` with `allowed_modules=["detection", "recognition"]`, dropping unused `1k3d68.onnx`, `2d106det.onnx`, and `genderage.onnx`.
   - Load time dropped from `13.37 s` → **`4.13 s`**.
   - Peak RSS dropped from `911.68 MB` → **`724.46 MB`** (even with YOLO11n loaded in the same process).
2. **ONNX Runtime thread capping:** Set `intra_op_num_threads=4`, `inter_op_num_threads=1` via `ort.SessionOptions()` to eliminate CPU thread contention with PyTorch/YOLO11n.
   - Even at **stride = 1**, hybrid latency dropped from `10,405.38 ms` (`0.10 FPS`) → **`1,442.35 ms` (`0.69 FPS`)** — a **~7.2× speedup**.
3. **Configurable recognition stride (`recognition_stride`):** Runs YOLO11n + ByteTrack every frame for continuous body tracking, and runs InsightFace + association only every `N` frames (`1`, `5`, `10`, `15`).
4. **Identity TTL expiration (`identity_ttl_frames`):** Verified via unit test (`identity_ttl_unit_test: true`) — if a confirmed track is not re-verified within its TTL, it safely reverts to `temporarily_unidentified` instead of holding a stale identity indefinitely.

---

## 2. Measured CPU Benchmark Results (15-Frame Smoke Sequence)

**Input:** 15 frames (`1280×720`) from Ultralytics' bundled `zidane.jpg` (2 real faces) with a **2-frame blank gap at frames 7–8**.  
*(Synthetic smoke benchmark only — does **not** measure real overhead classroom recognition accuracy, FAR/FRR, or long-occlusion ID switches.)*

| Architecture | Rec Frames / 15 | Avg YOLO | Avg Track | Avg Face Det | Avg Face Rec | Avg Assoc | Avg Total | **Avg FPS** | Unique IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Prior unoptimized Hybrid (all 5 IF modules, default threads)* | *5/6* | *1231.45 ms* | *4.28 ms* | *9165.06 ms (all 5)* | *(incl.)* | *4.57 ms* | *10405.38 ms* | *0.10* | *[1, 2]* |
| **A. InsightFace only** (`det+rec`, `t=4`) | 15 | — | — | `347.69 ms` | `1124.05 ms` | — | `1471.74 ms` | **`0.68`** | — |
| **B. InsightFace + ByteTrack** (`det+rec`, `t=4`) | 15 | — | `2.56 ms` | `296.35 ms` | `1027.81 ms` | — | `1326.71 ms` | **`0.75`** | `[1, 2]` |
| **C. Hybrid YOLO + BT + IF (stride 1)** | 13 | `141.75 ms` | `1.06 ms` | `306.83 ms` | `992.47 ms` | `0.22 ms` | `1442.35 ms` | **`0.69`** | `[1, 2]` |
| **D. Hybrid YOLO + BT + IF (stride 5)** | 3 | `185.18 ms` | `1.59 ms` | `84.01 ms` | `315.65 ms` | `0.06 ms` | `586.51 ms` | **`1.71`** | `[1, 2]` |
| **D. Hybrid YOLO + BT + IF (stride 10)** | 2 | `129.22 ms` | `1.35 ms` | `53.54 ms` | `206.92 ms` | `0.03 ms` | `391.05 ms` | **`2.56`** | `[1, 2]` |
| **D. Hybrid YOLO + BT + IF (stride 15)** | 1 | `109.87 ms` | `1.37 ms` | `25.29 ms` | `85.30 ms` | `0.03 ms` | `221.88 ms` | **`4.51`** | `[1, 2]` |

- **Model load times:** YOLO11n `0.14 s`, InsightFace `buffalo_l` (`det+rec`, `t=4`) `4.13 s`.
- **Process RSS memory:** `253.03 MB` (start) → `508.27 MB` (both models loaded) → `724.46 MB` (end of all 6 benchmarks).
- **Association & tracking overhead:** negligible (`~0.03–0.22 ms` association, `~1.0–2.6 ms` ByteTrack).

---

## 3. Architecture Evaluation Against Overhead-Classroom Requirements

| Criterion | A. InsightFace Only | B. Face-First (IF + BT) | C. Hybrid (Stride 1) | **D. Hybrid (Stride 5–15)** |
| :--- | :---: | :---: | :---: | :---: |
| CPU Throughput | Low (`0.68 FPS`) | Low (`0.75 FPS`) | Low (`0.69 FPS`) | **Practical (`1.71–4.51 FPS`)** |
| Students looking down / face hidden | Loses detection | Loses track > `track_buffer` | Keeps body track | **Keeps body track** |
| Re-ID when face reappears | No track state | New `track_id` | Re-matches face | **Re-matches face on stride** |
| Prevents duplicate / conflicting IDs | No | Yes (`FaceIdentityManager`) | Yes | **Yes (`FaceIdentityManager`)** |
| Manual verification queue support | No | Yes | Yes | **Yes** |

---

## 4. Recommended Final Architecture

**Adopt Architecture D: Hybrid `YOLO11n` + `ByteTrack` (every frame) + Periodic `InsightFace buffalo_l` (`allowed_modules=['detection', 'recognition']`, `intra_op_num_threads=4`, default `recognition_stride=10`) + `FaceIdentityManager` + Manual Verification Queue.**

- **Why stride `10` as default?** On CPU it achieves **`2.56 FPS`** (~`391 ms/frame`) — **25× faster** than the initial unoptimized hybrid (`0.10 FPS`) — while still running face verification regularly enough for slow classroom seating dynamics. Stride `5` (`1.71 FPS`) can be selected when higher verification frequency is desired; stride `15` (`4.51 FPS`) maximizes throughput on longer lectures.
- **Why not face-first alone?** Face-first loses tracks whenever students look down at notebooks/laptops for longer than `track_buffer`, undercounting presence duration.
- **Important guardrails:**
  - `track_id` is never treated as a permanent student identity.
  - Spatial seat position is never used alone to assign identity.
  - Unconfirmed, conflicting, or duplicate-claimed tracks expire after `identity_ttl_frames` and flow to the teacher `ManualVerificationRecord` queue at session end.

---

## 5. Remaining Limitations & Next Steps

- **Real classroom data still pending:** All FPS numbers above are from a 15-frame smoke sequence (`zidane.jpg`); real overhead-camera recall, ByteTrack ID switches, FAR/FRR, and optimal `similarity_threshold` + `recognition_stride` require **consented classroom video + volunteer enrolment images**.
- **Complete occlusion limitation:** No claim is made that identity persists across arbitrarily long complete occlusion or seat swaps — tracks exceeding `track_buffer` or `identity_ttl_frames` must re-verify via face embedding when visible again or be routed to teacher review.
- **Next stage:** Start Docker Desktop, enrol 3–5 consenting volunteers with `enrol_student_embeddings.py`, calibrate thresholds with `evaluate_recognition.py`, and evaluate `HybridStridePipeline` on a pilot overhead classroom clip.
