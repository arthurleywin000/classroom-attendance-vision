# Model Training and Dataset Plan

**Project:** Vision-Based Automated Classroom Attendance System Using an Overhead Camera  
**Date:** 2026-12-21  
**Current Hardware Profile (Verified):** Windows 11, Python 3.13.2 (`backend/.venv`), 18 logical CPU cores, 15.6 GB RAM, 186.2 GB free disk (509.7 GB total), **no NVIDIA GPU / CUDA driver detected**. Installed CV libraries: `numpy 2.5.5`, `opencv-python 5.1.0`, `onnxruntime 1.32.0` (`CPUExecutionProvider`, `AzureExecutionProvider`), `insightface 2.1`. `torch` and `ultralytics` are **not** installed yet. No datasets or pretrained weights exist locally yet (`~/.insightface` is absent).

---

## 1. Selected Models and Justification

| Component | Primary Selection | Comparison Candidate | Train From Scratch? | Justification |
| :--- | :--- | :--- | :--- | :--- |
| **Person Detection** | **YOLO11s** (or `yolo11n` for CPU prototyping) via Ultralytics | YOLOv8s | **No** (fine-tune pretrained weights only after evaluating zero-shot on overhead footage) | Strong accuracy/latency trade-off, single-class `person` export to ONNX, native Ultralytics ByteTrack integration. |
| **Multi-Object Tracking** | **ByteTrack** | DeepSORT | **No** (algorithmic association using Kalman filter + IoU, not a neural network) | High ID continuity under brief occlusion without heavy appearance-network inference cost; keeps `track_id` separate from student identity. |
| **Face Detection, Alignment & Recognition** | **InsightFace `buffalo_l`** (SCRFD-10GF detector + 2d106/3d68 landmarks + ArcFace ResNet50 512-D recognizer) | `buffalo_s` (faster CPU fallback) / AdaFace (optional future comparison) | **No** (use pretrained weights; enrol students via embedding extraction) | Already installed (`insightface 2.1`) and compatible with Python 3.13.2 + CPU `onnxruntime 1.32.0`. Output is 512-D, matching PostgreSQL `face_embeddings.embedding vector(512)` with zero schema change. |
| **Face Image Quality Assessment (FIQA)** | **CR-FIQA(S)** or **SER-FIQ** (deferred until PyTorch evaluation) | Heuristic gate first (`det_score` + face pixel size + blur) | **No** (use pretrained weights or heuristic baseline) | Filters blurry, extreme-pose, or heavily occluded crops before identity matching and weights observations in temporal fusion. |
| **Temporal Attendance Estimation** | Quality-weighted track-level fusion + open-set threshold + session presence ratio | Hysteresis vs. Bayesian/HMM candidate | **No** (policy/statistical model calibrated on validation data) | Prevents single-frame misidentifications from marking attendance; routes ambiguous/unknown observations to teacher review. |

### InsightFace Model Pack Comparison

The `insightface` library code is **MIT-licensed**, while pretrained model packs (`buffalo_*`, `antelopev2`) are restricted to **non-commercial research purposes only** (commercial deployment requires a separate license from InsightFace).

| Model Pack | Detector | Recognizer (512-D) | Alignment / Attr | Approx. Size | Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`buffalo_l`** *(Default)* | SCRFD-10GF | ResNet50 (WebFace600K) | 2d106, 3d68, age/gender | ~326 MB | **Primary baseline** — best accuracy/CPU balance; matches existing `model_version='buffalo_l'` schema default. |
| **`buffalo_s`** | SCRFD-500MF | MobileFaceNet (WebFace600K) | 2d106, 3d68, age/gender | ~159 MB | CPU latency fallback if `buffalo_l` frame rate is too low. |
| **`buffalo_sc`** | SCRFD-500MF | MobileFaceNet (WebFace600K) | None | ~16 MB | Lightweight smoke-test option only (no extra landmarks/attributes). |
| **`antelopev2`** | SCRFD-10GF | ResNet100 (Glint360K) | 2d106, 3d68, age/gender | ~407 MB | Heavier accuracy comparison candidate; slower on CPU. |

**Why no separate ArcFace implementation or fine-tuning yet?**
1. InsightFace `2.1` already provides SCRFD detection, landmark alignment, and pretrained ArcFace ONNX inference cleanly on Python 3.13.2 + CPU `onnxruntime`.
2. Adding another ArcFace repo or training from scratch would duplicate functionality, require tens of GB of gated face datasets, and require multi-GPU compute without guaranteed improvement over WebFace600K-pretrained weights.
3. Fine-tuning should **only** be considered after measuring real FAR/FRR on consented overhead classroom footage (where oblique pitch angle and small face resolution are the primary failure modes).

**Existing `vision/interfaces.py` Compatibility:**
The existing `FaceObservation` dataclass and Protocols (`FaceDetector`, `PersonTracker`, `FaceQualityEstimator`, `FaceEmbedder`, `IdentityMatcher`) already cleanly decouple these components and align with the pipeline above. No destructive edits were made to `vision/interfaces.py`.

---

## 2. Dataset Names and Official Sources

| Component | Dataset | Official Source | Annotation Format |
| :--- | :--- | :--- | :--- |
| Person Detection | **COCO 2017** | `https://cocodataset.org/#download` | COCO JSON (`person` category + 17 keypoints) |
| Person Detection (Crowded) | **CrowdHuman** | `http://www.crowdhuman.org/` | `.odgt` JSON lines (`fbox`, `vbox`, `hbox`) |
| Person Tracking | **MOT17** | `https://motchallenge.net/data/MOT17/` | MOTChallenge CSV TXT (`frame,id,x,y,w,h,conf,-1,-1,-1`) |
| Person Tracking (Dense) | **MOT20** | `https://motchallenge.net/data/MOT20/` | MOTChallenge CSV TXT |
| Face Recognition (Pretraining ref.) | **VGGFace2** | Oxford VGG project (`robots.ox.ac.uk`) | Identity folders + bbox CSVs |
| Face Recognition (Pretraining ref.) | **CASIA-WebFace** | CASIA CBSR | Identity folders / `.rec` |
| FIQA Evaluation | **LFW / XQLFW / TinyFace** | Academic benchmark releases (cross-quality / low-res face pairs) | Verification pairs + identity labels |

> **Policy:** No datasets were downloaded automatically in this step because most require accepting non-commercial terms/registrations, are large (14–350 GB), and pretrained models already provide our initial zero-shot baseline. Public face identities must **never** be enrolled as classroom student identities.

---

## 3. Dataset Licences and Access Restrictions

| Dataset | License / Usage Terms | Access Restrictions |
| :--- | :--- | :--- |
| **COCO 2017** | Annotations: **CC BY 4.0**. Images: **Flickr Terms of Use** (individual Creative Commons terms vary per image). | Public download; comply with image attribution/terms. |
| **CrowdHuman** | **Non-commercial research & educational use only.** No redistribution of raw images. | Official links hosted via Megvii/mirrors; accept Terms of Use before downloading. |
| **MOT17 / MOT20** | **CC BY-NC-SA 3.0** (non-commercial, attribution, share-alike). | Public academic download; no commercial use without permission. |
| **VGGFace2** | **Non-commercial academic research only**; original image copyrights remain with owners. | Official hosting periodically restricted/gated; requires terms acceptance. **Not needed** since we use pretrained InsightFace. |
| **CASIA-WebFace** | **Academic research only**; commercial use strictly prohibited. | Originally required signed academic release agreement with CASIA. **Not needed** since we use pretrained InsightFace. |
| **LFW / XQLFW / TinyFace** | Academic research benchmarks (non-commercial). | Check individual benchmark release pages before use. |

---

## 4. Dataset Sizes and Storage Requirements

Current available disk space: **186.2 GB free**.

| Dataset | Approx. Download Size | Approx. Extracted Size | Priority for This Project |
| :--- | :--- | :--- | :--- |
| **COCO 2017** (full train+val+test) | ~25–26 GB (`val2017` alone ~1 GB + `annotations` 241 MB) | ~30+ GB | Low — pretrained YOLO11 is already trained on COCO. Only `val2017` is useful if benchmarking. |
| **CrowdHuman** | ~14–15 GB | ~20–25 GB | **Medium** — best public dataset for fine-tuning occluded/seated person detection (`vbox`). |
| **MOT17** | ~19–21 GB | ~40+ GB | Low–Medium — useful only for offline ByteTrack parameter validation. |
| **MOT20** | ~13–15 GB | ~25+ GB | **Medium (optional)** — dense crowds similar to full classrooms. |
| **VGGFace2** | ~40–50 GB (cropped) / 300–350 GB (raw) | 300+ GB | **Skip** — exceeds practical laptop storage and unnecessary with pretrained InsightFace. |
| **CASIA-WebFace** | ~2.7–5 GB | ~5–8 GB | **Skip** — unnecessary with pretrained InsightFace. |
| **InsightFace `buffalo_l`** | ~326 MB | ~350 MB | **Required (first runtime download)** — fits easily. |
| **Custom Overhead Classroom Footage** | ~2–10 GB (sampled keyframes + evaluation clips) | ~5–15 GB | **Highest Priority** — required for realistic calibration and final evaluation. |

---

## 5. Dataset Preparation Workflow

Clean directory scaffold created under `vision/datasets/` (raw data, processed splits, model weights, and training runs are excluded via `.gitignore`):

```text
vision/
├── datasets/
│   ├── person_detection/{raw,processed}/
│   ├── tracking/raw/
│   ├── face_evaluation/raw/
│   └── classroom_custom/raw/
└── scripts/
    ├── prepare_dataset.py           # Audit, CrowdHuman->YOLO, resize, session-grouped split
    ├── yolo_train_config.yaml       # Reproducible CPU smoke & GPU training configs
    ├── train_yolo.py                # Ultralytics training/resume/val wrapper
    ├── enrol_student_embeddings.py  # InsightFace -> PostgreSQL pgvector enrolment
    ├── evaluate_recognition.py      # Cosine similarity FAR/FRR/TAR/EER sweep
    └── evaluate_tracking.py         # MOT-format MOTA, IDSW, IDF1 evaluator
```

**Data-leakage prevention:** `prepare_dataset.py split` groups frames by recording-session prefix (e.g., `session01_frame0001.jpg` -> group `session01`) before splitting into `train` (70%), `val` (20%), and `test` (10%). Consecutive frames from the same lecture/session are never placed across both training and test sets.

**Standard preprocessing workflow:**
1. Audit images & labels for missing, corrupt, or out-of-range YOLO coordinates:
   ```powershell
   backend\.venv\Scripts\python.exe vision\scripts\prepare_dataset.py audit --images <img_dir> --labels <lbl_dir>
   ```
2. Convert CrowdHuman `.odgt` annotations (`vbox` recommended for seated/partially occluded students) to YOLO TXT:
   ```powershell
   backend\.venv\Scripts\python.exe vision\scripts\prepare_dataset.py crowdhuman-to-yolo --odgt annotation_train.odgt --images <raw_imgs> --out-labels <yolo_lbls> --box-key vbox
   ```
3. Split by recording session:
   ```powershell
   backend\.venv\Scripts\python.exe vision\scripts\prepare_dataset.py split --images <imgs> --labels <lbls> --out vision\datasets\person_detection\processed --seed 42
   ```

---

## 6. Proposed Training and Evaluation Strategy

1. **Person Detection (YOLO11):**
   - Start with pretrained `yolo11n.pt` / `yolo11s.pt` zero-shot inference on overhead classroom clips.
   - Only if recall on seated/occluded students is insufficient, fine-tune on CrowdHuman `vbox` + labelled classroom frames using `vision/scripts/yolo_train_config.yaml` and `vision/scripts/train_yolo.py` (supports checkpointing via `save_period` and `--resume`).
   - Metrics: **Precision, Recall, mAP@50, mAP@50-95**.
2. **Multi-Object Tracking (ByteTrack):**
   - Do **not** train as a neural network. Tune `track_thresh`, `match_thresh`, and `track_buffer` against validation sequences.
   - Evaluate using `vision/scripts/evaluate_tracking.py`: **MOTA, IDF1, ID switches, FP, FN**.
3. **Face Recognition & Enrolment (InsightFace `buffalo_l` -> `pgvector`):**
   - Enrol 3–5 consented face images per student via `vision/scripts/enrol_student_embeddings.py`, rejecting corrupt, multi-face, small, or low-`det_score` images.
   - Store L2-normalized 512-D vectors in PostgreSQL `face_embeddings` (`ix_face_embeddings_embedding_hnsw`, `vector_cosine_ops`).
   - Evaluate genuine vs. impostor cosine similarity, **FAR, FRR, TAR, EER**, and calibrate the **unknown-person rejection threshold** on validation data via `vision/scripts/evaluate_recognition.py`.
4. **FIQA Gate:**
   - Start with InsightFace `det_score` + minimum face bounding-box pixel size + Laplacian blur variance as a CPU-fast baseline, then compare against CR-FIQA(S) or SER-FIQ once PyTorch is installed.

---

## 7. Hardware Requirements

| Stage | Current Laptop (18-core CPU, 15.6 GB RAM, no GPU) | Recommended GPU (e.g., Colab T4 / RTX 3060+) |
| :--- | :--- | :--- |
| Dataset prep / validation / MOT eval | **Sufficient** | Not required |
| InsightFace `buffalo_l` enrolment (CPU) | **Sufficient** (~0.5–2 s/image) | Faster, optional |
| Live overhead stream prototype (`buffalo_s`/`l` + `yolo11n`) | Low–moderate FPS (depends on resolution & detection stride) | Real-time (15–30+ FPS) |
| YOLO11s fine-tuning (50 epochs, `imgsz=960`) | **Not recommended** (hours–days on CPU) | **Required** (~8–16 GB VRAM) |

---

## 8. Classroom-Specific Data Requirements, Missing Data & Limitations

Before claiming accuracy or calibrating thresholds, collect **consented** overhead-camera footage covering:
- **Seating positions:** front, middle, back rows; far corners (perspective distortion and small faces).
- **Lighting conditions:** daylight/window glare, artificial overhead LEDs, dim/backlit conditions.
- **Occlusions:** heads down writing/on laptops, hands near face, masks/glasses, peers partially blocking back rows.
- **Head poses:** looking at whiteboard, turning sideways to peers, looking down.
- **Crowding:** tightly seated adjacent students to stress-test ByteTrack ID switches and face-to-person association.
- **Multiple layouts/sessions:** at least 2–3 separate recording sessions so train/val/test splits remain leakage-free.

**Annotations required on custom classroom data:**
1. **Person detection:** YOLO TXT bounding boxes (`0 <xc> <yc> <w> <h>`) around each visible seated/standing student.
2. **Tracking:** MOTChallenge CSV (`frame,track_id,x,y,w,h,1,-1,-1,-1`) on short representative clips (2–5 min each) for IDF1/MOTA/IDSW benchmarking.
3. **Face recognition & open-set evaluation:** Consented student ID labels linked to cropped/frame observations (including **unenrolled "impostor" subjects** to calibrate the unknown-person rejection threshold).

**Current limitations / manual actions required:**
- No NVIDIA GPU available locally for YOLO fine-tuning.
- `ultralytics` and `torch` (CPU) are not installed yet (`vision/requirements-optional.txt`).
- InsightFace `buffalo_l` (~326 MB) has not been downloaded yet (will download on first run of `FaceAnalysis(name='buffalo_l')`).
- Institutional approval, informed student consent, and data retention rules must be confirmed before capturing real classroom footage.

---

## 9. Recommended Implementation Order

1. **Confirm consent & capture a small pilot clip** (1–2 min overhead phone/camera stream) plus 3–5 consented enrolment photos per test volunteer.
2. **Download `buffalo_l` (first run)** and run `enrol_student_embeddings.py --dry-run` on sample images to verify detection quality and CPU latency.
3. **Enrol volunteers into PostgreSQL `face_embeddings`** (non-dry-run) and verify `search_similar_embeddings()` cosine scores end-to-end.
4. **Install CPU PyTorch + `ultralytics`** (`vision/requirements-optional.txt`) and benchmark zero-shot `yolo11n` + ByteTrack on the pilot clip.
5. **Implement the vision pipeline modules** outlined in `vision/README.md` (`capture.py`, `detection.py`, `tracking.py`, `association.py`, `quality.py`, `embedding.py`, `matching.py`, `fusion.py`, `presence.py`).
6. **Calibrate open-set rejection & FIQA thresholds** on validation data with `evaluate_recognition.py` and `evaluate_tracking.py`.
7. **Fine-tune YOLO11s on a GPU** (e.g., Colab/cloud GPU with CrowdHuman `vbox` + labelled classroom frames) *only if* zero-shot overhead person recall is below project targets.
