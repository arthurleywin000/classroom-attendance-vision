# YOLO11 Person Detection — Environment Setup & Baseline

**Date:** 2026-12-21  
**Hardware:** Windows 11 (`10.0.26300`), 18 logical CPU cores, `15.6 GB` RAM, **no NVIDIA GPU / CUDA** (`torch.cuda.is_available() == False`).

---

## 1. Installation Details & Compatibility

Installed into `backend/.venv` using CPU-only PyTorch wheels (zero downgrades to existing packages; `pip check` reported `No broken requirements found.`):

```powershell
backend\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision ultralytics
```

| Package | Version | Notes |
| :--- | :--- | :--- |
| Python | `3.13.2` | Active `backend/.venv` interpreter |
| `torch` | `2.16.0+cpu` | CPU-only build (`cuda_available=False`) |
| `torchvision` | `0.29.2+cpu` | CPU-only build |
| `ultralytics` | `8.4.251` | YOLO11 inference & future ByteTrack integration |
| `psutil` | `7.2.2` | Process memory / CPU telemetry |
| `numpy` | `2.5.5` | Unchanged |
| `opencv-python` | `5.1.0` | Unchanged |
| `onnxruntime` | `1.32.0` | Unchanged |
| `insightface` | `2.1` | Verified importing cleanly alongside PyTorch/Ultralytics |

---

## 2. Pretrained Models & CPU Benchmark Results

Weights are stored in `vision/models/` (excluded from Git via `.gitignore`). Detection was restricted to COCO class ID `0` (`person`), `imgsz=640`, `conf=0.25`, `device="cpu"`, averaged over **5 runs per image** after a warm-up pass.

Sample images used: Ultralytics bundled assets `bus.jpg` (`810×1080`) and `zidane.jpg` (`1280×720`). **These are generic smoke-test benchmarks and do not represent classroom accuracy.**

| Metric | `yolo11n.pt` | `yolo11s.pt` |
| :--- | :--- | :--- |
| Weight file size | **`5.35 MB`** | `18.42 MB` |
| Cold download + load time | **`5.27 s`** | `20.85 s` |
| Average latency (`imgsz=640`) | **`113.93 ms`** | `353.56 ms` |
| Average throughput | **`8.78 FPS`** | `2.83 FPS` |
| `bus.jpg` (4 people) | `109.08 ms` (`9.17 FPS`), conf `0.6219–0.8882` (mean `0.8111`) | `357.51 ms` (`2.80 FPS`), conf `0.6643–0.8968` (mean `0.8282`) |
| `zidane.jpg` (2 people) | `118.79 ms` (`8.42 FPS`), conf `0.7793–0.8405` (mean `0.8099`) | `349.62 ms` (`2.86 FPS`), conf `0.8429–0.9168` (mean `0.8799`) |
| Process RSS (before → load → infer) | `353.95 MB → 384.12 MB → 457.04 MB` | `457.04 MB → 473.61 MB → 561.55 MB` |
| CPU usage sample (18 cores max ~1800%) | `744.3%` (~7.4 cores) | `517.9%` (~5.2 cores) |

**Model Selection:**
- **`yolo11n.pt`** is the recommended **CPU prototyping default** (~3.1× faster than `yolo11s.pt` at `8.78 FPS` with similar generic confidence).
- **`yolo11s.pt`** is better suited as the **fine-tuning baseline on a GPU** (higher accuracy margin under occlusion/small overhead people).

---

## 3. Detection Adapter Design

Implemented in [vision/detection.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/detection.py) without modifying [vision/interfaces.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/interfaces.py):

- **`PersonDetection`** (frozen dataclass): `bbox_xyxy`, `confidence`, `class_id` (always `0`).
- **`YOLOPersonDetector`**:
  - Configurable `model_path`, `conf_threshold`, `imgsz`, `device`, `person_class_id`.
  - Lazy model loading (`.load()` returns load duration in seconds).
  - Restricts Ultralytics inference to `classes=[0]`.
  - Safely returns `[]` for `None`, empty arrays, wrong-dimension frames (e.g., 2D grayscale), or zero detections.
  - `to_tracker_array(detections)` outputs `(N, 6)` `float32` array `[x1, y1, x2, y2, conf, class_id]` ready for ByteTrack integration.

---

## 4. Training Source Recommendation & Classroom Requirements

Existing preparation utilities in [vision/scripts/prepare_dataset.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/scripts/prepare_dataset.py) and [vision/scripts/yolo_train_config.yaml](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/scripts/yolo_train_config.yaml) expect single-class YOLO TXT labels (`0 <xc> <yc> <w> <h>`, normalized `[0, 1]`) and a session-grouped `train`/`val`/`test` split.

- **COCO 2017:** Pretrained `yolo11n.pt` / `yolo11s.pt` are already trained on COCO, so downloading the 25 GB COCO archive is unnecessary for initial training.
- **CrowdHuman (`vbox` visible-region boxes):** Recommended **primary public fine-tuning source** (~14–15 GB, non-commercial research use) if zero-shot recall on crowded/occluded seated students is too low, because `vbox` handles partial occlusion much better than full-body boxes. Convert with:
  ```powershell
  backend\.venv\Scripts\python.exe vision\scripts\prepare_dataset.py crowdhuman-to-yolo --odgt annotation_train.odgt --images <raw_imgs> --out-labels <yolo_lbls> --box-key vbox
  ```
- **Custom overhead-camera classroom dataset (Highest Priority):** Essential for domain adaptation and honest evaluation. Annotate seated/standing students from elevated camera angles across multiple lighting setups, row distances, occlusions (desks, laptops, peers), and separate recording sessions. Keep test sessions strictly isolated via `prepare_dataset.py split`.

**Hardware note for fine-tuning:** Run full `yolo11s.pt` fine-tuning (`imgsz=960`, 50 epochs) on a GPU (e.g., Colab T4 or local NVIDIA ≥ 8 GB VRAM), not on this CPU-only laptop.
