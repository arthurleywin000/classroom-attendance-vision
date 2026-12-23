# Video Capture Abstraction (`vision/capture.py`)

**Date:** 2026-12-21  
**Module:** [vision/capture.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/vision/capture.py)  
**Tests:** [backend/tests/test_video_capture.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/tests/test_video_capture.py)

---

## 1. Interfaces

- **`VideoSource` Protocol:** `open()`, `read() -> FramePacket | None`, `is_open() -> bool`, `release()`, `metadata() -> VideoMetadata`, `__enter__`, `__exit__`.
- **`VideoMetadata`:** `source`, `source_type` (`file | webcam | rtsp`), `width`, `height`, `fps`, `frame_count` (`int | None`), `backend_name`.
- **`FramePacket`:** `frame` (`np.ndarray`), `frame_index` (monotonic `0..N-1`), `capture_timestamp` (`time.monotonic()` seconds), `source_timestamp_ms` (`CAP_PROP_POS_MSEC` when non-negative), `width`, `height`.

---

## 2. `FileVideoSource` Behaviour & Exceptions

- **`VideoFileNotFoundError`:** Local file does not exist or is not a file.
- **`VideoOpenError`:** OpenCV cannot open the file or reports invalid dimensions.
- **`VideoSourceClosedError`:** Calling `read()` or `metadata()` before `open()` or after `release()`.
- **`FrameDecodeError`:** Decoded frame is empty/invalid, or `cap.read()` fails prematurely before expected `frame_count` (distinguished from normal EOF, which returns `None`).
- Supports `with FileVideoSource(path) as src:` for guaranteed resource cleanup; `release()` is idempotent.

---

## 3. Future Extension Points

- **`WebcamVideoSource(index)`:** Implement `VideoSource` using `cv2.VideoCapture(index)`, `source_type="webcam"`, `frame_count=None`.
- **`RtspVideoSource(url)`:** Implement `VideoSource` with bounded reconnect/backoff and `CAP_PROP_BUFFERSIZE` tuning, `source_type="rtsp"`, `frame_count=None`.
