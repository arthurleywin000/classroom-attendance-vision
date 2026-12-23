"""Modular YOLO11 person-detection adapter (CPU-compatible).

Wraps Ultralytics YOLO inference and restricts detections to the COCO `person`
class (class ID 0) without modifying existing protocols in `vision/interfaces.py`.
Model weights are kept under `vision/models/` (gitignored).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np


@dataclass(frozen=True)
class PersonDetection:
    """Single detected person bounding box in image pixel coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0


class YOLOPersonDetector:
    """Ultralytics YOLO person detector restricted to COCO class 0 (`person`)."""

    def __init__(
        self,
        model_path: str | Path = "vision/models/yolo11n.pt",
        *,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        device: str = "cpu",
        person_class_id: int = 0,
    ) -> None:
        if not (0.0 < conf_threshold <= 1.0):
            raise ValueError("conf_threshold must be in (0.0, 1.0].")
        if imgsz < 32:
            raise ValueError("imgsz must be >= 32.")

        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        self.person_class_id = person_class_id
        self._model = None

    def load(self) -> float:
        """Load the YOLO model checkpoint and return load time in seconds."""
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        self._model = YOLO(str(self.model_path))
        return time.perf_counter() - t0

    def detect(self, frame: np.ndarray | None) -> list[PersonDetection]:
        """Run person detection on a BGR OpenCV frame.

        Returns an empty list safely for None, empty, or invalid frames, or when
        no people are detected above `conf_threshold`.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            return []
        if frame.shape[2] == 4:
            frame = frame[:, :, :3]

        if self._model is None:
            self.load()

        results = self._model.predict(
            source=frame,
            classes=[self.person_class_id],
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        detections: list[PersonDetection] = []
        for coords, conf, cls_id in zip(xyxy, confs, clss):
            if int(cls_id) != self.person_class_id:
                continue
            detections.append(
                PersonDetection(
                    bbox_xyxy=(
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                        float(coords[3]),
                    ),
                    confidence=float(conf),
                    class_id=int(cls_id),
                )
            )
        return detections

    @staticmethod
    def to_tracker_array(detections: list[PersonDetection]) -> np.ndarray:
        """Convert detections to shape (N, 6): [x1, y1, x2, y2, conf, class_id]."""
        if not detections:
            return np.empty((0, 6), dtype=np.float32)
        return np.asarray(
            [(*d.bbox_xyxy, d.confidence, float(d.class_id)) for d in detections],
            dtype=np.float32,
        )
