"""Modular InsightFace buffalo_l face detection and embedding adapter (CPU).

Reuses the locally cached `buffalo_l` model pack via `CPUExecutionProvider`
without modifying existing scripts or database schemas.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    """Single detected face with normalized 512-D ArcFace embedding."""

    bbox_xyxy: tuple[float, float, float, float]
    det_score: float
    embedding: list[float] | None
    landmarks: list[tuple[float, float]] | None = None


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize near-zero face embedding vector.")
    return (vector / norm).astype(np.float32)


class InsightFaceAnalyzer:
    """Loads InsightFace once and extracts aligned 512-D embeddings per frame."""

    def __init__(
        self,
        model_pack: str = "buffalo_l",
        *,
        det_size: tuple[int, int] = (640, 640),
        min_det_score: float = 0.50,
        min_face_size: int = 30,
        providers: list[str] | None = None,
    ) -> None:
        if not (0.0 < min_det_score <= 1.0):
            raise ValueError("min_det_score must be in (0.0, 1.0].")
        if min_face_size < 1:
            raise ValueError("min_face_size must be >= 1.")

        self.model_pack = model_pack
        self.det_size = det_size
        self.min_det_score = min_det_score
        self.min_face_size = min_face_size
        self.providers = providers or ["CPUExecutionProvider"]
        self._app = None

    def load(self) -> float:
        """Load and prepare the InsightFace model pack once; return elapsed seconds."""
        from insightface.app import FaceAnalysis

        t0 = time.perf_counter()
        app = FaceAnalysis(name=self.model_pack, providers=self.providers)
        app.prepare(ctx_id=-1, det_size=self.det_size)
        self._app = app
        return time.perf_counter() - t0

    def detect_and_embed(self, frame: np.ndarray | None) -> list[FaceDetection]:
        """Detect faces and extract L2-normalized 512-D embeddings from a BGR frame.

        Safely returns `[]` on None, empty, wrong-dimension frames, or when no
        valid face passes `min_det_score` and `min_face_size`.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            return []
        if frame.shape[2] == 4:
            frame = frame[:, :, :3]

        if self._app is None:
            self.load()

        raw_faces = self._app.get(frame)
        if not raw_faces:
            return []

        results: list[FaceDetection] = []
        for face in raw_faces:
            score = float(face.det_score)
            x1, y1, x2, y2 = (float(c) for c in face.bbox)
            if score < self.min_det_score:
                continue
            if min(x2 - x1, y2 - y1) < self.min_face_size:
                continue

            embedding: list[float] | None = None
            if face.normed_embedding is not None:
                embedding = _l2_normalize(
                    np.asarray(face.normed_embedding, dtype=np.float32)
                ).tolist()

            landmarks: list[tuple[float, float]] | None = None
            if getattr(face, "kps", None) is not None:
                landmarks = [(float(pt[0]), float(pt[1])) for pt in face.kps]

            results.append(
                FaceDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    det_score=score,
                    embedding=embedding,
                    landmarks=landmarks,
                )
            )
        return results
