from dataclasses import dataclass
from typing import Protocol

@dataclass
class FaceObservation:
    frame_index: int
    bbox_xyxy: tuple[float, float, float, float]
    quality_score: float | None
    embedding: list[float] | None
    tracker_local_id: str | None = None
    candidate_student_id: str | None = None
    similarity: float | None = None
    decision: str = "unresolved"  # accepted | unknown | needs_review | unresolved

class FaceDetector(Protocol):
    def detect(self, frame): ...

class PersonTracker(Protocol):
    def update(self, frame, detections): ...

class FaceQualityEstimator(Protocol):
    def score(self, face_crop) -> float: ...

class FaceEmbedder(Protocol):
    def embed(self, aligned_face) -> list[float]: ...

class IdentityMatcher(Protocol):
    def match(self, embedding: list[float], class_id: str | None = None): ...
