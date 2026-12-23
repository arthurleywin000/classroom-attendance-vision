"""Student enrolment pipeline using InsightFace (ArcFace) -> PostgreSQL pgvector.

Accepts multiple consented face images for an existing student identified by
`registration_number`, validates that each image contains exactly one clear face,
extracts L2-normalized 512-D embeddings, and stores them in `face_embeddings`.

Note: First invocation of FaceAnalysis(name='buffalo_l') downloads the pretrained
InsightFace model pack (~326 MB, non-commercial research license) to ~/.insightface.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize near-zero embedding vector.")
    return (vector / norm).astype(np.float32)


def extract_single_face_embedding(
    app,
    image_path: Path,
    *,
    min_det_score: float = 0.60,
    min_face_size: int = 40,
) -> tuple[list[float] | None, float | None, str]:
    """Extract normalized 512-D embedding from an image containing exactly one clear face."""
    img = cv2.imread(str(image_path))
    if img is None or img.size == 0:
        return None, None, "corrupt_or_unreadable_image"

    faces = app.get(img)
    if len(faces) == 0:
        return None, None, "no_face_detected"
    if len(faces) > 1:
        return None, None, f"multiple_faces_detected ({len(faces)})"

    face = faces[0]
    det_score = float(face.det_score)
    x1, y1, x2, y2 = face.bbox
    if min(x2 - x1, y2 - y1) < min_face_size:
        return None, det_score, "face_too_small"
    if det_score < min_det_score:
        return None, det_score, f"low_det_score ({det_score:.3f})"
    if face.normed_embedding is None:
        return None, det_score, "missing_embedding"

    emb = l2_normalize(np.asarray(face.normed_embedding, dtype=np.float32))
    return emb.tolist(), det_score, "ok"


def enrol_student(
    registration_number: str,
    images_dir: Path,
    *,
    model_pack: str = "buffalo_l",
    min_det_score: float = 0.60,
    dry_run: bool = False,
) -> dict[str, object]:
    """Enrol consented face images for an existing student into PostgreSQL."""
    from insightface.app import FaceAnalysis

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No images found in {images_dir}")

    analyzer = FaceAnalysis(name=model_pack, providers=["CPUExecutionProvider"])
    analyzer.prepare(ctx_id=-1, det_size=(640, 640))

    accepted: list[tuple[str, list[float], float]] = []
    rejected: list[dict[str, str]] = []
    for path in image_paths:
        emb, score, status = extract_single_face_embedding(
            analyzer, path, min_det_score=min_det_score
        )
        if emb is None or score is None:
            rejected.append({"file": path.name, "reason": status})
            continue
        accepted.append((path.name, emb, score))

    if not dry_run and accepted:
        from sqlalchemy import select
        from app.db import FaceEmbedding, Student, session_scope
        from app.settings import settings

        with session_scope() as db:
            student = db.execute(
                select(Student).where(Student.registration_number == registration_number)
            ).scalar_one_or_none()
            if student is None:
                raise ValueError(f"Student not found: {registration_number}")

            for _, emb, score in accepted:
                if len(emb) != settings.embedding_dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {settings.embedding_dimension}, got {len(emb)}"
                    )
                db.add(
                    FaceEmbedding(
                        student_id=student.student_id,
                        embedding=emb,
                        model_name="ArcFace",
                        model_version=model_pack,
                        quality_score=score,
                    )
                )

    return {
        "registration_number": registration_number,
        "model_pack": model_pack,
        "dry_run": dry_run,
        "images_total": len(image_paths),
        "embeddings_accepted": len(accepted),
        "rejected": rejected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrol consented student face embeddings via InsightFace.")
    parser.add_argument("--registration-number", required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--model-pack", default="buffalo_l", choices=["buffalo_l", "buffalo_s", "buffalo_sc", "antelopev2"])
    parser.add_argument("--min-det-score", type=float, default=0.60)
    parser.add_argument("--dry-run", action="store_true", help="Extract and validate embeddings without writing to DB.")
    args = parser.parse_args()

    import json

    report = enrol_student(
        args.registration_number,
        args.images_dir,
        model_pack=args.model_pack,
        min_det_score=args.min_det_score,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
