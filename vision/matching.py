"""Modular identity matching against enrolled student embeddings (cosine similarity).

Uses the existing PostgreSQL + pgvector search helper (`backend/app/db/vector_search.py`).
Thresholds are deliberately configurable and NEVER hard-coded as calibrated values:
when `similarity_threshold` is `None`, matches remain `"unresolved"` until a
provisional or validated threshold is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


@dataclass(frozen=True)
class GalleryCandidate:
    """Single enrolled embedding entry for offline/unit-test gallery matching."""

    student_id: str
    registration_number: str
    full_name: str
    embedding: Sequence[float]


@dataclass(frozen=True)
class IdentityMatchResult:
    """Identity decision for a single face embedding (open-set safe)."""

    decision: str  # "matched" | "unknown" | "needs_review" | "unresolved"
    student_id: str | None = None
    registration_number: str | None = None
    full_name: str | None = None
    similarity: float | None = None
    second_best_similarity: float | None = None
    margin: float | None = None


def _aggregate_best_per_student(
    ranked_rows: Sequence[tuple[str, str, str, float]],
) -> list[tuple[str, str, str, float]]:
    """Collapse multiple enrolled embeddings per student to each student's best score."""
    best_by_student: dict[str, tuple[str, str, str, float]] = {}
    for student_id, reg_num, full_name, sim in ranked_rows:
        prev = best_by_student.get(student_id)
        if prev is None or sim > prev[3]:
            best_by_student[student_id] = (student_id, reg_num, full_name, sim)
    return sorted(best_by_student.values(), key=lambda r: r[3], reverse=True)


def decide_identity(
    ranked_rows: Sequence[tuple[str, str, str, float]],
    *,
    similarity_threshold: float | None,
    margin_threshold: float = 0.05,
) -> IdentityMatchResult:
    """Apply student deduplication, unknown rejection, and margin checks."""
    aggregated = _aggregate_best_per_student(ranked_rows)
    if not aggregated:
        return IdentityMatchResult(decision="unknown")

    best_id, best_reg, best_name, best_sim = aggregated[0]
    second_sim = aggregated[1][3] if len(aggregated) >= 2 else None
    margin = (best_sim - second_sim) if second_sim is not None else None

    if similarity_threshold is None:
        return IdentityMatchResult(
            decision="unresolved",
            student_id=best_id,
            registration_number=best_reg,
            full_name=best_name,
            similarity=round(best_sim, 4),
            second_best_similarity=round(second_sim, 4) if second_sim is not None else None,
            margin=round(margin, 4) if margin is not None else None,
        )

    if best_sim < similarity_threshold:
        return IdentityMatchResult(
            decision="unknown",
            similarity=round(best_sim, 4),
            second_best_similarity=round(second_sim, 4) if second_sim is not None else None,
            margin=round(margin, 4) if margin is not None else None,
        )

    if margin is not None and margin < margin_threshold:
        return IdentityMatchResult(
            decision="needs_review",
            student_id=best_id,
            registration_number=best_reg,
            full_name=best_name,
            similarity=round(best_sim, 4),
            second_best_similarity=round(second_sim, 4),
            margin=round(margin, 4),
        )

    return IdentityMatchResult(
        decision="matched",
        student_id=best_id,
        registration_number=best_reg,
        full_name=best_name,
        similarity=round(best_sim, 4),
        second_best_similarity=round(second_sim, 4) if second_sim is not None else None,
        margin=round(margin, 4) if margin is not None else None,
    )


def match_against_gallery(
    query_embedding: Sequence[float] | None,
    gallery: Sequence[GalleryCandidate],
    *,
    similarity_threshold: float | None = None,
    margin_threshold: float = 0.05,
) -> IdentityMatchResult:
    """Pure NumPy cosine-similarity matcher (useful for offline evaluation & unit tests)."""
    if query_embedding is None:
        return IdentityMatchResult(decision="unresolved")
    if not gallery:
        return IdentityMatchResult(decision="unknown")

    q = np.asarray(query_embedding, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        return IdentityMatchResult(decision="unresolved")
    q = q / q_norm

    ranked: list[tuple[str, str, str, float]] = []
    for entry in gallery:
        g = np.asarray(entry.embedding, dtype=np.float32)
        g_norm = float(np.linalg.norm(g))
        if g_norm <= 1e-12 or g.shape != q.shape:
            continue
        sim = float(np.dot(q, g / g_norm))
        ranked.append((entry.student_id, entry.registration_number, entry.full_name, sim))

    return decide_identity(
        ranked,
        similarity_threshold=similarity_threshold,
        margin_threshold=margin_threshold,
    )


class PgVectorIdentityMatcher:
    """Identity matcher backed by PostgreSQL + pgvector cosine distance search."""

    def __init__(
        self,
        *,
        similarity_threshold: float | None = None,
        margin_threshold: float = 0.05,
        top_k: int = 10,
        model_name: str = "ArcFace",
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.margin_threshold = margin_threshold
        self.top_k = top_k
        self.model_name = model_name

    def match(self, embedding: Sequence[float] | None) -> IdentityMatchResult:
        """Query PostgreSQL pgvector for nearest enrolled embeddings and apply open-set rules."""
        if embedding is None:
            return IdentityMatchResult(decision="unresolved")

        from app.db import search_similar_embeddings, session_scope

        with session_scope() as db:
            rows = search_similar_embeddings(
                db,
                embedding,
                top_k=self.top_k,
                model_name=self.model_name,
                active_students_only=True,
            )

        ranked = [
            (str(r.student_id), r.registration_number, r.full_name, r.cosine_similarity)
            for r in rows
        ]
        return decide_identity(
            ranked,
            similarity_threshold=self.similarity_threshold,
            margin_threshold=self.margin_threshold,
        )
