from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import Select, select, text
from sqlalchemy.orm import Session

from app.db.models import FaceEmbedding, Student
from app.settings import settings


@dataclass(frozen=True)
class EmbeddingMatch:
    """Result row returned by pgvector cosine similarity search."""

    embedding_id: UUID
    student_id: UUID
    registration_number: str
    full_name: str
    model_name: str
    model_version: str
    cosine_distance: float
    cosine_similarity: float


def build_cosine_search_query(
    query_embedding: Sequence[float],
    *,
    top_k: int = 5,
    model_name: str | None = None,
    active_students_only: bool = True,
) -> Select[tuple[FaceEmbedding, Student, float]]:
    """Build a pgvector cosine distance (<=>) query ordered by ascending distance."""
    if len(query_embedding) != settings.embedding_dimension:
        raise ValueError(
            f"Expected {settings.embedding_dimension}-D embedding, got {len(query_embedding)}-D."
        )
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    distance_expr = FaceEmbedding.embedding.cosine_distance(list(query_embedding)).label(
        "cosine_distance"
    )
    stmt = (
        select(FaceEmbedding, Student, distance_expr)
        .join(Student, FaceEmbedding.student_id == Student.student_id)
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    if active_students_only:
        stmt = stmt.where(Student.is_active.is_(True))
    if model_name is not None:
        stmt = stmt.where(FaceEmbedding.model_name == model_name)
    return stmt


def search_similar_embeddings(
    db: Session,
    query_embedding: Sequence[float],
    *,
    top_k: int = 5,
    model_name: str | None = None,
    active_students_only: bool = True,
    ef_search: int | None = None,
) -> list[EmbeddingMatch]:
    """Query top-K nearest enrolled face embeddings using pgvector HNSW cosine distance."""
    target_ef = ef_search if ef_search is not None else settings.hnsw_ef_search
    if target_ef < 1:
        raise ValueError("ef_search must be >= 1.")

    # SET LOCAL applies only within the current transaction and tunes HNSW recall/latency.
    db.execute(text(f"SET LOCAL hnsw.ef_search = {int(target_ef)}"))
    stmt = build_cosine_search_query(
        query_embedding,
        top_k=top_k,
        model_name=model_name,
        active_students_only=active_students_only,
    )
    rows = db.execute(stmt).all()
    return [
        EmbeddingMatch(
            embedding_id=emb.embedding_id,
            student_id=student.student_id,
            registration_number=student.registration_number,
            full_name=student.full_name,
            model_name=emb.model_name,
            model_version=emb.model_version,
            cosine_distance=float(distance),
            cosine_similarity=1.0 - float(distance),
        )
        for emb, student, distance in rows
    ]
