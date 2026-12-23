from app.db.base import Base
from app.db.models import (
    AttendanceRecord,
    AttendanceSession,
    Camera,
    Classroom,
    FaceEmbedding,
    ManualVerificationRequest,
    Student,
    TrackingObservation,
)
from app.db.session import (
    check_database_health,
    get_db,
    get_engine,
    get_session_factory,
    reset_engine,
    session_scope,
)
from app.db.vector_search import EmbeddingMatch, build_cosine_search_query, search_similar_embeddings

__all__ = [
    "AttendanceRecord",
    "AttendanceSession",
    "Base",
    "Camera",
    "Classroom",
    "EmbeddingMatch",
    "FaceEmbedding",
    "ManualVerificationRequest",
    "Student",
    "TrackingObservation",
    "build_cosine_search_query",
    "check_database_health",
    "get_db",
    "get_engine",
    "get_session_factory",
    "reset_engine",
    "search_similar_embeddings",
    "session_scope",
]
