from fastapi.testclient import TestClient
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from app.db import Base, FaceEmbedding, build_cosine_search_query, reset_engine
from app.main import app
from app.settings import Settings, settings


def test_required_tables_and_columns_present():
    expected = {
        "students": {
            "student_id",
            "registration_number",
            "full_name",
            "email",
            "department",
            "semester",
            "is_active",
            "created_at",
        },
        "classrooms": {"classroom_id", "classroom_name", "building", "capacity", "created_at"},
        "cameras": {
            "camera_id",
            "classroom_id",
            "camera_name",
            "camera_type",
            "configuration",
            "is_active",
        },
        "attendance_sessions": {
            "session_id",
            "classroom_id",
            "subject_name",
            "instructor_name",
            "start_time",
            "end_time",
            "session_status",
        },
        "face_embeddings": {
            "embedding_id",
            "student_id",
            "embedding",
            "model_name",
            "model_version",
            "quality_score",
            "created_at",
        },
        "tracking_observations": {
            "observation_id",
            "session_id",
            "camera_id",
            "track_id",
            "student_id",
            "confidence_score",
            "observation_timestamp",
            "recognition_status",
            "metadata",
        },
        "attendance_records": {
            "attendance_id",
            "session_id",
            "student_id",
            "first_seen",
            "last_seen",
            "presence_duration",
            "attendance_status",
            "confidence_score",
            "verification_status",
            "created_at",
        },
        "manual_verification_requests": {
            "request_id",
            "session_id",
            "student_id",
            "track_ids",
            "approx_position",
            "first_seen_at",
            "last_seen_at",
            "observed_duration",
            "reason",
            "recognition_status",
            "teacher_verification_status",
            "evidence_refs",
            "reviewer_id",
            "reviewed_at",
            "created_at",
            "updated_at",
        },
    }

    assert set(Base.metadata.tables.keys()) == set(expected.keys())
    for table_name, expected_cols in expected.items():
        actual_cols = set(Base.metadata.tables[table_name].columns.keys())
        assert expected_cols.issubset(actual_cols), f"Missing columns on {table_name}"


def test_postgresql_ddl_and_hnsw_index_compile():
    dialect = postgresql.dialect()
    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=dialect))
        assert f"CREATE TABLE {table.name}" in ddl

    hnsw_indexes = [
        idx
        for idx in FaceEmbedding.__table__.indexes
        if idx.name == "ix_face_embeddings_embedding_hnsw"
    ]
    assert len(hnsw_indexes) == 1
    index_ddl = str(CreateIndex(hnsw_indexes[0]).compile(dialect=dialect))
    assert "USING hnsw" in index_ddl
    assert "vector_cosine_ops" in index_ddl


def test_cosine_search_query_compilation():
    synthetic_vec = [0.0] * settings.embedding_dimension
    stmt = build_cosine_search_query(synthetic_vec, top_k=3, model_name="ArcFace")
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "<=>" in compiled
    assert "face_embeddings.embedding" in compiled

    with pytest.raises(ValueError, match="Expected"):
        build_cosine_search_query([0.1, 0.2])


def test_settings_database_url_requires_env_credentials():
    unconfigured = Settings(_env_file=None)
    with pytest.raises(RuntimeError, match="Database credentials are not configured"):
        unconfigured.get_database_url()

    from_parts = Settings(
        _env_file=None,
        postgres_user="u1",
        postgres_password="p@ss",
        postgres_db="db1",
        postgres_port=5433,
    )
    assert from_parts.get_database_url() == "postgresql+psycopg://u1:p%40ss@localhost:5433/db1"


def test_db_health_endpoint_handles_unconfigured_db(monkeypatch):
    reset_engine()
    monkeypatch.setattr(settings, "database_url", None)
    monkeypatch.setattr(settings, "postgres_user", None)
    monkeypatch.setattr(settings, "postgres_password", None)
    monkeypatch.setattr(settings, "postgres_db", None)
    try:
        client = TestClient(app)
        response = client.get("/api/health/db")
        assert response.status_code == 503
        payload = response.json()
        assert payload["status"] == "unhealthy"
        assert payload["connected"] is False
        assert payload["pgvector_enabled"] is False
        assert "postgresql" not in response.text.lower()
        assert "password" not in response.text.lower()
    finally:
        reset_engine()
