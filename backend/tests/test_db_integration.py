import math

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, inspect, select, text
from sqlalchemy.orm import Session

from app.db import (
    AttendanceRecord,
    AttendanceSession,
    Camera,
    Classroom,
    FaceEmbedding,
    Student,
    TrackingObservation,
    get_db,
    get_engine,
    reset_engine,
    search_similar_embeddings,
)
from app.main import app
from app.settings import settings

pytestmark = pytest.mark.integration


def _require_configured_db():
    try:
        settings.get_database_url()
    except RuntimeError:
        pytest.skip("Database credentials are not configured in environment/.env.")


def test_live_sqlalchemy_connectivity_and_pool_cleanup():
    _require_configured_db()
    engine = get_engine()
    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1

    gen = get_db()
    db = next(gen)
    try:
        assert db.execute(text("SELECT 1")).scalar() == 1
    finally:
        gen.close()

    # Confirm checked-out connections return to 0 after closing session/connection.
    assert engine.pool.checkedout() == 0


def test_live_schema_tables_accessible():
    _require_configured_db()
    engine = get_engine()
    tables = set(inspect(engine).get_table_names())
    expected_tables = {
        "students",
        "classrooms",
        "cameras",
        "attendance_sessions",
        "face_embeddings",
        "tracking_observations",
        "attendance_records",
        "alembic_version",
    }
    assert expected_tables.issubset(tables)

    gen = get_db()
    db = next(gen)
    try:
        for model in (
            Student,
            Classroom,
            Camera,
            AttendanceSession,
            FaceEmbedding,
            TrackingObservation,
            AttendanceRecord,
        ):
            count = db.execute(select(func.count()).select_from(model)).scalar_one()
            assert count >= 0
    finally:
        gen.close()


def test_live_pgvector_extension_dimension_and_hnsw_index():
    _require_configured_db()
    engine = get_engine()
    with engine.connect() as conn:
        ext_row = conn.execute(
            text("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector'")
        ).first()
        assert ext_row is not None
        assert ext_row[0] == "vector"

        col_type = conn.execute(
            text(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                WHERE c.relname = 'face_embeddings' AND a.attname = 'embedding'
                """
            )
        ).scalar()
        assert col_type == f"vector({settings.embedding_dimension})"

        index_def = conn.execute(
            text(
                """
                SELECT indexdef
                FROM pg_indexes
                WHERE tablename = 'face_embeddings'
                  AND indexname = 'ix_face_embeddings_embedding_hnsw'
                """
            )
        ).scalar()
        assert index_def is not None
        assert "USING hnsw" in index_def
        assert "vector_cosine_ops" in index_def


def test_live_vector_similarity_search_within_rolled_back_transaction():
    _require_configured_db()
    engine = get_engine()
    vec = [0.0] * settings.embedding_dimension
    vec[0] = 1.0 / math.sqrt(2.0)
    vec[1] = 1.0 / math.sqrt(2.0)

    connection = engine.connect()
    transaction = connection.begin()
    db = Session(bind=connection)
    try:
        student = Student(
            registration_number="SYNTH-ROLLBACK-001",
            full_name="Synthetic Rollback Student",
            department="TEST",
            semester=1,
            is_active=True,
        )
        db.add(student)
        db.flush()

        embedding = FaceEmbedding(
            student_id=student.student_id,
            embedding=vec,
            model_name="ArcFace",
            model_version="buffalo_l",
            quality_score=0.92,
        )
        db.add(embedding)
        db.flush()

        matches = search_similar_embeddings(db, vec, top_k=3, model_name="ArcFace")
        matched_reg_nums = [m.registration_number for m in matches]
        assert "SYNTH-ROLLBACK-001" in matched_reg_nums
        best = next(m for m in matches if m.registration_number == "SYNTH-ROLLBACK-001")
        assert abs(best.cosine_distance) < 1e-5
        assert abs(best.cosine_similarity - 1.0) < 1e-5
    finally:
        db.close()
        transaction.rollback()
        connection.close()


def test_live_health_db_endpoint_ok_and_unhealthy_without_leaking_secrets(monkeypatch):
    _require_configured_db()
    reset_engine()
    client = TestClient(app)

    ok_resp = client.get("/api/health/db")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {
        "status": "ok",
        "connected": True,
        "pgvector_enabled": True,
    }

    # Simulate an unreachable database port and verify sanitized 503 response.
    reset_engine()
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://secret_user:secret_pass@127.0.0.1:59999/secret_db",
    )
    try:
        err_resp = client.get("/api/health/db")
        assert err_resp.status_code == 503
        err_payload = err_resp.json()
        assert err_payload["status"] == "unhealthy"
        assert err_payload["connected"] is False
        assert err_payload["pgvector_enabled"] is False
        assert "secret_user" not in err_resp.text
        assert "secret_pass" not in err_resp.text
        assert "59999" not in err_resp.text
    finally:
        reset_engine()
