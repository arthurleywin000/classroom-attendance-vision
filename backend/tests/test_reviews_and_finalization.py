from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateIndex, CreateTable

from app.db import (
    AttendanceRecord,
    AttendanceSession,
    Camera,
    Classroom,
    ManualVerificationRequest,
    Student,
    TrackingObservation,
    get_db,
    get_engine,
)
from app.main import app
from app.settings import settings


# --- OFFLINE UNIT / CONTRACT TESTS (no live DB required) ---


def test_manual_verification_ddl_and_partial_unique_index():
    dialect = postgresql.dialect()
    table = ManualVerificationRequest.__table__
    ddl = str(CreateTable(table).compile(dialect=dialect))
    assert "CREATE TABLE manual_verification_requests" in ddl
    assert "ON DELETE CASCADE" in ddl
    assert "ON DELETE SET NULL" in ddl

    partial = [idx for idx in table.indexes if idx.name == "uq_mvr_pending_session_student"]
    assert len(partial) == 1
    idx_ddl = str(CreateIndex(partial[0]).compile(dialect=dialect))
    assert "UNIQUE INDEX uq_mvr_pending_session_student" in idx_ddl
    assert "WHERE" in idx_ddl


def test_openapi_registers_approved_attendance_and_review_routes():
    client = TestClient(app)
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert "post" in paths["/api/sessions/{session_id}/finalize"]
    assert "get" in paths["/api/attendance/{session_id}"]
    assert "get" in paths["/api/sessions/{session_id}/reviews"]
    assert "patch" in paths["/api/reviews/{review_id}"]


def test_reconstruct_observation_event_metadata_edge_cases():
    from app.routers.reviews import _reconstruct_observation_event

    now = datetime.now(timezone.utc)
    sid = uuid4()

    # 1. Full metadata reconstruction + similarity/confidence separation
    full = TrackingObservation(
        session_id=uuid4(),
        camera_id=uuid4(),
        track_id="T1",
        student_id=sid,
        confidence_score=None,  # uncalibrated
        observation_timestamp=now,
        recognition_status="matched",
        obs_metadata={
            "bbox_xyxy": [100.0, 200.0, 300.0, 600.0],
            "frame_width": 1000,
            "frame_height": 1000,
            "identity_similarity": 0.78,
            "association_status": "associated",
            "evidence_ref": "private://sess/frame_001.jpg",
        },
    )
    ev_full = _reconstruct_observation_event(full, 1, 2.5)
    assert ev_full.bbox_xyxy == (100.0, 200.0, 300.0, 600.0)
    assert ev_full.frame_width == 1000 and ev_full.frame_height == 1000
    assert ev_full.association_status == "associated"
    assert ev_full.evidence_ref == "private://sess/frame_001.jpg"
    assert ev_full.confidence is None  # raw similarity must NOT be promoted to confidence
    assert ev_full.identity_decision == "matched"
    assert ev_full.student_id == str(sid)

    # 2. Ambiguous association overrides even if a student_id was attached
    amb = TrackingObservation(
        session_id=uuid4(),
        camera_id=uuid4(),
        track_id="T2",
        student_id=sid,
        confidence_score=0.82,
        observation_timestamp=now,
        recognition_status="matched",
        obs_metadata={"association_status": "ambiguous"},
    )
    ev_amb = _reconstruct_observation_event(amb, 2, 3.0)
    assert ev_amb.association_status == "ambiguous"
    assert ev_amb.identity_decision == "needs_review"
    assert ev_amb.student_id is None

    # 3. Empty legacy metadata backward compatibility
    legacy = TrackingObservation(
        session_id=uuid4(),
        camera_id=uuid4(),
        track_id="T3",
        student_id=sid,
        confidence_score=0.9,
        observation_timestamp=now,
        recognition_status="matched",
        obs_metadata={},
    )
    ev_legacy = _reconstruct_observation_event(legacy, 3, 4.0)
    assert ev_legacy.bbox_xyxy == (0.0, 0.0, 0.0, 0.0)
    assert ev_legacy.frame_width == 1 and ev_legacy.frame_height == 1
    assert ev_legacy.association_status == "associated"
    assert ev_legacy.confidence == 0.9

    # 4. Malformed metadata never crashes finalization
    bad = TrackingObservation(
        session_id=uuid4(),
        camera_id=uuid4(),
        track_id="T4",
        student_id=None,
        confidence_score=None,
        observation_timestamp=now,
        recognition_status="unresolved",
        obs_metadata={
            "bbox_xyxy": [300, 100, 50, 200],  # inverted
            "frame_width": True,  # bool rejected
            "frame_height": -50,  # non-positive rejected
            "association_status": "bogus_status",
            "evidence_ref": "   ",
        },
    )
    ev_bad = _reconstruct_observation_event(bad, 4, 5.0)
    assert ev_bad.bbox_xyxy == (0.0, 0.0, 0.0, 0.0)
    assert ev_bad.frame_width == 1 and ev_bad.frame_height == 1
    assert ev_bad.association_status == "no_face"
    assert ev_bad.evidence_ref is None


# --- LIVE POSTGRESQL INTEGRATION TESTS (rollback-isolated) ---


@pytest.fixture()
def pg_client():
    try:
        settings.get_database_url()
    except RuntimeError:
        pytest.skip("Database credentials not configured.")

    engine = get_engine()
    try:
        with engine.connect() as probe:
            probe.execute(text("SELECT 1"))
            has_mvr = bool(
                probe.execute(
                    text(
                        "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
                        "WHERE table_name = 'manual_verification_requests')"
                    )
                ).scalar()
            )
        if not has_mvr:
            pytest.skip("Migration 20261221_0002 not yet applied to live PostgreSQL.")
    except Exception:
        pytest.skip("Live PostgreSQL container is currently unreachable.")

    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")

    def override_get_db():
        yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestClient(app), session
    finally:
        app.dependency_overrides.pop(get_db, None)
        session.close()
        transaction.rollback()
        connection.close()


def _seed_session_fixture(session: Session):
    room = Classroom(classroom_name=f"Room-{uuid4().hex[:6]}", building="A", capacity=60)
    session.add(room)
    session.flush()
    cam = Camera(classroom_id=room.classroom_id, camera_name="Overhead-1")
    session.add(cam)
    session.flush()
    now = datetime.now(timezone.utc)
    sess = AttendanceSession(
        classroom_id=room.classroom_id,
        subject_name="AI Lab",
        instructor_name="Dr. Test",
        start_time=now,
        end_time=now + timedelta(minutes=60),
        session_status="active",
    )
    session.add(sess)
    session.flush()
    s1 = Student(registration_number=f"R-{uuid4().hex[:6]}", full_name="Student A", is_active=True)
    s2 = Student(registration_number=f"R-{uuid4().hex[:6]}", full_name="Student B", is_active=True)
    session.add_all([s1, s2])
    session.flush()
    return sess, cam, s1, s2, now


@pytest.mark.integration
def test_finalize_idempotency_and_review_workflow(pg_client):
    client, db = pg_client
    sess, cam, s1, s2, t0 = _seed_session_fixture(db)

    # S1: 2 consistent matches across 12s; Track T2: unresolved no_face
    db.add_all(
        [
            TrackingObservation(
                session_id=sess.session_id,
                camera_id=cam.camera_id,
                track_id="T1",
                student_id=s1.student_id,
                confidence_score=0.80,
                observation_timestamp=t0,
                recognition_status="matched",
            ),
            TrackingObservation(
                session_id=sess.session_id,
                camera_id=cam.camera_id,
                track_id="T1",
                student_id=s1.student_id,
                confidence_score=0.82,
                observation_timestamp=t0 + timedelta(seconds=12),
                recognition_status="matched",
            ),
            TrackingObservation(
                session_id=sess.session_id,
                camera_id=cam.camera_id,
                track_id="T2",
                student_id=None,
                observation_timestamp=t0 + timedelta(seconds=5),
                recognition_status="unresolved",
                obs_metadata={
                    "bbox_xyxy": [200.0, 100.0, 400.0, 500.0],
                    "frame_width": 1000,
                    "frame_height": 1000,
                    "association_status": "ambiguous",
                    "evidence_ref": "private://sess/t2_frame.jpg",
                },
            ),
        ]
    )
    db.flush()

    policy = {
        "min_consistent_matches": 2,
        "min_presence_duration_s": 10.0,
        "max_gap_s": 15.0,
        "enrolled_student_ids": [str(s1.student_id), str(s2.student_id)],
    }
    r1 = client.post(f"/api/sessions/{sess.session_id}/finalize", json=policy)
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["attendance_records_created"] == 2
    assert b1["verification_requests_created"] == 1

    # Repeated finalization must not duplicate attendance or pending reviews
    r2 = client.post(f"/api/sessions/{sess.session_id}/finalize", json=policy)
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["attendance_records_created"] == 0
    assert b2["verification_requests_created"] == 0
    assert b2["total_attendance_records"] == 2
    assert b2["total_pending_reviews"] == 1

    # Retrieve attendance
    att = client.get(f"/api/attendance/{sess.session_id}")
    assert att.status_code == 200
    att_by_s = {row["student_id"]: row["attendance_status"] for row in att.json()}
    assert att_by_s[str(s1.student_id)] == "present"
    assert att_by_s[str(s2.student_id)] == "absent"

    # List pending reviews & verify reconstructed metadata (seat position, reason, evidence_ref)
    reviews = client.get(f"/api/sessions/{sess.session_id}/reviews", params={"status": "pending"})
    assert reviews.status_code == 200
    rev_item = reviews.json()[0]
    review_id = rev_item["request_id"]
    assert rev_item["approx_position"] == {"cx": 0.3, "cy": 0.3}
    assert rev_item["reason"] == "ambiguous_face_person_association"
    assert rev_item["evidence_refs"] == ["private://sess/t2_frame.jpg"]

    # Confirming S1 (already confirmed/auto) vs S2; test confirming S2
    conf = client.patch(
        f"/api/reviews/{review_id}",
        json={
            "teacher_verification_status": "confirmed",
            "student_id": str(s2.student_id),
            "reviewer_id": "teacher_01",
        },
    )
    assert conf.status_code == 200
    assert conf.json()["teacher_verification_status"] == "confirmed"
    assert conf.json()["reviewer_id"] == "teacher_01"
    assert conf.json()["reviewed_at"] is not None

    # Invalid repeated transition -> 409
    again = client.patch(
        f"/api/reviews/{review_id}",
        json={
            "teacher_verification_status": "rejected",
            "reviewer_id": "teacher_01",
        },
    )
    assert again.status_code == 409

    # Missing IDs -> 404
    assert client.post(f"/api/sessions/{uuid4()}/finalize").status_code == 404
    assert client.get(f"/api/attendance/{uuid4()}").status_code == 404
    assert client.get(f"/api/sessions/{uuid4()}/reviews").status_code == 404
    assert (
        client.patch(
            f"/api/reviews/{uuid4()}",
            json={"teacher_verification_status": "rejected", "reviewer_id": "t1"},
        ).status_code
        == 404
    )
