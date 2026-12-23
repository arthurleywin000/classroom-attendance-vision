from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db import AttendanceSession, Camera, Classroom, get_db, get_engine, session_scope
from app.main import app
from app.settings import settings

pytestmark = pytest.mark.integration


@pytest.fixture()
def db_client():
    try:
        settings.get_database_url()
    except RuntimeError:
        pytest.skip("Database credentials not configured.")

    engine = get_engine()
    try:
        with engine.connect() as probe:
            probe.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Live PostgreSQL container is unreachable.")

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


def test_classroom_crud_duplicates_and_fk_delete_guard(db_client):
    client, _ = db_client
    r = client.post(
        "/api/classrooms",
        json={"classroom_name": "LH-101", "building": "Main", "capacity": 60},
    )
    assert r.status_code == 201, r.text
    room = r.json()
    rid = room["classroom_id"]

    # Duplicate name in same building -> 409
    dup = client.post(
        "/api/classrooms",
        json={"classroom_name": "LH-101", "building": "Main", "capacity": 40},
    )
    assert dup.status_code == 409

    # Get, list, patch
    assert client.get(f"/api/classrooms/{rid}").status_code == 200
    listed = client.get("/api/classrooms", params={"building": "Main"})
    assert listed.status_code == 200 and any(x["classroom_id"] == rid for x in listed.json())

    patched = client.patch(f"/api/classrooms/{rid}", json={"capacity": 75})
    assert patched.status_code == 200 and patched.json()["capacity"] == 75

    # Attach camera -> deleting classroom must fail with 409
    cam_resp = client.post(
        "/api/cameras",
        json={"classroom_id": rid, "camera_name": "Cam-Guard"},
    )
    assert cam_resp.status_code == 201
    assert client.delete(f"/api/classrooms/{rid}").status_code == 409

    # Fresh unreferenced classroom deletes cleanly
    r2 = client.post(
        "/api/classrooms",
        json={"classroom_name": "LH-TMP", "building": "Main", "capacity": 20},
    )
    assert r2.status_code == 201
    assert client.delete(f"/api/classrooms/{r2.json()['classroom_id']}").status_code == 204
    assert client.get(f"/api/classrooms/{r2.json()['classroom_id']}").status_code == 404


def test_camera_crud_classroom_fk_and_soft_delete(db_client):
    client, db = db_client
    # Invalid classroom -> 404
    bad = client.post(
        "/api/cameras",
        json={"classroom_id": str(uuid4()), "camera_name": "Orphan"},
    )
    assert bad.status_code == 404

    room = client.post(
        "/api/classrooms",
        json={"classroom_name": "LH-202", "building": "Eng", "capacity": 50},
    ).json()
    rid = room["classroom_id"]

    c_resp = client.post(
        "/api/cameras",
        json={
            "classroom_id": rid,
            "camera_name": "Overhead-North",
            "camera_type": "overhead_rgb",
            "configuration": {"fps": 15, "resolution": "1280x720"},
        },
    )
    assert c_resp.status_code == 201
    cid = c_resp.json()["camera_id"]

    # Duplicate camera name in same classroom -> 409
    assert (
        client.post(
            "/api/cameras",
            json={"classroom_id": rid, "camera_name": "Overhead-North"},
        ).status_code
        == 409
    )

    # Filter & update
    assert len(client.get("/api/cameras", params={"classroom_id": rid, "is_active": True}).json()) == 1
    upd = client.patch(f"/api/cameras/{cid}", json={"configuration": {"fps": 30}})
    assert upd.status_code == 200 and upd.json()["configuration"] == {"fps": 30}

    # Soft delete sets is_active=False and preserves DB record
    deact = client.delete(f"/api/cameras/{cid}")
    assert deact.status_code == 200 and deact.json()["is_active"] is False
    assert db.get(Camera, cid) is not None
    assert client.get("/api/cameras", params={"classroom_id": rid, "is_active": False}).json()[0]["camera_id"] == cid


def test_session_lifecycle_transitions_and_invalid_fk(db_client):
    client, _ = db_client
    now = datetime.now(timezone.utc)

    # Invalid classroom reference -> 404
    assert (
        client.post(
            "/api/sessions",
            json={
                "classroom_id": str(uuid4()),
                "subject_name": "CV",
                "instructor_name": "Dr. A",
            },
        ).status_code
        == 404
    )

    room = client.post(
        "/api/classrooms",
        json={"classroom_name": "LH-303", "building": "CS", "capacity": 80},
    ).json()
    rid = room["classroom_id"]

    created = client.post(
        "/api/sessions",
        json={
            "classroom_id": rid,
            "subject_name": "Computer Vision",
            "instructor_name": "Dr. Rao",
            "start_time": now.isoformat(),
            "session_status": "scheduled",
        },
    )
    assert created.status_code == 201, created.text
    sid = created.json()["session_id"]

    # Cannot end a scheduled session before starting
    assert client.post(f"/api/sessions/{sid}/end").status_code == 409

    # scheduled -> active -> completed
    started = client.patch(f"/api/sessions/{sid}", json={"session_status": "active"})
    assert started.status_code == 200 and started.json()["session_status"] == "active"

    ended = client.post(f"/api/sessions/{sid}/end")
    assert ended.status_code == 200
    assert ended.json()["session_status"] == "completed"
    assert ended.json()["end_time"] is not None

    # Cannot reopen or re-end completed session
    assert client.patch(f"/api/sessions/{sid}", json={"session_status": "active"}).status_code == 409
    assert client.post(f"/api/sessions/{sid}/end").status_code == 409

    # Invalid end_time < start_time -> 422
    assert (
        client.post(
            "/api/sessions",
            json={
                "classroom_id": rid,
                "subject_name": "Bad Time",
                "instructor_name": "Dr. X",
                "start_time": now.isoformat(),
                "end_time": (now - timedelta(minutes=10)).isoformat(),
            },
        ).status_code
        == 422
    )

    # Missing session -> 404
    assert client.get(f"/api/sessions/{uuid4()}").status_code == 404


def test_session_persists_across_independent_db_sessions():
    """Verify real commit persistence across separate DB sessions, then clean up."""
    try:
        settings.get_database_url()
    except RuntimeError:
        pytest.skip("Database credentials not configured.")

    room_id = None
    sess_id = None
    client = TestClient(app)
    try:
        r = client.post(
            "/api/classrooms",
            json={"classroom_name": f"PERSIST-{uuid4().hex[:6]}", "building": "P", "capacity": 30},
        )
        assert r.status_code == 201
        room_id = r.json()["classroom_id"]

        s = client.post(
            "/api/sessions",
            json={
                "classroom_id": room_id,
                "subject_name": "Persistence Check",
                "instructor_name": "Dr. P",
                "session_status": "active",
            },
        )
        assert s.status_code == 201
        sess_id = s.json()["session_id"]

        with session_scope() as check_db:
            persisted = check_db.get(AttendanceSession, sess_id)
            assert persisted is not None
            assert persisted.subject_name == "Persistence Check"
    finally:
        with session_scope() as cleanup_db:
            if sess_id is not None:
                obj = cleanup_db.get(AttendanceSession, sess_id)
                if obj is not None:
                    cleanup_db.delete(obj)
            if room_id is not None:
                room = cleanup_db.get(Classroom, room_id)
                if room is not None:
                    cleanup_db.delete(room)
