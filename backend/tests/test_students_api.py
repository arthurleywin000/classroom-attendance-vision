from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session

from app.db import Student, get_db, get_engine
from app.main import app
from app.settings import settings

pytestmark = pytest.mark.integration


@pytest.fixture()
def db_client():
    """Provide a TestClient backed by an outer PostgreSQL transaction that always rolls back."""
    try:
        settings.get_database_url()
    except RuntimeError:
        pytest.skip("Database credentials are not configured in environment/.env.")

    engine = get_engine()
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")

    def override_get_db():
        try:
            yield session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestClient(app), session
    finally:
        app.dependency_overrides.pop(get_db, None)
        session.close()
        transaction.rollback()
        connection.close()


def _create_student(client: TestClient, reg: str, name: str, **extra) -> dict:
    payload = {
        "registration_number": reg,
        "full_name": name,
        "department": "AI & Data Science",
        "semester": 6,
        **extra,
    }
    resp = client.post("/api/students", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_register_student_success_and_validation(db_client):
    client, _ = db_client
    created = _create_student(
        client,
        "TEST-STU-001",
        "Ananya Verma",
        email="ananya.verma@example.edu",
    )
    assert created["registration_number"] == "TEST-STU-001"
    assert created["full_name"] == "Ananya Verma"
    assert created["email"] == "ananya.verma@example.edu"
    assert created["is_active"] is True
    assert "student_id" in created
    assert "created_at" in created
    assert "face_embeddings" not in created

    # Reject blank name and invalid registration identifier
    bad_name = client.post(
        "/api/students",
        json={"registration_number": "TEST-STU-002", "full_name": "   "},
    )
    assert bad_name.status_code == 422

    bad_reg = client.post(
        "/api/students",
        json={"registration_number": "BAD ID WITH SPACES", "full_name": "Valid Name"},
    )
    assert bad_reg.status_code == 422


def test_duplicate_student_identifier_rejected(db_client):
    client, _ = db_client
    _create_student(client, "TEST-DUP-001", "Rohan Mehta", email="rohan@example.edu")

    dup_reg = client.post(
        "/api/students",
        json={"registration_number": "TEST-DUP-001", "full_name": "Another Person"},
    )
    assert dup_reg.status_code == 409
    assert "registration_number" in dup_reg.json()["detail"]

    dup_email = client.post(
        "/api/students",
        json={
            "registration_number": "TEST-DUP-002",
            "full_name": "Another Person",
            "email": "ROHAN@example.edu",
        },
    )
    assert dup_email.status_code == 409


def test_list_students_pagination_search_and_active_filter(db_client):
    client, _ = db_client
    s1 = _create_student(client, "TEST-LST-001", "Diya Nair")
    s2 = _create_student(client, "TEST-LST-002", "Kabir Patel")
    s3 = _create_student(client, "TEST-LST-003", "Diya Kulkarni", is_active=False)

    # Listing with pagination
    page1 = client.get("/api/students", params={"skip": 0, "limit": 2})
    assert page1.status_code == 200
    body1 = page1.json()
    assert body1["total"] >= 3
    assert len(body1["items"]) == 2
    assert body1["skip"] == 0
    assert body1["limit"] == 2

    page2 = client.get("/api/students", params={"skip": 2, "limit": 2})
    assert page2.status_code == 200
    ids_page1 = {item["student_id"] for item in body1["items"]}
    ids_page2 = {item["student_id"] for item in page2.json()["items"]}
    assert ids_page1.isdisjoint(ids_page2)

    # Search by name
    by_name = client.get("/api/students", params={"search": "diya"})
    assert by_name.status_code == 200
    name_ids = {item["student_id"] for item in by_name.json()["items"]}
    assert s1["student_id"] in name_ids
    assert s3["student_id"] in name_ids
    assert s2["student_id"] not in name_ids

    # Search by registration_number
    by_reg = client.get("/api/students", params={"search": "LST-002"})
    assert by_reg.status_code == 200
    reg_ids = {item["student_id"] for item in by_reg.json()["items"]}
    assert reg_ids == {s2["student_id"]}

    # Active / inactive filtering
    active_only = client.get("/api/students", params={"search": "TEST-LST-", "is_active": True})
    assert active_only.status_code == 200
    assert {item["student_id"] for item in active_only.json()["items"]} == {
        s1["student_id"],
        s2["student_id"],
    }

    inactive_only = client.get(
        "/api/students", params={"search": "TEST-LST-", "is_active": False}
    )
    assert inactive_only.status_code == 200
    assert {item["student_id"] for item in inactive_only.json()["items"]} == {s3["student_id"]}


def test_get_student_by_id_and_not_found(db_client):
    client, _ = db_client
    created = _create_student(client, "TEST-GET-001", "Meera Iyer")

    found = client.get(f"/api/students/{created['student_id']}")
    assert found.status_code == 200
    assert found.json()["registration_number"] == "TEST-GET-001"

    missing_id = str(uuid4())
    missing = client.get(f"/api/students/{missing_id}")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Student not found."


def test_partial_update_and_duplicate_conflict(db_client):
    client, _ = db_client
    s1 = _create_student(client, "TEST-UPD-001", "Vikram Rao", semester=5)
    _create_student(client, "TEST-UPD-002", "Neha Gupta", semester=5)

    # Partial update modifies only provided fields
    patched = client.patch(
        f"/api/students/{s1['student_id']}",
        json={"full_name": "Vikram S. Rao", "semester": 6},
    )
    assert patched.status_code == 200
    updated_data = patched.json()
    assert updated_data["full_name"] == "Vikram S. Rao"
    assert updated_data["semester"] == 6
    assert updated_data["registration_number"] == "TEST-UPD-001"

    # Attempt to modify primary key is rejected
    pk_attempt = client.patch(
        f"/api/students/{s1['student_id']}",
        json={"student_id": str(uuid4())},
    )
    assert pk_attempt.status_code == 422

    # Nullifying required non-null field is rejected
    null_name = client.patch(
        f"/api/students/{s1['student_id']}",
        json={"full_name": None},
    )
    assert null_name.status_code == 422

    # Duplicate registration_number during update returns 409
    dup_update = client.patch(
        f"/api/students/{s1['student_id']}",
        json={"registration_number": "TEST-UPD-002"},
    )
    assert dup_update.status_code == 409

    # Unknown student returns 404
    assert client.patch(f"/api/students/{uuid4()}", json={"semester": 7}).status_code == 404


def test_soft_delete_preserves_database_record(db_client):
    client, session = db_client
    created = _create_student(client, "TEST-DEL-001", "Siddharth Joshi")
    student_id = created["student_id"]

    deleted = client.delete(f"/api/students/{student_id}")
    assert deleted.status_code == 200
    del_body = deleted.json()
    assert del_body["student_id"] == student_id
    assert del_body["is_active"] is False

    # Record remains retrievable via GET /api/students/{student_id} and in PostgreSQL
    fetched = client.get(f"/api/students/{student_id}")
    assert fetched.status_code == 200
    assert fetched.json()["is_active"] is False

    db_row = session.get(Student, created["student_id"])
    assert db_row is not None
    assert db_row.is_active is False

    # Unknown student returns 404 on DELETE
    assert client.delete(f"/api/students/{uuid4()}").status_code == 404
