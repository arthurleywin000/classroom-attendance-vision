from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.db import (  # noqa: E402
    AttendanceSession,
    Camera,
    Classroom,
    Student,
    TrackingObservation,
    session_scope,
)
from vision.persistence import (  # noqa: E402
    ObservationBatchWriter,
    PersistenceBufferFullError,
    PersistenceValidationError,
    VisionObservationRecord,
    normalize_track_id,
    validate_observation,
)


def _seed_active_env():
    now = datetime.now(timezone.utc)
    with session_scope() as db:
        r1 = Classroom(classroom_name=f"VP1-{uuid4().hex[:5]}", building="VP", capacity=30)
        r2 = Classroom(classroom_name=f"VP2-{uuid4().hex[:5]}", building="VP", capacity=30)
        db.add_all([r1, r2])
        db.flush()
        c_ok = Camera(classroom_id=r1.classroom_id, camera_name="Cam-OK", is_active=True)
        c_off = Camera(classroom_id=r1.classroom_id, camera_name="Cam-Off", is_active=False)
        c_other = Camera(classroom_id=r2.classroom_id, camera_name="Cam-Other", is_active=True)
        s_active = AttendanceSession(
            classroom_id=r1.classroom_id,
            subject_name="VP",
            instructor_name="Dr. VP",
            start_time=now,
            session_status="active",
        )
        s_sched = AttendanceSession(
            classroom_id=r1.classroom_id,
            subject_name="VP-S",
            instructor_name="Dr. VP",
            start_time=now,
            session_status="scheduled",
        )
        stu = Student(
            registration_number=f"VPS-{uuid4().hex[:5]}",
            full_name="Synthetic VP Student",
            is_active=True,
        )
        db.add_all([c_ok, c_off, c_other, s_active, s_sched, stu])
        db.flush()
        return (
            r1.classroom_id,
            r2.classroom_id,
            c_ok.camera_id,
            c_off.camera_id,
            c_other.camera_id,
            s_active.session_id,
            s_sched.session_id,
            stu.student_id,
            now,
        )


def _cleanup(r1, r2, stu_id):
    with session_scope() as db:
        db.execute(text("DELETE FROM attendance_sessions WHERE classroom_id IN (:a, :b)"), {"a": r1, "b": r2})
        db.execute(text("DELETE FROM cameras WHERE classroom_id IN (:a, :b)"), {"a": r1, "b": r2})
        db.execute(text("DELETE FROM classrooms WHERE classroom_id IN (:a, :b)"), {"a": r1, "b": r2})
        db.execute(text("DELETE FROM students WHERE student_id = :s"), {"s": stu_id})


def test_unit_track_id_and_bbox_validation():
    assert normalize_track_id(42) == "42"
    assert normalize_track_id(" T-01 ") == "T-01"
    with pytest.raises(PersistenceValidationError):
        normalize_track_id(True)
    with pytest.raises(PersistenceValidationError):
        normalize_track_id("   ")

    now = datetime.now(timezone.utc)
    bad_bbox = VisionObservationRecord(
        session_id=uuid4(),
        camera_id=uuid4(),
        observation_timestamp=now,
        track_id=1,
        bbox_xyxy=(100, 100, 50, 200),
    )
    with pytest.raises(PersistenceValidationError):
        validate_observation(bad_bbox)

    oob_bbox = VisionObservationRecord(
        session_id=uuid4(),
        camera_id=uuid4(),
        observation_timestamp=now,
        track_id=1,
        bbox_xyxy=(10, 10, 1500, 200),
        frame_width=1280,
    )
    with pytest.raises(PersistenceValidationError):
        validate_observation(oob_bbox)

    bad_meta = VisionObservationRecord(
        session_id=uuid4(),
        camera_id=uuid4(),
        observation_timestamp=now,
        track_id=1,
        track_metadata={"non_serializable": object()},
    )
    with pytest.raises(PersistenceValidationError):
        validate_observation(bad_meta)

    nan_meta = VisionObservationRecord(
        session_id=uuid4(),
        camera_id=uuid4(),
        observation_timestamp=now,
        track_id=1,
        track_metadata={"score": float("nan")},
    )
    with pytest.raises(PersistenceValidationError):
        validate_observation(nan_meta)


@pytest.mark.integration
def test_live_persistence_validation_batching_dedup_and_rollback():
    try:
        r1, r2, c_ok, c_off, c_other, s_active, s_sched, stu_id, now = _seed_active_env()
    except Exception:
        pytest.skip("Live PostgreSQL container is unreachable.")

    try:
        # Invalid session / inactive session / invalid camera / inactive camera / mismatch
        with pytest.raises(PersistenceValidationError):
            ObservationBatchWriter(uuid4(), c_ok)
        with pytest.raises(PersistenceValidationError):
            ObservationBatchWriter(s_sched, c_ok)
        with pytest.raises(PersistenceValidationError):
            ObservationBatchWriter(s_active, uuid4())
        with pytest.raises(PersistenceValidationError):
            ObservationBatchWriter(s_active, c_off)
        with pytest.raises(PersistenceValidationError):
            ObservationBatchWriter(s_active, c_other)

        writer = ObservationBatchWriter(s_active, c_ok, batch_size=2, max_buffer_size=4)

        # 1. Matched observation with separate calibrated confidence & similarity
        r_m = VisionObservationRecord(
            session_id=s_active,
            camera_id=c_ok,
            observation_timestamp=now + timedelta(seconds=2),
            track_id=7,
            bbox_xyxy=(10, 10, 120, 240),
            frame_width=1280,
            frame_height=720,
            student_id=stu_id,
            recognition_status="matched",
            identity_similarity=0.78,
            calibrated_confidence=0.91,
            association_status="associated",
            evidence_ref="private://sess/frame_002.jpg",
            track_metadata={"stride_frame": True},
        )
        assert writer.enqueue(r_m) is None
        # Duplicate skipped
        assert writer.enqueue(r_m) is None
        assert writer.skipped_duplicates == 1

        # 2. Ambiguous association escalates to needs_review and drops student link
        r_amb = VisionObservationRecord(
            session_id=s_active,
            camera_id=c_ok,
            observation_timestamp=now + timedelta(seconds=1),
            track_id=8,
            student_id=stu_id,
            recognition_status="matched",
            identity_similarity=-0.12,
            calibrated_confidence=None,
            association_status="ambiguous",
        )
        flush_res = writer.enqueue(r_amb)
        assert flush_res is not None and flush_res.persisted == 2
        assert flush_res.unpersisted_extra_fields == set()

        # 3. Missing face observation buffered & flushed on close()
        writer.enqueue(
            VisionObservationRecord(
                session_id=s_active,
                camera_id=c_ok,
                observation_timestamp=now + timedelta(seconds=3),
                track_id=9,
                recognition_status="unresolved",
                association_status="no_face",
            )
        )
        close_res = writer.close()
        assert close_res.persisted == 1

        # Verify persisted rows & metadata JSONB in PostgreSQL (ordered by timestamp)
        with session_scope() as db:
            rows = (
                db.execute(
                    select(TrackingObservation)
                    .where(TrackingObservation.session_id == s_active)
                    .order_by(TrackingObservation.observation_timestamp.asc())
                )
                .scalars()
                .all()
            )
            assert len(rows) == 3
            # Row 0: ambiguous, raw negative similarity preserved separately, calibrated confidence stays None
            assert rows[0].track_id == "8"
            assert rows[0].recognition_status == "needs_review"
            assert rows[0].student_id is None
            assert rows[0].confidence_score is None
            assert rows[0].obs_metadata["association_status"] == "ambiguous"
            assert abs(rows[0].obs_metadata["identity_similarity"] - (-0.12)) < 1e-5
            # Row 1: full metadata round-trip
            assert rows[1].track_id == "7"
            assert rows[1].student_id == stu_id
            assert abs(rows[1].confidence_score - 0.91) < 1e-5
            assert rows[1].obs_metadata["bbox_xyxy"] == [10.0, 10.0, 120.0, 240.0]
            assert rows[1].obs_metadata["frame_width"] == 1280
            assert rows[1].obs_metadata["frame_height"] == 720
            assert abs(rows[1].obs_metadata["identity_similarity"] - 0.78) < 1e-5
            assert rows[1].obs_metadata["association_status"] == "associated"
            assert rows[1].obs_metadata["evidence_ref"] == "private://sess/frame_002.jpg"
            assert rows[1].obs_metadata["track_metadata"] == {"stride_frame": True}
            # Row 2: minimal optional metadata
            assert rows[2].track_id == "9"
            assert rows[2].student_id is None
            assert rows[2].obs_metadata == {"association_status": "no_face"}

            # Verify DB server default '{}' when inserting raw row without metadata
            raw_id = uuid4()
            db.execute(
                text(
                    "INSERT INTO tracking_observations "
                    "(observation_id, session_id, camera_id, track_id, observation_timestamp, recognition_status) "
                    "VALUES (:oid, :sid, :cid, 'RAW-1', :ts, 'unresolved')"
                ),
                {"oid": raw_id, "sid": s_active, "cid": c_ok, "ts": now + timedelta(seconds=4)},
            )
            default_meta = db.execute(
                text("SELECT metadata FROM tracking_observations WHERE observation_id = :oid"),
                {"oid": raw_id},
            ).scalar_one()
            assert default_meta == {}
            db.execute(
                text("DELETE FROM tracking_observations WHERE observation_id = :oid"),
                {"oid": raw_id},
            )

        # 4. Rollback retains failed batch in buffer (does not silently lose observations)
        w_fail = ObservationBatchWriter(s_active, c_ok, batch_size=5, max_buffer_size=5)
        w_fail.enqueue(
            VisionObservationRecord(
                session_id=s_active,
                camera_id=c_ok,
                observation_timestamp=now + timedelta(seconds=10),
                track_id=10,
                recognition_status="unknown",
            )
        )
        with patch("vision.persistence.session_scope", side_effect=OperationalError("stmt", {}, Exception("down"))):
            failed_res = w_fail.flush()
        assert failed_res.failed is True
        assert failed_res.persisted == 0
        assert failed_res.buffered_remaining == 1

        # 5. Bounded buffer rejects overflow
        w_cap = ObservationBatchWriter(s_active, c_ok, batch_size=2, max_buffer_size=2, validate_on_init=False)
        with patch.object(w_cap, "flush", return_value=None):
            w_cap.enqueue(
                VisionObservationRecord(s_active, c_ok, now + timedelta(seconds=20), 11)
            )
            w_cap.enqueue(
                VisionObservationRecord(s_active, c_ok, now + timedelta(seconds=21), 12)
            )
            with pytest.raises(PersistenceBufferFullError):
                w_cap.enqueue(
                    VisionObservationRecord(s_active, c_ok, now + timedelta(seconds=22), 13)
                )

        # Confirm total persisted rows stayed at 3
        with session_scope() as db:
            cnt = db.execute(
                select(func.count()).select_from(TrackingObservation).where(TrackingObservation.session_id == s_active)
            ).scalar_one()
            assert cnt == 3
    finally:
        _cleanup(r1, r2, stu_id)
