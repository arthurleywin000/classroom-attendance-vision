"""Synthetic unit tests for TemporalAttendanceEstimator.

All data in this file is synthetic — clearly separated from real classroom evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.attendance_estimator import (  # noqa: E402
    AttendancePolicy,
    ObservationEvent,
    TemporalAttendanceEstimator,
)


def _ev(
    track_id: int,
    ts: float,
    *,
    student_id: str | None = None,
    conf: float | None = None,
    decision: str = "unresolved",
    assoc: str = "no_face",
    evidence: str | None = None,
) -> ObservationEvent:
    return ObservationEvent(
        track_id=track_id,
        timestamp=ts,
        bbox_xyxy=(100, 100, 200, 300),
        frame_width=1280,
        frame_height=720,
        student_id=student_id,
        confidence=conf,
        identity_decision=decision,
        association_status=assoc,
        evidence_ref=evidence,
    )


def run_all_tests() -> dict[str, bool]:
    # 1. Consistently identified student + single recognition does NOT confirm presence
    pol = AttendancePolicy(
        min_consistent_matches=2,
        min_presence_duration_s=10.0,
        min_presence_ratio=0.5,
        session_duration_s=20.0,
        max_gap_s=5.0,
        track_ttl_s=15.0,
    )
    est = TemporalAttendanceEstimator("sess-1", pol)
    t = est.observe(_ev(1, 0.0, student_id="S1", conf=0.78, decision="matched", assoc="associated"))
    assert t.state == "temporarily_unidentified"  # 1 match != identified or present
    t = est.observe(_ev(1, 4.0, student_id="S1", conf=0.81, decision="matched", assoc="associated"))
    assert t.state == "identified"
    # 2. Temporary face disappearance (body track stays visible, no face)
    est.observe(_ev(1, 8.0, assoc="no_face"))
    est.observe(_ev(1, 12.0, assoc="no_face"))
    decisions, reviews = est.finalize_session(enrolled_student_ids=["S1", "S2"])
    d_map = {d.student_id: d for d in decisions}
    assert d_map["S1"].state == "presence_confirmed"
    assert d_map["S1"].presence_duration_s == 12.0
    assert d_map["S1"].presence_ratio == 0.6
    assert d_map["S2"].state == "absent"
    assert reviews == []

    # 3. Track expiration + reappearance with same identity on a new track_id
    est2 = TemporalAttendanceEstimator("sess-2", pol)
    est2.observe(_ev(1, 0.0, student_id="S1", conf=0.75, decision="matched", assoc="associated"))
    est2.observe(_ev(1, 4.0, student_id="S1", conf=0.79, decision="matched", assoc="associated"))
    expired = est2.expire_inactive_tracks(current_ts=25.0)
    assert expired == [1]
    assert est2.tracks[1].expired is True
    # Reappears as track_id=2
    est2.observe(_ev(2, 26.0, student_id="S1", conf=0.82, decision="matched", assoc="associated"))
    est2.observe(_ev(2, 30.0, student_id="S1", conf=0.83, decision="matched", assoc="associated"))
    est2.observe(_ev(2, 34.0, assoc="no_face"))
    dec2, rev2 = est2.finalize_session()
    assert len(dec2) == 1 and dec2[0].state == "presence_confirmed"
    assert dec2[0].track_ids == (1, 2)
    assert dec2[0].presence_duration_s == 12.0  # 4s + 8s merged cleanly
    assert rev2 == []

    # 4. Conflicting identities inside a single track
    est3 = TemporalAttendanceEstimator("sess-3", pol)
    est3.observe(_ev(1, 0.0, student_id="S1", conf=0.74, decision="matched", assoc="associated"))
    tl_c = est3.observe(_ev(1, 2.0, student_id="S2", conf=0.76, decision="matched", assoc="associated"))
    assert tl_c.state == "pending_manual_verification"
    _, rev3 = est3.finalize_session()
    assert len(rev3) == 1 and "conflicting_identities" in rev3[0].reason

    # 5. Duplicate student claim across two simultaneously active tracks
    est4 = TemporalAttendanceEstimator("sess-4", pol)
    est4.observe(_ev(1, 0.0, student_id="S1", conf=0.80, decision="matched", assoc="associated"))
    est4.observe(_ev(1, 1.0, student_id="S1", conf=0.81, decision="matched", assoc="associated"))
    est4.observe(_ev(2, 2.0, student_id="S1", conf=0.79, decision="matched", assoc="associated"))
    tl_dup = est4.observe(_ev(2, 3.0, student_id="S1", conf=0.78, decision="matched", assoc="associated"))
    assert tl_dup.state == "pending_manual_verification"
    assert "duplicate_student_claimed" in tl_dup.conflict_reason

    # 6. Insufficient presence duration -> manual verification (not confirmed present)
    est5 = TemporalAttendanceEstimator("sess-5", pol)
    est5.observe(_ev(1, 0.0, student_id="S1", conf=0.80, decision="matched", assoc="associated"))
    est5.observe(_ev(1, 3.0, student_id="S1", conf=0.82, decision="matched", assoc="associated"))
    dec5, rev5 = est5.finalize_session()
    assert dec5[0].state == "pending_manual_verification"
    assert len(rev5) == 1 and "insufficient_duration" in rev5[0].reason

    # 7. Unidentified / ambiguous / rejected tracks & manual verification generation
    est6 = TemporalAttendanceEstimator("sess-6", pol)
    est6.observe(_ev(1, 0.0, assoc="no_face", evidence="frame_0001.jpg"))
    est6.observe(_ev(2, 0.0, assoc="ambiguous", evidence="frame_0002.jpg"))
    est6.observe(_ev(3, 0.0, assoc="no_face"))
    est6.reject_track(3, "false_positive_chair")
    assert est6.tracks[3].state == "rejected"
    _, rev6 = est6.finalize_session()
    rev_tracks = {r.track_ids[0] for r in rev6}
    assert rev_tracks == {1, 2}

    # 8. No policy configured -> never invents thresholds
    est7 = TemporalAttendanceEstimator("sess-7", AttendancePolicy())
    est7.observe(_ev(1, 0.0, student_id="S1", conf=0.90, decision="matched", assoc="associated"))
    est7.observe(_ev(1, 10.0, student_id="S1", conf=0.90, decision="matched", assoc="associated"))
    dec7, rev7 = est7.finalize_session()
    assert dec7[0].state == "pending_manual_verification"
    assert rev7[0].reason == "no_presence_threshold_configured"

    # 9. Session reset clears all state cleanly
    est7.reset("sess-8")
    assert est7.session_id == "sess-8"
    assert est7.tracks == {}
    assert est7.rejected_tracks == set()

    return {
        "consistent_identity_and_single_match_guard": True,
        "temporary_face_disappearance": True,
        "track_expiration_and_reappearance_merge": True,
        "conflicting_identities": True,
        "duplicate_student_claims": True,
        "insufficient_presence_duration": True,
        "manual_verification_and_rejection": True,
        "no_hardcoded_policy_threshold": True,
        "session_reset": True,
    }


if __name__ == "__main__":
    print(json.dumps({"synthetic_unit_tests": run_all_tests()}, indent=2))
