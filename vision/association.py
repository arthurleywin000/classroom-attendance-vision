"""Geometric face-to-person association for overhead classroom tracking.

Assigns at most one detected face per tracked person and prevents the same face
from being assigned to multiple tracked people. Ambiguous overlapping cases are
explicitly flagged as `ambiguous` instead of forcing an assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from vision.face_recognition import FaceDetection
from vision.tracking import TrackedPerson


@dataclass(frozen=True)
class TrackFaceAssociation:
    """Association outcome between a ByteTrack person track and a detected face."""

    track_id: int
    person_bbox_xyxy: tuple[float, float, float, float]
    face: FaceDetection | None
    containment_ratio: float | None
    status: str  # "associated" | "no_face" | "ambiguous"


def _face_containment_in_person(
    face_box: tuple[float, float, float, float],
    person_box: tuple[float, float, float, float],
    *,
    upper_body_ratio: float = 0.65,
) -> float:
    """Return fraction of face box area inside person box (0.0 if face center is outside upper body)."""
    fx1, fy1, fx2, fy2 = face_box
    px1, py1, px2, py2 = person_box
    face_w = max(0.0, fx2 - fx1)
    face_h = max(0.0, fy2 - fy1)
    face_area = face_w * face_h
    if face_area <= 0.0:
        return 0.0

    person_h = max(0.0, py2 - py1)
    face_cx = (fx1 + fx2) * 0.5
    face_cy = (fy1 + fy2) * 0.5
    if not (px1 <= face_cx <= px2 and py1 <= face_cy <= py1 + upper_body_ratio * person_h):
        return 0.0

    ix1 = max(fx1, px1)
    iy1 = max(fy1, py1)
    ix2 = min(fx2, px2)
    iy2 = min(fy2, py2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / face_area)


def associate_faces_to_tracks(
    tracks: Sequence[TrackedPerson],
    faces: Sequence[FaceDetection],
    *,
    min_containment: float = 0.60,
    upper_body_ratio: float = 0.65,
    ambiguity_margin: float = 0.15,
) -> list[TrackFaceAssociation]:
    """Associate detected faces to tracked people using one-to-one containment matching.

    - If a face plausibly belongs to 2+ overlapping tracks within `ambiguity_margin`,
      that face is withheld and the contending tracks are marked `"ambiguous"`.
    - Tracks with no valid face are returned with `status="no_face"`.
    """
    if not tracks:
        return []
    if not faces:
        return [
            TrackFaceAssociation(
                track_id=t.track_id,
                person_bbox_xyxy=t.bbox_xyxy,
                face=None,
                containment_ratio=None,
                status="no_face",
            )
            for t in tracks
        ]

    num_tracks = len(tracks)
    num_faces = len(faces)
    score_mat = np.zeros((num_tracks, num_faces), dtype=np.float32)

    for ti, track in enumerate(tracks):
        for fi, face in enumerate(faces):
            c = _face_containment_in_person(
                face.bbox_xyxy, track.bbox_xyxy, upper_body_ratio=upper_body_ratio
            )
            if c >= min_containment:
                score_mat[ti, fi] = c

    # Detect faces that ambiguously fit two or more overlapping person boxes
    ambiguous_tracks: set[int] = set()
    usable_face_mask = np.ones(num_faces, dtype=bool)
    for fi in range(num_faces):
        col = score_mat[:, fi]
        candidates = np.where(col >= min_containment)[0]
        if len(candidates) >= 2:
            sorted_idx = candidates[np.argsort(col[candidates])[::-1]]
            best = float(col[sorted_idx[0]])
            second = float(col[sorted_idx[1]])
            if (best - second) < ambiguity_margin:
                usable_face_mask[fi] = False
                ambiguous_tracks.update(int(i) for i in sorted_idx[:2])

    # Build filtered score matrix and solve 1-to-1 optimal assignment
    filtered = score_mat.copy()
    filtered[:, ~usable_face_mask] = 0.0
    row_ind, col_ind = linear_sum_assignment(-filtered)

    assigned: dict[int, tuple[FaceDetection, float]] = {}
    for ti, fi in zip(row_ind, col_ind):
        val = float(filtered[ti, fi])
        if val >= min_containment:
            assigned[int(ti)] = (faces[int(fi)], val)

    outcomes: list[TrackFaceAssociation] = []
    for ti, track in enumerate(tracks):
        if ti in assigned:
            face_obj, ratio = assigned[ti]
            outcomes.append(
                TrackFaceAssociation(
                    track_id=track.track_id,
                    person_bbox_xyxy=track.bbox_xyxy,
                    face=face_obj,
                    containment_ratio=round(ratio, 4),
                    status="associated",
                )
            )
        elif ti in ambiguous_tracks:
            outcomes.append(
                TrackFaceAssociation(
                    track_id=track.track_id,
                    person_bbox_xyxy=track.bbox_xyxy,
                    face=None,
                    containment_ratio=None,
                    status="ambiguous",
                )
            )
        else:
            outcomes.append(
                TrackFaceAssociation(
                    track_id=track.track_id,
                    person_bbox_xyxy=track.bbox_xyxy,
                    face=None,
                    containment_ratio=None,
                    status="no_face",
                )
            )
    return outcomes
