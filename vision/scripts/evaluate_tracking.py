"""MOT-format multi-object tracking evaluation utility (MOTA, IDSW, IDF1).

Expects standard MOTChallenge CSV lines:
`frame,id,bb_left,bb_top,bb_width,bb_height,conf,x,y,z`
Uses `scipy.optimize.linear_sum_assignment` for frame-level IoU matching
and global identity matching for IDF1.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def _load_mot_file(path: Path) -> dict[int, list[tuple[int, tuple[float, float, float, float]]]]:
    frames: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        frame = int(parts[0])
        obj_id = int(parts[1])
        x, y, w, h = map(float, parts[2:6])
        if len(parts) >= 7 and float(parts[6]) == 0:
            continue  # Skip ignored regions
        frames[frame].append((obj_id, (x, y, x + w, y + h)))
    return frames


def _iou_matrix(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> np.ndarray:
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def evaluate_mot(
    gt_path: Path, pred_path: Path, *, iou_threshold: float = 0.5
) -> dict[str, float | int]:
    """Compute MOTA, IDSW, FP, FN, and IDF1 between MOT ground truth and predictions."""
    gt_frames = _load_mot_file(gt_path)
    pred_frames = _load_mot_file(pred_path)
    all_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))

    total_gt = 0
    total_pred = 0
    fp = 0
    fn = 0
    idsw = 0
    last_pred_for_gt: dict[int, int] = {}
    pair_matches: dict[tuple[int, int], int] = defaultdict(int)

    for frame in all_frames:
        gt_items = gt_frames.get(frame, [])
        pred_items = pred_frames.get(frame, [])
        total_gt += len(gt_items)
        total_pred += len(pred_items)

        if not gt_items:
            fp += len(pred_items)
            continue
        if not pred_items:
            fn += len(gt_items)
            continue

        ious = _iou_matrix([b for _, b in gt_items], [b for _, b in pred_items])
        row_ind, col_ind = linear_sum_assignment(1.0 - ious)
        matched_gt = set()
        matched_pred = set()
        for r, c in zip(row_ind, col_ind):
            if ious[r, c] < iou_threshold:
                continue
            matched_gt.add(r)
            matched_pred.add(c)
            gt_id = gt_items[r][0]
            pred_id = pred_items[c][0]
            if gt_id in last_pred_for_gt and last_pred_for_gt[gt_id] != pred_id:
                idsw += 1
            last_pred_for_gt[gt_id] = pred_id
            pair_matches[(gt_id, pred_id)] += 1

        fn += len(gt_items) - len(matched_gt)
        fp += len(pred_items) - len(matched_pred)

    # Global bipartite assignment for IDF1
    gt_ids = sorted({gt_id for gt_id, _ in pair_matches})
    pred_ids = sorted({pred_id for _, pred_id in pair_matches})
    idtp = 0
    if gt_ids and pred_ids:
        score = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
        gt_idx = {gid: i for i, gid in enumerate(gt_ids)}
        pred_idx = {pid: j for j, pid in enumerate(pred_ids)}
        for (gid, pid), count in pair_matches.items():
            score[gt_idx[gid], pred_idx[pid]] = count
        r_ind, c_ind = linear_sum_assignment(-score)
        idtp = int(sum(score[r, c] for r, c in zip(r_ind, c_ind)))

    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt > 0 else 0.0
    idf1 = (2.0 * idtp) / (total_gt + total_pred) if (total_gt + total_pred) > 0 else 0.0

    return {
        "total_gt": total_gt,
        "total_pred": total_pred,
        "fp": fp,
        "fn": fn,
        "id_switches": idsw,
        "idtp": idtp,
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MOT-format tracking predictions.")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(evaluate_mot(args.gt, args.pred, iou_threshold=args.iou_threshold), indent=2))


if __name__ == "__main__":
    main()
