"""Dataset validation, conversion, statistics, and leakage-safe splitting utilities.

Supports:
- Auditing image/label folders for missing, corrupt, or out-of-range YOLO annotations.
- Converting CrowdHuman `.odgt` annotations (`vbox` or `fbox`) to YOLO TXT format.
- Group/session-aware train/val/test splitting so frames from the same recording
  session never leak across splits.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil
from typing import Iterable

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_valid_image(path: Path) -> tuple[bool, tuple[int, int] | None]:
    """Return (is_valid, (width, height)) by decoding the image with OpenCV."""
    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return False, None
    h, w = img.shape[:2]
    return True, (w, h)


def validate_yolo_label_file(label_path: Path) -> tuple[list[int], list[str]]:
    """Validate normalized YOLO TXT lines: `<class_id> <xc> <yc> <w> <h>`."""
    classes: list[int] = []
    errors: list[str] = []
    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {line_no}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
        except ValueError:
            errors.append(f"line {line_no}: non-numeric value")
            continue
        if cls_id < 0:
            errors.append(f"line {line_no}: negative class id {cls_id}")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            errors.append(f"line {line_no}: box out of normalized (0,1] bounds")
        classes.append(cls_id)
    return classes, errors


def audit_yolo_dataset(images_dir: Path, labels_dir: Path) -> dict[str, object]:
    """Audit images and YOLO labels; report missing, corrupt, and invalid entries."""
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    corrupt_images: list[str] = []
    missing_labels: list[str] = []
    invalid_labels: dict[str, list[str]] = {}
    class_counts: Counter[int] = Counter()

    for img_path in images:
        ok, _ = is_valid_image(img_path)
        if not ok:
            corrupt_images.append(img_path.name)
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels.append(img_path.name)
            continue
        classes, errors = validate_yolo_label_file(lbl_path)
        class_counts.update(classes)
        if errors:
            invalid_labels[lbl_path.name] = errors

    return {
        "total_images": len(images),
        "corrupt_images": corrupt_images,
        "missing_labels": missing_labels,
        "invalid_labels": invalid_labels,
        "class_distribution": dict(sorted(class_counts.items())),
    }


def convert_crowdhuman_odgt_to_yolo(
    odgt_path: Path,
    images_dir: Path,
    output_labels_dir: Path,
    *,
    box_key: str = "vbox",
    person_class_id: int = 0,
) -> dict[str, int]:
    """Convert CrowdHuman `.odgt` JSON lines to single-class YOLO person TXT labels.

    `box_key`: `vbox` (visible region, recommended for seated/occluded students)
    or `fbox` (full body).
    """
    if box_key not in {"vbox", "fbox", "hbox"}:
        raise ValueError("box_key must be one of: vbox, fbox, hbox")
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    stats = {"images_processed": 0, "boxes_written": 0, "missing_images": 0, "ignored_boxes": 0}

    with odgt_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            image_id = record["ID"]
            img_path = images_dir / f"{image_id}.jpg"
            if not img_path.exists():
                stats["missing_images"] += 1
                continue
            ok, dims = is_valid_image(img_path)
            if not ok or dims is None:
                stats["missing_images"] += 1
                continue
            img_w, img_h = dims

            out_lines: list[str] = []
            for gt in record.get("gtboxes", []):
                if gt.get("tag") != "person" or gt.get("extra", {}).get("ignore", 0) == 1:
                    stats["ignored_boxes"] += 1
                    continue
                x, y, bw, bh = gt[box_key]
                # Clip to image bounds before normalizing
                x1 = max(0.0, float(x))
                y1 = max(0.0, float(y))
                x2 = min(float(img_w), float(x + bw))
                y2 = min(float(img_h), float(y + bh))
                cw, ch = x2 - x1, y2 - y1
                if cw <= 1.0 or ch <= 1.0:
                    stats["ignored_boxes"] += 1
                    continue
                xc = (x1 + cw / 2.0) / img_w
                yc = (y1 + ch / 2.0) / img_h
                nw = cw / img_w
                nh = ch / img_h
                out_lines.append(f"{person_class_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                stats["boxes_written"] += 1

            (output_labels_dir / f"{image_id}.txt").write_text("\n".join(out_lines), encoding="utf-8")
            stats["images_processed"] += 1

    return stats


def _extract_session_group(filename_stem: str, separator: str = "_frame") -> str:
    """Group related video frames by session prefix to avoid train/val/test leakage."""
    if separator in filename_stem:
        return filename_stem.split(separator, 1)[0]
    return filename_stem


def split_dataset_by_group(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    *,
    ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
    seed: int = 42,
    group_separator: str = "_frame",
    copy_files: bool = True,
) -> dict[str, dict[str, int]]:
    """Split image/label pairs into train/val/test grouped by recording session."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1.0")

    groups: dict[str, list[Path]] = defaultdict(list)
    for img_path in sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        groups[_extract_session_group(img_path.stem, group_separator)].append(img_path)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n = len(group_keys)
    n_train = max(1, int(round(n * ratios[0]))) if n >= 3 else max(1, n - (1 if n > 1 else 0))
    n_val = max(1, int(round(n * ratios[1]))) if n >= 3 else (1 if n == 2 else 0)
    if n_train + n_val > n:
        n_val = max(0, n - n_train)

    split_map: dict[str, Iterable[str]] = {
        "train": group_keys[:n_train],
        "val": group_keys[n_train : n_train + n_val],
        "test": group_keys[n_train + n_val :],
    }

    summary: dict[str, dict[str, int]] = {}
    for split_name, keys in split_map.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        file_count = 0
        group_count = 0
        for g in keys:
            group_count += 1
            for img_path in groups[g]:
                lbl_path = labels_dir / f"{img_path.stem}.txt"
                if copy_files:
                    shutil.copy2(img_path, img_out / img_path.name)
                    if lbl_path.exists():
                        shutil.copy2(lbl_path, lbl_out / lbl_path.name)
                file_count += 1
        summary[split_name] = {"groups": group_count, "images": file_count}
    return summary


def resize_images(input_dir: Path, output_dir: Path, max_side: int = 1280) -> int:
    """Resize images preserving aspect ratio so the longer edge <= max_side."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for img_path in sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(output_dir / img_path.name), img)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit, convert, resize, and group-split vision datasets.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit YOLO images/labels directory.")
    p_audit.add_argument("--images", type=Path, required=True)
    p_audit.add_argument("--labels", type=Path, required=True)

    p_ch = sub.add_parser("crowdhuman-to-yolo", help="Convert CrowdHuman .odgt to YOLO TXT.")
    p_ch.add_argument("--odgt", type=Path, required=True)
    p_ch.add_argument("--images", type=Path, required=True)
    p_ch.add_argument("--out-labels", type=Path, required=True)
    p_ch.add_argument("--box-key", choices=["vbox", "fbox", "hbox"], default="vbox")

    p_split = sub.add_parser("split", help="Session-grouped train/val/test split.")
    p_split.add_argument("--images", type=Path, required=True)
    p_split.add_argument("--labels", type=Path, required=True)
    p_split.add_argument("--out", type=Path, required=True)
    p_split.add_argument("--seed", type=int, default=42)
    p_split.add_argument("--separator", default="_frame")

    p_resize = sub.add_parser("resize", help="Resize images to max side length.")
    p_resize.add_argument("--images", type=Path, required=True)
    p_resize.add_argument("--out", type=Path, required=True)
    p_resize.add_argument("--max-side", type=int, default=1280)

    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit_yolo_dataset(args.images, args.labels), indent=2))
    elif args.command == "crowdhuman-to-yolo":
        print(json.dumps(convert_crowdhuman_odgt_to_yolo(args.odgt, args.images, args.out_labels, box_key=args.box_key), indent=2))
    elif args.command == "split":
        print(json.dumps(split_dataset_by_group(args.images, args.labels, args.out, seed=args.seed, group_separator=args.separator), indent=2))
    elif args.command == "resize":
        print(json.dumps({"resized_images": resize_images(args.images, args.out, max_side=args.max_side)}, indent=2))


if __name__ == "__main__":
    main()
