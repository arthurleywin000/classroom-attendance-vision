"""Reproducible Ultralytics YOLO person-detection training & evaluation wrapper.

Does NOT run automatically on import. Requires optional `ultralytics` + PyTorch.
Supports checkpoint saving, resuming (`--resume`), and evaluation metrics
(precision, recall, mAP50, mAP50-95).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or resume YOLO person detection.")
    parser.add_argument("--config", type=Path, default=Path("vision/scripts/yolo_train_config.yaml"))
    parser.add_argument("--profile", choices=["cpu_smoke_profile", "gpu_recommended_profile"], default="cpu_smoke_profile")
    parser.add_argument("--resume", type=Path, default=None, help="Path to last.pt checkpoint to resume.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved training arguments and exit.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset_cfg = cfg["dataset"]
    profile = cfg[args.profile]

    if args.dry_run:
        print("Dataset config:", dataset_cfg)
        print("Selected profile:", args.profile, profile)
        return

    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed. See vision/requirements-optional.txt before training."
        ) from exc

    data_yaml_path = Path(dataset_cfg["path"]) / "data.yaml"
    if not data_yaml_path.exists():
        raise SystemExit(f"Missing dataset YAML: {data_yaml_path}. Prepare the dataset first.")

    model = YOLO(str(args.resume) if args.resume else profile["model"])
    if args.resume:
        results = model.train(resume=True)
    else:
        results = model.train(
            data=str(data_yaml_path),
            imgsz=profile["imgsz"],
            batch=profile["batch"],
            epochs=profile["epochs"],
            device=profile["device"],
            workers=profile["workers"],
            patience=profile["patience"],
            save_period=profile["save_period"],
            project=profile["project"],
            name=profile["name"],
            seed=profile["seed"],
        )

    metrics = model.val(data=str(data_yaml_path), imgsz=profile["imgsz"], device=profile["device"])
    print("Precision:", getattr(metrics.box, "mp", None))
    print("Recall:", getattr(metrics.box, "mr", None))
    print("mAP50:", getattr(metrics.box, "map50", None))
    print("mAP50-95:", getattr(metrics.box, "map", None))
    print("Run output:", results)


if __name__ == "__main__":
    main()
