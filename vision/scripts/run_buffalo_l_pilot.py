"""InsightFace buffalo_l CPU pilot benchmark and rollback-isolated DB check.

Validates:
- Model load time and process memory (RSS) on CPUExecutionProvider.
- Per-image face detection, alignment, 512-D normalized embedding extraction,
  detection confidence, inference time, and rejection reasons.
- Genuine vs. impostor cosine similarity distributions and FAR/FRR/EER
  (reusing `evaluate_recognition.evaluate_cosine_thresholds`).
- Optional PostgreSQL + pgvector round-trip inside a rolled-back transaction
  (zero records persist in production tables).
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_SCRIPT_DIR), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from enrol_student_embeddings import IMAGE_EXTENSIONS, l2_normalize  # noqa: E402
from evaluate_recognition import evaluate_cosine_thresholds  # noqa: E402


def get_rss_mb() -> float | None:
    """Return current process working set (RSS) in MB on Windows."""
    if sys.platform != "win32":
        return None
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return None


def _discover_pilot_images(pilot_dir: Path) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for sub in sorted(p for p in pilot_dir.iterdir() if p.is_dir()):
        for img in sorted(sub.iterdir()):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS:
                items.append((sub.name, img))
    return items


def _test_pgvector_rollback(
    embeddings: np.ndarray, labels: np.ndarray, model_pack: str
) -> dict[str, object]:
    """Store, retrieve, and cosine-search pilot embeddings inside a rolled-back transaction."""
    from sqlalchemy.orm import Session
    from app.db import FaceEmbedding, Student, get_engine, search_similar_embeddings
    from app.settings import settings

    if embeddings.shape[1] != settings.embedding_dimension:
        raise ValueError(
            f"Dimension mismatch: expected {settings.embedding_dimension}, got {embeddings.shape[1]}"
        )

    engine = get_engine()
    connection = engine.connect()
    transaction = connection.begin()
    db = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        unique_labels = sorted(set(labels.tolist()))
        student_map = {}
        for idx, lbl in enumerate(unique_labels, start=1):
            stu = Student(
                registration_number=f"PILOT-TMP-{idx:03d}",
                full_name=f"Pilot Temporary {lbl}",
                department="PILOT",
                semester=1,
                is_active=True,
            )
            db.add(stu)
            db.flush()
            student_map[lbl] = stu.student_id

        for emb, lbl in zip(embeddings, labels.tolist()):
            db.add(
                FaceEmbedding(
                    student_id=student_map[lbl],
                    embedding=emb.astype(np.float32).tolist(),
                    model_name="ArcFace",
                    model_version=model_pack,
                )
            )
        db.flush()

        # Verify self-match top-1 retrieval for the first vector
        query = embeddings[0].astype(np.float32).tolist()
        matches = search_similar_embeddings(db, query, top_k=3, model_name="ArcFace")
        top1 = matches[0] if matches else None
        return {
            "status": "ok",
            "inserted_temp_students": len(unique_labels),
            "inserted_temp_embeddings": int(len(embeddings)),
            "top1_matches_query_label": (
                top1 is not None and top1.student_id == student_map[labels[0]]
            ),
            "top1_cosine_distance": round(top1.cosine_distance, 6) if top1 else None,
            "top1_cosine_similarity": round(top1.cosine_similarity, 6) if top1 else None,
            "rolled_back": True,
        }
    finally:
        db.close()
        transaction.rollback()
        connection.close()


def run_pilot(
    pilot_dir: Path,
    *,
    model_pack: str = "buffalo_l",
    min_det_score: float = 0.60,
    min_face_size: int = 40,
    test_db_rollback: bool = False,
) -> dict[str, object]:
    from insightface.app import FaceAnalysis

    items = _discover_pilot_images(pilot_dir)
    if not items:
        return {
            "status": "awaiting_pilot_data",
            "message": f"No volunteer images found under {pilot_dir}. See README.md in that folder.",
        }

    rss_before = get_rss_mb()
    t_load = time.perf_counter()
    analyzer = FaceAnalysis(name=model_pack, providers=["CPUExecutionProvider"])
    analyzer.prepare(ctx_id=-1, det_size=(640, 640))
    load_sec = time.perf_counter() - t_load
    rss_after = get_rss_mb()

    records: list[dict[str, object]] = []
    accepted_embs: list[np.ndarray] = []
    accepted_labels: list[str] = []
    latencies_ms: list[float] = []
    rejection_counts: dict[str, int] = {}

    for label, path in items:
        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            rejection_counts["corrupt_or_unreadable_image"] = (
                rejection_counts.get("corrupt_or_unreadable_image", 0) + 1
            )
            records.append({"volunteer": label, "file": path.name, "status": "corrupt_or_unreadable_image"})
            continue

        t0 = time.perf_counter()
        faces = analyzer.get(img)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        reason = None
        det_score = None
        bbox_min_side = None
        if len(faces) == 0:
            reason = "no_face_detected"
        elif len(faces) > 1:
            reason = f"multiple_faces_detected ({len(faces)})"
        else:
            face = faces[0]
            det_score = round(float(face.det_score), 4)
            x1, y1, x2, y2 = face.bbox
            bbox_min_side = round(float(min(x2 - x1, y2 - y1)), 1)
            if bbox_min_side < min_face_size:
                reason = "face_too_small"
            elif det_score < min_det_score:
                reason = "low_det_score"
            elif face.normed_embedding is None:
                reason = "missing_embedding"

        if reason is not None:
            key = reason.split(" ", 1)[0]
            rejection_counts[key] = rejection_counts.get(key, 0) + 1
            records.append(
                {
                    "volunteer": label,
                    "file": path.name,
                    "status": reason,
                    "det_score": det_score,
                    "bbox_min_side_px": bbox_min_side,
                    "latency_ms": round(latency_ms, 2),
                }
            )
            continue

        emb = l2_normalize(np.asarray(faces[0].normed_embedding, dtype=np.float32))
        accepted_embs.append(emb)
        accepted_labels.append(label)
        records.append(
            {
                "volunteer": label,
                "file": path.name,
                "status": "ok",
                "det_score": det_score,
                "bbox_min_side_px": bbox_min_side,
                "embedding_dim": int(emb.shape[0]),
                "embedding_norm": round(float(np.linalg.norm(emb)), 6),
                "latency_ms": round(latency_ms, 2),
            }
        )

    recognition_metrics: dict[str, object] | None = None
    db_check: dict[str, object] | None = None
    if accepted_embs:
        emb_arr = np.vstack(accepted_embs)
        lbl_arr = np.asarray(accepted_labels)
        unique_ids = set(accepted_labels)
        if len(unique_ids) >= 2 and any(accepted_labels.count(u) >= 2 for u in unique_ids):
            recognition_metrics = evaluate_cosine_thresholds(emb_arr, lbl_arr)
        else:
            recognition_metrics = {
                "status": "insufficient_samples",
                "note": "Need >= 2 volunteers and >= 2 accepted images for at least one volunteer.",
            }
        if test_db_rollback:
            db_check = _test_pgvector_rollback(emb_arr, lbl_arr, model_pack)

    return {
        "model_pack": model_pack,
        "provider": "CPUExecutionProvider",
        "load_and_prepare_seconds": round(load_sec, 2),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "total_images": len(items),
        "accepted_images": len(accepted_embs),
        "rejected_images": len(items) - len(accepted_embs),
        "rejection_counts": rejection_counts,
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "min_latency_ms": round(float(np.min(latencies_ms)), 2) if latencies_ms else None,
        "max_latency_ms": round(float(np.max(latencies_ms)), 2) if latencies_ms else None,
        "recognition_metrics": recognition_metrics,
        "pgvector_rollback_check": db_check,
        "per_image": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run InsightFace buffalo_l CPU pilot test.")
    parser.add_argument("--pilot-dir", type=Path, default=Path("vision/datasets/pilot_insightface"))
    parser.add_argument("--model-pack", default="buffalo_l", choices=["buffalo_l", "buffalo_s", "buffalo_sc", "antelopev2"])
    parser.add_argument("--min-det-score", type=float, default=0.60)
    parser.add_argument("--min-face-size", type=int, default=40)
    parser.add_argument("--test-db-rollback", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_pilot(
        args.pilot_dir,
        model_pack=args.model_pack,
        min_det_score=args.min_det_score,
        min_face_size=args.min_face_size,
        test_db_rollback=args.test_db_rollback,
    )
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
