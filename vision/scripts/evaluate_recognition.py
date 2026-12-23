"""Cosine-similarity face recognition and open-set threshold evaluation utility.

Computes genuine vs. impostor cosine similarity distributions, FAR, FRR, TAR,
and approximate EER across thresholds. Works on pre-computed embedding `.npz`
files (keys: `embeddings` [N, D], `labels` [N]) so evaluation is decoupled from
model inference and never uses public identities as real classroom students.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def evaluate_cosine_thresholds(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    num_thresholds: int = 201,
) -> dict[str, object]:
    """Compute FAR, FRR, TAR, and EER across cosine similarity thresholds in [-1, 1]."""
    if embeddings.ndim != 2 or len(embeddings) < 2:
        raise ValueError("embeddings must be a 2D array with at least 2 samples.")
    if len(labels) != len(embeddings):
        raise ValueError("labels length must match embeddings rows.")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero-norm embedding detected.")
    normed = embeddings / norms

    sim_matrix = normed @ normed.T
    tri_i, tri_j = np.triu_indices(len(labels), k=1)
    pair_sims = sim_matrix[tri_i, tri_j]
    is_genuine = labels[tri_i] == labels[tri_j]

    genuine_scores = pair_sims[is_genuine]
    impostor_scores = pair_sims[~is_genuine]
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        raise ValueError("Need both genuine (same-ID) and impostor (different-ID) pairs.")

    thresholds = np.linspace(0.0, 1.0, num_thresholds)
    best_diff = float("inf")
    eer = 0.0
    eer_threshold = 0.0
    sweep: list[dict[str, float]] = []

    for thr in thresholds:
        far = float(np.mean(impostor_scores >= thr))
        frr = float(np.mean(genuine_scores < thr))
        tar = 1.0 - frr
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            eer = (far + frr) / 2.0
            eer_threshold = float(thr)
        sweep.append({"threshold": round(float(thr), 4), "far": far, "frr": frr, "tar": tar})

    return {
        "num_samples": int(len(labels)),
        "num_genuine_pairs": int(len(genuine_scores)),
        "num_impostor_pairs": int(len(impostor_scores)),
        "genuine_mean": round(float(np.mean(genuine_scores)), 4),
        "impostor_mean": round(float(np.mean(impostor_scores)), 4),
        "eer": round(eer, 4),
        "eer_threshold": round(eer_threshold, 4),
        "sample_sweep": sweep[::20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cosine similarity FAR/FRR/TAR/EER.")
    parser.add_argument("--embeddings-npz", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.embeddings_npz)
    report = evaluate_cosine_thresholds(data["embeddings"], data["labels"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
