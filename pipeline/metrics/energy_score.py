"""Energy Score metrics for 3D target evaluation.

Implements the energy score from the paper (eq:energy_score).
Operates on 3D centroids of detected object point clouds.

    ES_o = (1/|D_o|) * sum_{i in D_o} ||c_i - c_gt||
         - (1 / 2|D_o|^2) * sum_{i,j in D_o} ||c_i - c_j||

Lower is better.  A perfect predictor that always returns c_gt gets ES=0
(the pairwise term is also 0 with identical centroids).

The support-overlap variant below replaces centroid distance with voxel
Jaccard distance between target-support clouds.  It is intended for planner
handoff evaluation, where a target hypothesis is useful when it contributes
semantic support in the GT target region even if its whole-object centroid is
not within a fixed radius.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def energy_score(
    predicted_centroids: np.ndarray,
    gt_centroid: np.ndarray,
) -> float:
    """Compute energy score from predicted centroids and ground-truth centroid.

    Args:
        predicted_centroids: (N, 3) array — centroids from detected samples.
        gt_centroid: (3,) array — ground truth centroid.

    Returns:
        ES value in meters.  Lower is better.
    """
    predicted_centroids = np.asarray(predicted_centroids, dtype=np.float64)
    gt_centroid = np.asarray(gt_centroid, dtype=np.float64)

    if predicted_centroids.ndim != 2 or predicted_centroids.shape[1] != 3:
        raise ValueError(f"predicted_centroids must be (N, 3), got {predicted_centroids.shape}")
    if gt_centroid.shape != (3,):
        raise ValueError(f"gt_centroid must be (3,), got {gt_centroid.shape}")

    n = len(predicted_centroids)
    if n == 0:
        return float("inf")

    # Term 1: mean distance to GT
    dists_to_gt = np.linalg.norm(predicted_centroids - gt_centroid, axis=1)
    mean_dist_to_gt = float(np.mean(dists_to_gt))

    # Term 2: mean pairwise distance
    if n == 1:
        mean_pairwise = 0.0
    else:
        # Efficient pairwise via broadcasting: (N, 1, 3) - (1, N, 3) -> (N, N, 3)
        diff = predicted_centroids[:, None, :] - predicted_centroids[None, :, :]
        pw_dists = np.linalg.norm(diff, axis=2)
        mean_pairwise = float(pw_dists.sum()) / (n * n)

    return mean_dist_to_gt - 0.5 * mean_pairwise


def energy_score_reference(
    predicted_centroids: np.ndarray,
    reference_centroids: np.ndarray,
) -> float:
    """Compute energy score against an empirical reference distribution.

    Args:
        predicted_centroids: (N, 3) array -- centroids from detected samples.
        reference_centroids: (L, 3) array -- empirical reference centroids.

    Returns:
        ES value in meters. Lower is better. The first term is the mean
        predicted-to-reference distance, and the second term is the usual
        detected-prediction spread correction.
    """
    predicted_centroids = np.asarray(predicted_centroids, dtype=np.float64)
    reference_centroids = np.asarray(reference_centroids, dtype=np.float64)

    if predicted_centroids.ndim != 2 or predicted_centroids.shape[1] != 3:
        raise ValueError(f"predicted_centroids must be (N, 3), got {predicted_centroids.shape}")
    if reference_centroids.ndim != 2 or reference_centroids.shape[1] != 3:
        raise ValueError(f"reference_centroids must be (L, 3), got {reference_centroids.shape}")

    n = len(predicted_centroids)
    m = len(reference_centroids)
    if n == 0 or m == 0:
        return float("inf")

    cross = predicted_centroids[:, None, :] - reference_centroids[None, :, :]
    mean_dist_to_reference = float(np.linalg.norm(cross, axis=2).mean())

    if n == 1:
        mean_pairwise = 0.0
    else:
        diff = predicted_centroids[:, None, :] - predicted_centroids[None, :, :]
        mean_pairwise = float(np.linalg.norm(diff, axis=2).mean())

    return mean_dist_to_reference - 0.5 * mean_pairwise


def _as_cloud(points: np.ndarray) -> np.ndarray:
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(cloud) == 0:
        return cloud
    return cloud[np.isfinite(cloud).all(axis=1)]


def _voxel_set(points: np.ndarray, voxel_size: float, origin: np.ndarray) -> set[tuple[int, int, int]]:
    cloud = _as_cloud(points)
    if len(cloud) == 0:
        return set()
    keys = np.floor((cloud - origin) / float(voxel_size)).astype(np.int64)
    return {tuple(int(v) for v in key) for key in keys}


def _jaccard(a: set[tuple[int, int, int]], b: set[tuple[int, int, int]]) -> float:
    union = len(a | b)
    if union == 0:
        return 1.0
    return len(a & b) / union


def _prf(pred: set[tuple[int, int, int]], gt: set[tuple[int, int, int]]) -> tuple[float, float, float, int]:
    inter = len(pred & gt)
    precision = inter / len(pred) if pred else 0.0
    recall = inter / len(gt) if gt else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, inter


def support_overlap_energy_score(
    sample_clouds: list[np.ndarray],
    gt_cloud: np.ndarray,
    voxel_size: float = 0.05,
) -> dict[str, Any]:
    """Energy-style score over voxelized target-support overlap.

    We replace centroid distance with Jaccard distance:

        d_J(A, B) = 1 - |A ∩ B| / |A ∪ B|

        ES_support = mean_i d_J(S_i, G)
                   - 0.5 * mean_{i,j} d_J(S_i, S_j)

    Lower is better.  The fidelity term rewards per-sample GT support overlap;
    the diversity term is retained for compatibility with the energy-score
    decomposition.  Because downstream planning is existential, this helper
    also reports best-sample and union overlap statistics; those are often more
    interpretable than the single scalar score.
    """
    gt = _as_cloud(gt_cloud)
    samples = [_as_cloud(cloud) for cloud in sample_clouds]
    finite_samples = [cloud for cloud in samples if len(cloud) > 0]
    if len(gt) == 0:
        return {
            "support_energy_score": float("nan"),
            "support_energy_fidelity": float("nan"),
            "support_energy_diversity": float("nan"),
            "support_best_jaccard": float("nan"),
            "support_best_gt_recall": float("nan"),
            "support_best_precision": float("nan"),
            "support_best_f1": float("nan"),
            "support_best_intersection_voxels": 0,
            "support_samples_with_overlap": 0,
            "support_union_jaccard": float("nan"),
            "support_union_gt_recall": float("nan"),
            "support_union_precision": float("nan"),
            "support_union_f1": float("nan"),
            "support_union_intersection_voxels": 0,
        }
    all_clouds = [gt] + finite_samples
    origin = np.vstack(all_clouds).min(axis=0)
    gt_set = _voxel_set(gt, voxel_size, origin)
    sample_sets = [_voxel_set(cloud, voxel_size, origin) for cloud in samples]
    n = len(sample_sets)
    if n == 0:
        return {
            "support_energy_score": float("inf"),
            "support_energy_fidelity": float("inf"),
            "support_energy_diversity": 0.0,
            "support_best_jaccard": 0.0,
            "support_best_gt_recall": 0.0,
            "support_best_precision": 0.0,
            "support_best_f1": 0.0,
            "support_best_intersection_voxels": 0,
            "support_samples_with_overlap": 0,
            "support_union_jaccard": 0.0,
            "support_union_gt_recall": 0.0,
            "support_union_precision": 0.0,
            "support_union_f1": 0.0,
            "support_union_intersection_voxels": 0,
        }

    dists_to_gt = np.asarray([1.0 - _jaccard(sample, gt_set) for sample in sample_sets], dtype=np.float64)
    fidelity = float(np.mean(dists_to_gt))

    if n == 1:
        diversity = 0.0
    else:
        pairwise = 0.0
        for a in sample_sets:
            for b in sample_sets:
                pairwise += 1.0 - _jaccard(a, b)
        diversity = float(pairwise / (n * n))
    score = fidelity - 0.5 * diversity

    per_sample = []
    for sample in sample_sets:
        precision, recall, f1, inter = _prf(sample, gt_set)
        per_sample.append(
            {
                "jaccard": _jaccard(sample, gt_set),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "intersection": inter,
            }
        )
    best = max(per_sample, key=lambda r: (r["jaccard"], r["recall"], r["precision"])) if per_sample else None

    union_set: set[tuple[int, int, int]] = set()
    for sample in sample_sets:
        union_set |= sample
    union_precision, union_recall, union_f1, union_inter = _prf(union_set, gt_set)
    union_jaccard = _jaccard(union_set, gt_set)

    return {
        "support_energy_score": score,
        "support_energy_fidelity": fidelity,
        "support_energy_diversity": diversity,
        "support_best_jaccard": float(best["jaccard"]) if best else 0.0,
        "support_best_gt_recall": float(best["recall"]) if best else 0.0,
        "support_best_precision": float(best["precision"]) if best else 0.0,
        "support_best_f1": float(best["f1"]) if best else 0.0,
        "support_best_intersection_voxels": int(best["intersection"]) if best else 0,
        "support_samples_with_overlap": int(sum(1 for row in per_sample if row["intersection"] > 0)),
        "support_union_jaccard": float(union_jaccard),
        "support_union_gt_recall": float(union_recall),
        "support_union_precision": float(union_precision),
        "support_union_f1": float(union_f1),
        "support_union_intersection_voxels": int(union_inter),
    }
