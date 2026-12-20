"""UOD-style belief metrics adapted to sparse 3D package clouds.

The paper-style UOD metric formulation is written for dense 2D/3D heatmaps.
Our benchmark packages expose sparse 3D point clouds in a shared floor frame,
so we implement only the applicable pieces here:

* normalized entropy of the predicted belief distribution,
* normalized cross entropy from GT-object belief to predicted belief,
* nearest-neighbor peak distance, normalized by the voxel-grid diagonal,
* TP/FN/E grid classification.

The 2D region-wise accuracy from UOD is intentionally not implemented here
because it assumes a fixed 640x360 image split, not our 3D search volume.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-10


def _voxel_keys(points: np.ndarray, voxel_size: float, origin: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.int64)
    return np.floor((points - origin) / max(float(voxel_size), 1e-6)).astype(np.int64)


def _counts_to_probs(keys: np.ndarray) -> dict[tuple[int, int, int], float]:
    counts: dict[tuple[int, int, int], float] = defaultdict(float)
    for key in keys:
        counts[(int(key[0]), int(key[1]), int(key[2]))] += 1.0
    total = float(sum(counts.values()))
    if total <= 0:
        return {}
    return {key: value / total for key, value in counts.items()}


def _grid_shape(all_keys: np.ndarray) -> tuple[np.ndarray, float, int]:
    if len(all_keys) == 0:
        return np.ones(3, dtype=np.int64), 1.0, 1
    mins = all_keys.min(axis=0)
    maxs = all_keys.max(axis=0)
    shape = np.maximum(maxs - mins + 1, 1)
    n_bins = int(np.prod(shape))
    diagonal = float(np.linalg.norm(shape.astype(np.float64)))
    return shape, max(diagonal, 1.0), max(n_bins, 1)


def _entropy_norm(probs: dict[tuple[int, int, int], float], n_bins: int) -> float:
    if not probs or n_bins <= 1:
        return float("nan")
    ent = -sum(p * math.log(max(p, EPS)) for p in probs.values() if p > 0)
    return float(ent / math.log(n_bins))


def _cross_entropy_norm(
    gt_probs: dict[tuple[int, int, int], float],
    pred_probs: dict[tuple[int, int, int], float],
    n_bins: int,
) -> float:
    if not gt_probs or n_bins <= 1:
        return float("nan")
    ce = -sum(p * math.log(max(pred_probs.get(key, 0.0), EPS)) for key, p in gt_probs.items() if p > 0)
    return float(ce / math.log(n_bins))


def _peak_keys(probs: dict[tuple[int, int, int], float], n_bins: int) -> np.ndarray:
    if not probs:
        return np.empty((0, 3), dtype=np.float64)
    threshold = 1.4 / max(n_bins, 1)
    peaks = [key for key, value in probs.items() if value > threshold]
    if not peaks:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(peaks, dtype=np.float64)


def _dnn_norm(
    gt_probs: dict[tuple[int, int, int], float],
    pred_probs: dict[tuple[int, int, int], float],
    n_bins: int,
    diagonal: float,
) -> float:
    gt_peaks = _peak_keys(gt_probs, n_bins)
    pred_peaks = _peak_keys(pred_probs, n_bins)
    if len(gt_peaks) == 0 or len(pred_peaks) == 0:
        return float("inf")
    distances, _ = cKDTree(pred_peaks).query(gt_peaks, k=1)
    return float(np.mean(distances) / max(diagonal, 1.0))


def _failure_label(
    gt_probs: dict[tuple[int, int, int], float],
    pred_probs: dict[tuple[int, int, int], float],
    n_bins: int,
) -> str:
    gt_has_peak = len(_peak_keys(gt_probs, n_bins)) > 0
    pred_has_peak = len(_peak_keys(pred_probs, n_bins)) > 0
    if gt_has_peak and pred_has_peak:
        return "TP"
    if gt_has_peak and not pred_has_peak:
        return "FN"
    return "E"


def sparse_3d_belief_metrics(
    gt_cloud: np.ndarray,
    sample_clouds: list[np.ndarray],
    *,
    voxel_size: float,
) -> dict[str, Any]:
    """Compute applicable UOD-style 3D metrics from sparse point clouds."""
    gt_cloud = np.asarray(gt_cloud, dtype=np.float64).reshape(-1, 3)
    pred_clouds = [np.asarray(c, dtype=np.float64).reshape(-1, 3) for c in sample_clouds if len(c) > 0]
    pred_cloud = np.vstack(pred_clouds) if pred_clouds else np.empty((0, 3), dtype=np.float64)

    finite_clouds = [c[np.isfinite(c).all(axis=1)] for c in [gt_cloud, pred_cloud]]
    gt_cloud, pred_cloud = finite_clouds
    if len(gt_cloud) == 0:
        return {
            "uod_entropy_3d": float("nan"),
            "uod_cross_entropy_3d": float("nan"),
            "uod_dnn_3d": float("nan"),
            "uod_failure": "E",
            "uod_gt_peak_voxels": 0,
            "uod_pred_peak_voxels": 0,
            "uod_metric_note": "not_applicable_no_gt_cloud",
        }

    all_points = gt_cloud if len(pred_cloud) == 0 else np.vstack([gt_cloud, pred_cloud])
    origin = all_points.min(axis=0)
    gt_keys = _voxel_keys(gt_cloud, voxel_size, origin)
    pred_keys = _voxel_keys(pred_cloud, voxel_size, origin)
    all_keys = gt_keys if len(pred_keys) == 0 else np.vstack([gt_keys, pred_keys])
    _, diagonal, n_bins = _grid_shape(all_keys)

    gt_probs = _counts_to_probs(gt_keys)
    pred_probs = _counts_to_probs(pred_keys)
    return {
        "uod_entropy_3d": _entropy_norm(pred_probs, n_bins),
        "uod_cross_entropy_3d": _cross_entropy_norm(gt_probs, pred_probs, n_bins),
        "uod_dnn_3d": _dnn_norm(gt_probs, pred_probs, n_bins, diagonal),
        "uod_failure": _failure_label(gt_probs, pred_probs, n_bins),
        "uod_gt_peak_voxels": int(len(_peak_keys(gt_probs, n_bins))),
        "uod_pred_peak_voxels": int(len(_peak_keys(pred_probs, n_bins))),
        "uod_metric_note": "uod_sparse_3d_adaptation_entropy_cross_entropy_dnn_failure;2d_rwa_not_applicable",
    }
