"""3D geometric evaluation metrics for outpainted point clouds.

Four metrics comparing predicted sample clouds against a GT object cloud:

1. **Chamfer Distance** (per-sample, then aggregated) — bidirectional mean
   nearest-neighbor distance (L2) measuring shape fidelity and completeness.

2. **Voxel Occupancy P/R/F1** (per-sample + ensemble union) — set-theoretic
   precision, recall, F1 on discretised occupancy grids.

3. **Volumetric Energy Score** (proper scoring rule) — extends the centroid
   energy score to voxel symmetric-difference, rewarding calibrated spread.

4. **Coverage Curve** — fraction of GT voxels covered as samples accumulate.

All functions are pure numpy/scipy — no pipeline dependencies.

Voxelisation uses ``np.floor`` throughout so that each voxel spans the
half-open interval ``[k * v, (k+1) * v)`` — correct for negative coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

# ── Result containers ────────────────────────────────────────────────

@dataclass
class ChamferResult:
    """Per-sample Chamfer distance result."""
    forward: float    # pred -> GT mean NN distance  (accuracy)
    backward: float   # GT -> pred mean NN distance  (completeness)
    chamfer: float    # (forward + backward) / 2

@dataclass
class AggregatedChamfer:
    """Statistics over per-sample Chamfer distances."""
    per_sample_chamfer: dict[str, float]   # mean, median, std, p90
    per_sample_forward: dict[str, float]
    per_sample_backward: dict[str, float]

@dataclass
class VoxelResult:
    """Voxel occupancy precision / recall / F1."""
    precision: float
    recall: float
    f1: float
    n_pred: int
    n_gt: int
    n_intersection: int

@dataclass
class VoxelAggregated:
    """Per-sample + ensemble voxel metrics."""
    voxel_size_m: float
    per_sample: dict[str, dict[str, float]]  # {precision: {mean,std,...}, ...}
    ensemble_union: VoxelResult

@dataclass
class EnergyScoreResult:
    """Volumetric energy score decomposition."""
    es_value: float        # fidelity - 0.5 * sharpness
    fidelity_term: float   # mean |V_i symmetric_diff V_gt|
    sharpness_term: float  # mean |V_i symmetric_diff V_j| (pairwise)

@dataclass
class CoverageResult:
    """Coverage curve statistics."""
    final_coverage: float       # coverage(N)
    auc_normalized: float       # area under curve / N
    samples_to_50pct: int | None  # first k where coverage >= 0.5
    curve: list[float]          # coverage(1), ..., coverage(N)


# ── Helpers ──────────────────────────────────────────────────────────

def _voxelise_indices(points: np.ndarray, voxel_size: float,
                      origin: np.ndarray) -> np.ndarray:
    """Return (M, 3) int64 unique voxel indices for *points*.

    Uses ``np.floor`` so each voxel spans ``[k*v, (k+1)*v)``.
    """
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.int64)
    indices = np.floor((points - origin) / voxel_size).astype(np.int64)
    return np.unique(indices, axis=0)


def _indices_to_set(indices: np.ndarray) -> set:
    """Convert (M, 3) int64 array to a frozenset of tuples for fast set ops."""
    return set(map(tuple, indices))


def _subsample(points: np.ndarray, max_pts: int,
               rng: np.random.RandomState) -> np.ndarray:
    if len(points) <= max_pts:
        return points
    idx = rng.choice(len(points), size=max_pts, replace=False)
    return points[idx]


def _aggregate_stats(values: np.ndarray) -> dict[str, float]:
    if len(values) == 0:
        return {"mean": float("nan"), "median": float("nan"),
                "std": float("nan"), "p90": float("nan")}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "p90": float(np.percentile(values, 90)),
    }


def _prf(n_pred: int, n_gt: int, n_inter: int) -> tuple:
    """Precision, recall, F1 from set counts."""
    p = n_inter / n_pred if n_pred > 0 else 0.0
    r = n_inter / n_gt if n_gt > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ── Pre-computation ─────────────────────────────────────────────────

def _precompute_voxel_sets(
    sample_clouds: list[np.ndarray],
    gt_cloud: np.ndarray,
    voxel_size: float,
) -> tuple:
    """Voxelise everything once with a shared origin.

    Returns (sample_sets, gt_set, origin) where each set contains
    ``tuple(i, j, k)`` voxel indices.
    """
    all_pts = [gt_cloud] + [s for s in sample_clouds if len(s) > 0]
    origin = np.min(np.concatenate(all_pts), axis=0)

    gt_set = _indices_to_set(_voxelise_indices(gt_cloud, voxel_size, origin))
    sample_sets: list[set] = []
    for s in sample_clouds:
        if len(s) > 0:
            sample_sets.append(
                _indices_to_set(_voxelise_indices(s, voxel_size, origin))
            )
        else:
            sample_sets.append(set())

    return sample_sets, gt_set, origin


# ── Metric 1: Chamfer Distance ──────────────────────────────────────

def chamfer_distance(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
    subsample: int = 50_000,
) -> ChamferResult:
    """Bidirectional mean L2 nearest-neighbor distance.

    Args:
        pred_points: (N, 3) predicted points.
        gt_points:   (M, 3) ground-truth points.
        subsample:   max points per cloud before query (for speed).

    Returns:
        ChamferResult with forward, backward, chamfer in metres.
    """
    if len(pred_points) == 0 or len(gt_points) == 0:
        return ChamferResult(float("inf"), float("inf"), float("inf"))

    rng = np.random.RandomState(0)
    pred = _subsample(np.asarray(pred_points, dtype=np.float64), subsample, rng)
    gt = _subsample(np.asarray(gt_points, dtype=np.float64), subsample, rng)

    tree_gt = cKDTree(gt)
    tree_pred = cKDTree(pred)

    fwd, _ = tree_gt.query(pred)    # pred -> GT
    bwd, _ = tree_pred.query(gt)    # GT -> pred

    forward = float(np.mean(fwd))
    backward = float(np.mean(bwd))
    return ChamferResult(forward, backward, (forward + backward) / 2)


# ── Metric 2: Voxel Occupancy P/R/F1 ────────────────────────────────

def _voxel_prf_from_sets(pred_set: set, gt_set: set) -> VoxelResult:
    n_pred = len(pred_set)
    n_gt = len(gt_set)
    n_inter = len(pred_set & gt_set)
    p, r, f = _prf(n_pred, n_gt, n_inter)
    return VoxelResult(p, r, f, n_pred, n_gt, n_inter)


def _voxel_metrics_from_sets(
    sample_sets: list[set],
    gt_set: set,
    voxel_size: float,
) -> VoxelAggregated:
    """Per-sample + ensemble-union voxel P/R/F1 from pre-computed sets."""
    if len(gt_set) == 0:
        empty_stats = {"mean": float("nan"), "median": float("nan"),
                       "std": float("nan"), "p90": float("nan")}
        return VoxelAggregated(
            voxel_size_m=voxel_size,
            per_sample={"precision": empty_stats, "recall": empty_stats,
                        "f1": empty_stats},
            ensemble_union=VoxelResult(0, 0, 0, 0, 0, 0),
        )

    per_sample = [_voxel_prf_from_sets(s, gt_set) for s in sample_sets]
    ps = np.array([r.precision for r in per_sample])
    rs = np.array([r.recall for r in per_sample])
    f1s = np.array([r.f1 for r in per_sample])

    union_set: set = set()
    for s in sample_sets:
        union_set |= s
    n_union = len(union_set)
    n_gt = len(gt_set)
    n_inter = len(union_set & gt_set)
    e_p, e_r, e_f = _prf(n_union, n_gt, n_inter)

    return VoxelAggregated(
        voxel_size_m=voxel_size,
        per_sample={
            "precision": _aggregate_stats(ps),
            "recall": _aggregate_stats(rs),
            "f1": _aggregate_stats(f1s),
        },
        ensemble_union=VoxelResult(e_p, e_r, e_f, n_union, n_gt, n_inter),
    )


# ── Metric 3: Volumetric Energy Score ───────────────────────────────

def _energy_score_from_sets(
    sample_sets: list[set],
    gt_set: set,
) -> EnergyScoreResult:
    """Proper scoring rule on pre-computed voxel occupancy sets.

    ES = (1/N) sum_i |V_i ^ V_gt| - (1/2N^2) sum_{i,j} |V_i ^ V_j|

    Lower is better.
    """
    n = len(sample_sets)
    if n == 0:
        return EnergyScoreResult(float("inf"), float("inf"), 0.0)

    fidelity = sum(len(s ^ gt_set) for s in sample_sets) / n

    if n == 1:
        sharpness = 0.0
    else:
        pw_sum = 0
        for i in range(n):
            for j in range(i + 1, n):
                pw_sum += len(sample_sets[i] ^ sample_sets[j])
        sharpness = (2.0 * pw_sum) / (n * n)

    es = fidelity - 0.5 * sharpness
    return EnergyScoreResult(es, fidelity, sharpness)


# ── Metric 4: Coverage Curve ─────────────────────────────────────────

def _coverage_from_sets(
    sample_sets: list[set],
    gt_set: set,
) -> CoverageResult:
    """Fraction of GT voxels covered as samples accumulate."""
    n_gt = len(gt_set)
    if n_gt == 0 or len(sample_sets) == 0:
        return CoverageResult(0.0, 0.0, None, [])

    covered: set = set()
    curve: list[float] = []
    samples_to_50 = None

    for k, s in enumerate(sample_sets):
        covered |= s
        cov = len(covered & gt_set) / n_gt
        curve.append(cov)
        if samples_to_50 is None and cov >= 0.5:
            samples_to_50 = k + 1

    final = curve[-1] if curve else 0.0
    auc = float(np.mean(curve)) if curve else 0.0

    return CoverageResult(
        final_coverage=final,
        auc_normalized=auc,
        samples_to_50pct=samples_to_50,
        curve=curve,
    )


# ── Convenience: run all metrics ─────────────────────────────────────

def evaluate_all(
    sample_clouds: list[np.ndarray],
    gt_cloud: np.ndarray,
    voxel_size: float = 0.05,
    chamfer_subsample: int = 50_000,
) -> dict:
    """Run all four metrics and return a JSON-serialisable dict.

    Voxelisation is done once and shared across the three voxel-based
    metrics (P/R/F1, energy score, coverage).
    """
    if len(gt_cloud) == 0 or len(sample_clouds) == 0:
        return _empty_result(voxel_size)

    # Chamfer (operates on raw points, no voxelisation)
    cd_results = [chamfer_distance(s, gt_cloud, chamfer_subsample)
                  for s in sample_clouds]
    fwds = np.array([r.forward for r in cd_results])
    bwds = np.array([r.backward for r in cd_results])
    cds = np.array([r.chamfer for r in cd_results])
    cd_agg = AggregatedChamfer(
        per_sample_chamfer=_aggregate_stats(cds),
        per_sample_forward=_aggregate_stats(fwds),
        per_sample_backward=_aggregate_stats(bwds),
    )

    # Pre-compute voxel sets once for the three voxel-based metrics
    sample_sets, gt_set, _ = _precompute_voxel_sets(
        sample_clouds, gt_cloud, voxel_size,
    )

    vox = _voxel_metrics_from_sets(sample_sets, gt_set, voxel_size)
    es = _energy_score_from_sets(sample_sets, gt_set)
    cov = _coverage_from_sets(sample_sets, gt_set)

    eu = vox.ensemble_union
    return {
        "chamfer": {
            "per_sample_chamfer": cd_agg.per_sample_chamfer,
            "per_sample_forward": cd_agg.per_sample_forward,
            "per_sample_backward": cd_agg.per_sample_backward,
        },
        "voxel_occupancy": {
            "voxel_size_m": vox.voxel_size_m,
            "per_sample": vox.per_sample,
            "ensemble_union": {
                "precision": eu.precision,
                "recall": eu.recall,
                "f1": eu.f1,
                "n_pred": eu.n_pred,
                "n_gt": eu.n_gt,
                "n_intersection": eu.n_intersection,
            },
        },
        "volumetric_energy_score": {
            "es_value": es.es_value,
            "fidelity_term": es.fidelity_term,
            "sharpness_term": es.sharpness_term,
        },
        "coverage": {
            "final_coverage": cov.final_coverage,
            "auc_normalized": cov.auc_normalized,
            "samples_to_50pct": cov.samples_to_50pct,
            "curve": cov.curve,
        },
    }


def _empty_result(voxel_size: float) -> dict:
    nan_stats = {"mean": float("nan"), "median": float("nan"),
                 "std": float("nan"), "p90": float("nan")}
    return {
        "chamfer": {
            "per_sample_chamfer": nan_stats,
            "per_sample_forward": nan_stats,
            "per_sample_backward": nan_stats,
        },
        "voxel_occupancy": {
            "voxel_size_m": voxel_size,
            "per_sample": {"precision": nan_stats, "recall": nan_stats,
                           "f1": nan_stats},
            "ensemble_union": {"precision": 0, "recall": 0, "f1": 0,
                               "n_pred": 0, "n_gt": 0, "n_intersection": 0},
        },
        "volumetric_energy_score": {
            "es_value": float("inf"),
            "fidelity_term": float("inf"),
            "sharpness_term": 0.0,
        },
        "coverage": {
            "final_coverage": 0.0,
            "auc_normalized": 0.0,
            "samples_to_50pct": None,
            "curve": [],
        },
    }
