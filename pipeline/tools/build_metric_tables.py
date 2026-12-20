#!/usr/bin/env python3
"""Build paper-facing metric tables for with-object and no-object runs.

The table contract is intentionally stricter than the smoke-package metrics:
all samples remain in the denominator, no-object runs are evaluated against the
same hidden GT target when available, and spatial distributions are smoothed so
empirical probabilities never collapse to exactly 0 or 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics.energy_score import energy_score, support_overlap_energy_score  # noqa: E402
from metrics.geometry import chamfer_distance  # noqa: E402
from metrics.uod_belief import sparse_3d_belief_metrics  # noqa: E402

SEGMENTATION_AREA_THRESHOLD = 0.005


def _load_json(path: Path, fallback: Any = None) -> Any:
    if not path.exists():
        return fallback
    with open(path) as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_ply_xyz(path: Path) -> np.ndarray:
    """Load XYZ from ASCII or binary-little-endian PLY."""
    with open(path, "rb") as f:
        header: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"PLY header ended unexpectedly: {path}")
            text = line.decode("ascii", errors="replace").strip()
            header.append(text)
            if text == "end_header":
                break

        fmt = next((h for h in header if h.startswith("format ")), "")
        vertex_line = next((h for h in header if h.startswith("element vertex ")), None)
        if vertex_line is None:
            raise ValueError(f"PLY has no vertex element: {path}")
        n_vertices = int(vertex_line.split()[2])
        if n_vertices == 0:
            return np.empty((0, 3), dtype=np.float64)

        props: list[tuple[str, str]] = []
        in_vertex = False
        for h in header:
            if h.startswith("element vertex "):
                in_vertex = True
                continue
            if h.startswith("element ") and in_vertex:
                break
            if in_vertex and h.startswith("property "):
                _, typ, name = h.split()[:3]
                props.append((typ, name))

        if len(props) < 3 or [p[1] for p in props[:3]] != ["x", "y", "z"]:
            raise ValueError(f"PLY first three vertex properties must be x/y/z: {path}")

        if "ascii" in fmt:
            rows = []
            for _ in range(n_vertices):
                vals = f.readline().decode("ascii", errors="replace").split()
                rows.append((float(vals[0]), float(vals[1]), float(vals[2])))
            return np.asarray(rows, dtype=np.float64)

        if "binary_little_endian" not in fmt:
            raise ValueError(f"Unsupported PLY format in {path}: {fmt}")

        type_sizes = {"float": 4, "float32": 4, "double": 8, "float64": 8, "uchar": 1, "uint8": 1}
        first_type = props[0][0]
        if first_type not in ("float", "float32"):
            raise ValueError(f"PLY xyz must be float32 for binary reader: {path}")
        stride = sum(type_sizes.get(typ, 4) for typ, _ in props)
        raw = f.read(stride * n_vertices)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_vertices, stride)
        xyz = np.frombuffer(arr[:, :12].tobytes(), dtype="<f4").reshape(n_vertices, 3)
        return xyz.astype(np.float64)


def _stats(values: list[float]) -> dict[str, float]:
    finite = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if len(finite) == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "p90": float("nan")}
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite)),
        "p90": float(np.percentile(finite, 90)),
    }



def _compact_evaluation_aabb(
    detected_clouds: list[np.ndarray], gt_centroid: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Derive compact evaluation AABB at the max-sample-dimension scale, centered on GT.

    The evaluation volume is a cube whose half-side equals the max single-sample
    extent (largest axis of any detected sample's bbox), centered on the GT
    centroid.  This ensures Chamfer measures shape/layout fidelity at the spatial
    scale the model's predictions actually span, rather than at room scale.
    """
    non_empty = [c for c in detected_clouds if len(c) > 0]
    if not non_empty:
        return None
    max_dim = max(float((c.max(axis=0) - c.min(axis=0)).max()) for c in non_empty)
    half = max_dim / 2.0
    aabb_min = gt_centroid - half
    aabb_max = gt_centroid + half
    return aabb_min, aabb_max


def _clip_to_aabb(cloud: np.ndarray, aabb_min: np.ndarray, aabb_max: np.ndarray) -> np.ndarray:
    """Return points that fall within the axis-aligned bounding box."""
    if len(cloud) == 0:
        return cloud
    mask = np.all((cloud >= aabb_min) & (cloud <= aabb_max), axis=1)
    return cloud[mask]


def _review_to_floor(points: np.ndarray) -> np.ndarray:
    """Invert final review-frame rotation: review (x, y, z) -> floor (x, z, -y)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return points
    return np.column_stack([points[:, 0], points[:, 2], -points[:, 1]])


def _maybe_review_to_floor(points: np.ndarray, source: str) -> np.ndarray:
    if source == "benchmark_floor_frame_object":
        return np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return _review_to_floor(points)


def _points_in_polygon_xz(points_xz: np.ndarray, polygon_xz: np.ndarray) -> np.ndarray:
    points_xz = np.asarray(points_xz, dtype=np.float64).reshape(-1, 2)
    polygon_xz = np.asarray(polygon_xz, dtype=np.float64).reshape(-1, 2)
    if len(points_xz) == 0 or len(polygon_xz) < 3:
        return np.zeros(len(points_xz), dtype=bool)
    x = points_xz[:, 0]
    z = points_xz[:, 1]
    inside = np.zeros(len(points_xz), dtype=bool)
    xj, zj = polygon_xz[-1]
    for xi, zi in polygon_xz:
        crosses = ((zi > z) != (zj > z)) & (x < (xj - xi) * (z - zi) / ((zj - zi) + 1e-12) + xi)
        inside ^= crosses
        xj, zj = xi, zi
    return inside


def _points_in_search_volume(points_floor: np.ndarray, polygon_xz: np.ndarray, ceiling_m: float) -> np.ndarray:
    points_floor = np.asarray(points_floor, dtype=np.float64).reshape(-1, 3)
    if len(points_floor) == 0:
        return np.zeros(0, dtype=bool)
    in_y = (points_floor[:, 1] >= -1e-6) & (points_floor[:, 1] <= float(ceiling_m) + 1e-6)
    in_poly = _points_in_polygon_xz(points_floor[:, [0, 2]], polygon_xz)
    return in_y & in_poly


def _aabb_volume(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return float("nan")
    ext = np.maximum(points.max(axis=0) - points.min(axis=0), 0.0)
    return float(np.prod(ext))


def _unique_voxel_count(points: np.ndarray, voxel_size: float, origin: np.ndarray | None = None) -> int:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return 0
    if origin is None:
        origin = points.min(axis=0)
    keys = _voxel_keys(points, voxel_size, origin)
    return int(len({tuple(k) for k in keys}))


def _search_volume_metrics(
    task_dir: Path,
    gt_cloud: np.ndarray,
    gt_source: str,
    sample_clouds: list[np.ndarray],
    voxel_size: float,
) -> dict[str, Any]:
    sv = _load_json(task_dir / "search_volume.json", {}) or {}
    polygon_xz = np.asarray(sv.get("polygon_xz") or [], dtype=np.float64)
    ceiling_m = float(sv.get("ceiling_m") or 0.0)
    belief = sv.get("belief_aabb") or sv.get("aabb") or {}
    search_volume_m3 = float(belief.get("volume_m3") or sv.get("polygon_area_m2", 0.0) * ceiling_m or float("nan"))
    polygon_area_m2 = float(sv.get("polygon_area_m2") or float("nan"))

    gt_floor = _maybe_review_to_floor(gt_cloud, gt_source)
    gt_inside = _points_in_search_volume(gt_floor, polygon_xz, ceiling_m)
    gt_count = int(len(gt_floor))
    gt_inside_count = int(gt_inside.sum())
    gt_containment = gt_inside_count / gt_count if gt_count else float("nan")
    gt_inside_points = gt_floor[gt_inside] if gt_count else np.empty((0, 3), dtype=np.float64)

    pred_review = [c for c in sample_clouds if len(c) > 0]
    pred_floor = _review_to_floor(np.vstack(pred_review)) if pred_review else np.empty((0, 3), dtype=np.float64)
    pred_inside = _points_in_search_volume(pred_floor, polygon_xz, ceiling_m)
    pred_count = int(len(pred_floor))
    pred_inside_count = int(pred_inside.sum())
    pred_inside_fraction = pred_inside_count / pred_count if pred_count else float("nan")

    crop_path = task_dir / "crop.ply"
    observed_leakage = float("nan")
    observed_leakage_note = "crop_ply_missing_or_no_pred_points"
    if pred_count and crop_path.exists():
        crop_floor = _review_to_floor(_load_ply_xyz(crop_path))
        if len(crop_floor) > 0:
            pad = 0.05
            mn = crop_floor.min(axis=0) - pad
            mx = crop_floor.max(axis=0) + pad
            in_crop_aabb = np.all((pred_floor >= mn) & (pred_floor <= mx), axis=1)
            observed_leakage = float(in_crop_aabb.mean())
            observed_leakage_note = "fraction_pred_target_points_inside_observed_crop_aabb_floor_frame"

    gt_voxels = _unique_voxel_count(gt_floor, voxel_size)
    gt_inside_voxels = _unique_voxel_count(gt_inside_points, voxel_size, gt_floor.min(axis=0) if len(gt_floor) else None)
    search_voxels_approx = int(max(round(search_volume_m3 / max(float(voxel_size) ** 3, 1e-12)), 1)) if math.isfinite(search_volume_m3) else 0
    sv_precision = gt_inside_voxels / search_voxels_approx if search_voxels_approx else float("nan")
    sv_recall = gt_inside_voxels / gt_voxels if gt_voxels else float("nan")
    sv_f1 = (
        2.0 * sv_precision * sv_recall / (sv_precision + sv_recall)
        if math.isfinite(sv_precision) and math.isfinite(sv_recall) and (sv_precision + sv_recall) > 0
        else float("nan")
    )

    gt_aabb_volume = _aabb_volume(gt_floor)
    return {
        "search_volume_m3": search_volume_m3,
        "search_volume_polygon_area_m2": polygon_area_m2,
        "search_volume_ceiling_m": ceiling_m,
        "gt_object_aabb_volume_m3": gt_aabb_volume,
        "search_to_gt_aabb_volume_ratio": search_volume_m3 / gt_aabb_volume if gt_aabb_volume and math.isfinite(gt_aabb_volume) and gt_aabb_volume > 0 else float("nan"),
        "gt_search_containment_fraction": gt_containment,
        "gt_search_containment_any": bool(gt_inside_count > 0),
        "gt_search_containment_50": bool(math.isfinite(gt_containment) and gt_containment >= 0.50),
        "gt_search_containment_90": bool(math.isfinite(gt_containment) and gt_containment >= 0.90),
        "gt_search_containment_all": bool(math.isfinite(gt_containment) and gt_containment >= 0.999),
        "search_volume_gt_voxel_precision": sv_precision,
        "search_volume_gt_voxel_recall": sv_recall,
        "search_volume_gt_voxel_f1": sv_f1,
        "search_volume_voxels_approx": search_voxels_approx,
        "gt_object_voxels": gt_voxels,
        "gt_object_voxels_inside_search": gt_inside_voxels,
        "pred_target_points_in_search_fraction": pred_inside_fraction,
        "outside_search_hallucination_fraction": 1.0 - pred_inside_fraction if math.isfinite(pred_inside_fraction) else float("nan"),
        "observed_crop_leakage_fraction": observed_leakage,
        "observed_crop_leakage_note": observed_leakage_note,
    }


def _find_gt_cloud(task_dir: Path, details: dict[str, Any], benchmark_gt_root: Path) -> tuple[Path | None, str]:
    packaged = task_dir / "GT_package" / "GT_target_object_point_cloud.ply"
    if packaged.exists():
        return packaged, "package_gt_target_object"

    image_id = str(details.get("image_id") or "")
    object_id = details.get("object_id")
    if image_id and object_id is not None:
        objects_dir = benchmark_gt_root / image_id / "floor_frame" / "objects"
        matches = sorted(objects_dir.glob(f"{int(object_id):03d}_*.ply"))
        if matches:
            return matches[0], "benchmark_floor_frame_object"

    task_id = str(details.get("task_id") or "")
    if task_id:
        paired_packaged = ROOT / "outputs" / "with_object" / task_id / "GT_package" / "GT_target_object_point_cloud.ply"
        if paired_packaged.exists():
            return paired_packaged, "paired_with_object_package_gt"

    return None, "missing"


def _target_segmentation_samples(
    task_dir: Path,
    regime: str,
    pc_samples: list[dict[str, Any]],
    details: dict[str, Any],
    package_details: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    """Return floor-frame target-object segmentation records for metric evaluation."""
    if regime != "without_object":
        return pc_samples, "point_clouds_manifest_target_segmentations"

    object_index = _load_json(task_dir / "metadata" / "object_index.json", {}) or {}
    target_object = str(details.get("robot_node") or object_index.get("target_object") or "").strip()
    per_object = object_index.get("per_object_outputs", {}) if isinstance(object_index.get("per_object_outputs"), dict) else {}
    records = per_object.get(target_object)
    if isinstance(records, list) and records:
        return [r for r in records if isinstance(r, dict)], f"per_object_outputs:{target_object}"

    # Legacy packages only contain the segmentation for the task that created
    # the shared no-object crop.  Reuse it only when it matches this exact task;
    # otherwise emit an empty row so incomplete shared-crop coverage is visible.
    package_task_id = str(package_details.get("task_id") or "")
    if package_task_id and package_task_id == str(details.get("task_id") or ""):
        return pc_samples, "legacy_point_clouds_manifest_matching_task"

    return [], f"missing_per_object_outputs:{target_object}"


def _mask_clears_detection_threshold(task_dir: Path, rel_path: str | None) -> bool | None:
    if not rel_path:
        return None
    mask_path = task_dir / rel_path
    if not mask_path.exists():
        return None
    try:
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    except (OSError, ValueError):
        return None
    if mask.size == 0:
        return False
    return bool(float(mask.sum()) / float(mask.size) > SEGMENTATION_AREA_THRESHOLD)


def _sample_detected(task_dir: Path, sample: dict[str, Any], cloud: np.ndarray) -> bool:
    manifest_flag = sample.get("target_detected_in_segmentation")
    if isinstance(manifest_flag, bool):
        return manifest_flag
    mask_flag = _mask_clears_detection_threshold(task_dir, sample.get("mask"))
    if mask_flag is not None:
        return mask_flag
    return len(cloud) > 0


def _voxel_keys(points: np.ndarray, voxel_size: float, origin: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.int64)
    return np.floor((points - origin) / voxel_size).astype(np.int64)


def _spatial_kl_bits(
    gt_cloud: np.ndarray,
    sample_clouds: list[np.ndarray],
    voxel_size: float,
    alpha: float,
) -> float:
    pred_clouds = [s for s in sample_clouds if len(s) > 0]
    all_pts = [gt_cloud] + pred_clouds
    origin = np.min(np.vstack(all_pts), axis=0) if all_pts else np.zeros(3, dtype=np.float64)

    gt_keys = _voxel_keys(gt_cloud, voxel_size, origin)
    miss_bin = ("__miss__",)
    bins: set[Any] = {tuple(k) for k in gt_keys}
    bins.add(miss_bin)
    if not bins:
        return float("nan")

    gt_counts = defaultdict(float)
    pred_counts = defaultdict(float)
    for k in gt_keys:
        gt_counts[tuple(k)] += 1.0

    n_samples = max(len(sample_clouds), 1)
    for cloud in sample_clouds:
        if len(cloud) == 0:
            pred_counts[miss_bin] += 1.0 / n_samples
            continue
        keys = _voxel_keys(cloud, voxel_size, origin)
        for k in keys:
            key = tuple(k)
            bins.add(key)
            pred_counts[key] += 1.0 / (n_samples * len(keys))

    ordered = sorted(bins, key=str)
    p_raw = np.asarray([gt_counts[b] for b in ordered], dtype=np.float64) + alpha
    q_raw = np.asarray([pred_counts[b] for b in ordered], dtype=np.float64) + alpha
    p = p_raw / p_raw.sum()
    q = q_raw / q_raw.sum()
    return float(np.sum(p * np.log2(p / q)))




def _evaluate_task(
    task_dir: Path,
    regime: str,
    benchmark_gt_root: Path,
    voxel_size: float,
    spatial_alpha: float,
    task_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    package_details = _load_json(task_dir / "metadata" / "GT_task_benchmark_details.json", {}) or {}
    details = {**package_details, **(task_details or {})}
    pc_meta = _load_json(task_dir / "metadata" / "point_clouds.json", {}) or {}
    samples = pc_meta.get("samples") or []
    gt_path, gt_source = _find_gt_cloud(task_dir, details, benchmark_gt_root)
    task_dir_label = str(task_dir)
    with suppress(ValueError):
        task_dir_label = str(task_dir.resolve().relative_to(ROOT))

    row: dict[str, Any] = {
        "prompt_regime": regime,
        "task_dir": task_dir_label,
        "task_id": details.get("task_id") or pc_meta.get("task_id") or task_dir.name,
        "image_id": details.get("image_id") or task_dir.name,
        "object": details.get("robot_node") or details.get("raw_label") or details.get("mpcat40_name") or "unknown",
        "mpcat40_name": details.get("mpcat40_name") or "",
        "scene_type": details.get("target_room_type") or details.get("target_room_type_raw") or "unknown",
        "observation": details.get("observation") or "",
        "observation_refined": details.get("observation_refined") or "",
        "uod_applicable": (details.get("observation") == "on_image_outside_crop"),
        "n_samples": len(samples),
        "segmentation_cloud_source": "",
        "gt_source": gt_source,
        "gt_points": 0,
        "n_detected": 0,
        "detection_rate": float("nan"),
        "chamfer_mean_m": float("nan"),
        "chamfer_best_m": float("nan"),
        "chamfer_median_m": float("nan"),
        "chamfer_p90_m": float("nan"),
        "energy_score_m": float("nan"),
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
        "spatial_kl_bits": float("nan"),
        "search_volume_m3": float("nan"),
        "search_volume_polygon_area_m2": float("nan"),
        "search_volume_ceiling_m": float("nan"),
        "gt_object_aabb_volume_m3": float("nan"),
        "search_to_gt_aabb_volume_ratio": float("nan"),
        "gt_search_containment_fraction": float("nan"),
        "gt_search_containment_any": False,
        "gt_search_containment_50": False,
        "gt_search_containment_90": False,
        "gt_search_containment_all": False,
        "search_volume_gt_voxel_precision": float("nan"),
        "search_volume_gt_voxel_recall": float("nan"),
        "search_volume_gt_voxel_f1": float("nan"),
        "search_volume_voxels_approx": 0,
        "gt_object_voxels": 0,
        "gt_object_voxels_inside_search": 0,
        "pred_target_points_in_search_fraction": float("nan"),
        "outside_search_hallucination_fraction": float("nan"),
        "observed_crop_leakage_fraction": float("nan"),
        "observed_crop_leakage_note": "",
        "uod_entropy_3d": float("nan"),
        "uod_cross_entropy_3d": float("nan"),
        "uod_dnn_3d": float("nan"),
        "uod_failure": "",
        "uod_gt_peak_voxels": 0,
        "uod_pred_peak_voxels": 0,
        "uod_metric_note": "",
    }
    if gt_path is None:
        return row

    samples, segmentation_cloud_source = _target_segmentation_samples(task_dir, regime, samples, details, package_details)
    row["n_samples"] = len(samples)
    row["segmentation_cloud_source"] = segmentation_cloud_source
    if not samples:
        return row

    gt_cloud = _load_ply_xyz(gt_path)
    row["gt_points"] = len(gt_cloud)

    sample_clouds: list[np.ndarray] = []
    detected_flags: list[bool] = []
    for sample in samples:
        rel = sample.get("segmentation_cloud")
        cloud = np.empty((0, 3), dtype=np.float64)
        if rel:
            path = task_dir / rel
            if path.exists():
                cloud = _load_ply_xyz(path)
        detected = _sample_detected(task_dir, sample, cloud)
        if not detected:
            cloud = np.empty((0, 3), dtype=np.float64)
        sample_clouds.append(cloud)
        detected_flags.append(detected)

    n_detected = sum(detected_flags)
    row["n_detected"] = n_detected
    row["detection_rate"] = n_detected / len(sample_clouds) if sample_clouds else float("nan")

    gt_centroid = np.mean(gt_cloud, axis=0)

    # Compact evaluation AABB: cube at max-sample-dimension scale, centered on GT
    detected_clouds = [c for c, d in zip(sample_clouds, detected_flags, strict=True) if d]
    eval_aabb = _compact_evaluation_aabb(detected_clouds, gt_centroid)

    if eval_aabb is not None:
        aabb_min, aabb_max = eval_aabb
        gt_clipped = _clip_to_aabb(gt_cloud, aabb_min, aabb_max)
        sample_clouds_clipped = [_clip_to_aabb(c, aabb_min, aabb_max) for c in sample_clouds]
    else:
        gt_clipped = gt_cloud
        sample_clouds_clipped = sample_clouds

    # Chamfer: average over detected samples only, within compact evaluation volume
    chamfers_detected: list[float] = []
    detected_centroids: list[np.ndarray] = []
    for cloud_clipped, cloud_raw, detected in zip(sample_clouds_clipped, sample_clouds, detected_flags, strict=True):
        if not detected:
            continue
        if len(cloud_clipped) == 0 or len(gt_clipped) == 0:
            continue
        cd = chamfer_distance(cloud_clipped, gt_clipped).chamfer
        chamfers_detected.append(cd)
        centroid = np.mean(cloud_raw, axis=0)
        detected_centroids.append(centroid)

    if chamfers_detected:
        chamfer_stats = _stats(chamfers_detected)
        row["chamfer_mean_m"] = chamfer_stats["mean"]
        row["chamfer_best_m"] = float(np.min(chamfers_detected))
        row["chamfer_median_m"] = chamfer_stats["median"]
        row["chamfer_p90_m"] = chamfer_stats["p90"]

    # Energy score: proper scoring rule over detected centroids only
    if detected_centroids:
        row["energy_score_m"] = float(energy_score(np.asarray(detected_centroids), gt_centroid))

    # Support energy: planner-facing overlap metric over all target samples,
    # including missed/empty samples. This treats target-support overlap as the
    # useful event instead of requiring a whole-object centroid within a radius.
    row.update(support_overlap_energy_score(sample_clouds, gt_cloud, voxel_size))

    row["spatial_kl_bits"] = _spatial_kl_bits(gt_cloud, sample_clouds, voxel_size, spatial_alpha)
    row.update(_search_volume_metrics(task_dir, gt_cloud, gt_source, sample_clouds, voxel_size))
    if row["uod_applicable"]:
        row.update(sparse_3d_belief_metrics(gt_cloud, sample_clouds, voxel_size=voxel_size))
    else:
        row["uod_metric_note"] = "not_applicable_target_already_observed_or_partially_observed"
    return row


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(row["prompt_regime"], row["object"], row["scene_type"])].append(row)

    out: list[dict[str, Any]] = []
    for (regime, obj, scene), group in sorted(buckets.items()):
        total_samples = sum(int(r["n_samples"]) for r in group)
        total_detected = sum(int(r["n_detected"]) for r in group)
        uod_group = [r for r in group if r.get("uod_applicable")]
        out.append(
            {
                "prompt_regime": regime,
                "object": obj,
                "scene_type": scene,
                "n_tasks": len(group),
                "n_uod_applicable_tasks": len(uod_group),
                "n_samples": total_samples,
                "n_detected": total_detected,
                "detection_rate": total_detected / total_samples if total_samples else float("nan"),
                "chamfer_mean_m": _mean(group, "chamfer_mean_m"),
                "chamfer_best_m": _mean(group, "chamfer_best_m"),
                "chamfer_median_m": _mean(group, "chamfer_median_m"),
                "chamfer_p90_m": _mean(group, "chamfer_p90_m"),
                "energy_score_m": _mean(group, "energy_score_m"),
                "support_energy_score": _mean(group, "support_energy_score"),
                "support_energy_fidelity": _mean(group, "support_energy_fidelity"),
                "support_energy_diversity": _mean(group, "support_energy_diversity"),
                "support_best_jaccard": _mean(group, "support_best_jaccard"),
                "support_best_gt_recall": _mean(group, "support_best_gt_recall"),
                "support_best_precision": _mean(group, "support_best_precision"),
                "support_best_f1": _mean(group, "support_best_f1"),
                "support_any_overlap_rate": sum(1 for r in group if int(r.get("support_samples_with_overlap") or 0) > 0) / len(group) if group else float("nan"),
                "support_union_jaccard": _mean(group, "support_union_jaccard"),
                "support_union_gt_recall": _mean(group, "support_union_gt_recall"),
                "support_union_precision": _mean(group, "support_union_precision"),
                "support_union_f1": _mean(group, "support_union_f1"),
                "spatial_kl_bits": _mean(group, "spatial_kl_bits"),
                "search_volume_m3": _mean(group, "search_volume_m3"),
                "search_to_gt_aabb_volume_ratio": _mean(group, "search_to_gt_aabb_volume_ratio"),
                "gt_search_containment_fraction": _mean(group, "gt_search_containment_fraction"),
                "gt_search_containment_90_rate": sum(1 for r in group if r.get("gt_search_containment_90")) / len(group) if group else float("nan"),
                "search_volume_gt_voxel_precision": _mean(group, "search_volume_gt_voxel_precision"),
                "search_volume_gt_voxel_recall": _mean(group, "search_volume_gt_voxel_recall"),
                "search_volume_gt_voxel_f1": _mean(group, "search_volume_gt_voxel_f1"),
                "outside_search_hallucination_fraction": _mean(group, "outside_search_hallucination_fraction"),
                "observed_crop_leakage_fraction": _mean(group, "observed_crop_leakage_fraction"),
                "uod_entropy_3d": _mean(uod_group, "uod_entropy_3d"),
                "uod_cross_entropy_3d": _mean(uod_group, "uod_cross_entropy_3d"),
                "uod_dnn_3d": _mean(uod_group, "uod_dnn_3d"),
                "uod_fn_rate": sum(1 for r in uod_group if r.get("uod_failure") == "FN") / len(uod_group) if uod_group else float("nan"),
                "uod_tp_rate": sum(1 for r in uod_group if r.get("uod_failure") == "TP") / len(uod_group) if uod_group else float("nan"),
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "NA"
        return f"{value:.4f}"
    return str(value)


def _write_markdown(path: Path, rows: list[dict[str, Any]], aggregate_rows: list[dict[str, Any]]) -> None:
    cols = [
        "prompt_regime",
        "object",
        "scene_type",
        "n_tasks",
        "n_uod_applicable_tasks",
        "n_samples",
        "n_detected",
        "detection_rate",
        "chamfer_mean_m",
        "chamfer_best_m",
        "energy_score_m",
        "support_energy_score",
        "support_best_jaccard",
        "support_best_gt_recall",
        "support_any_overlap_rate",
        "support_union_jaccard",
        "support_union_gt_recall",
        "gt_search_containment_fraction",
        "gt_search_containment_90_rate",
        "search_volume_gt_voxel_precision",
        "search_volume_gt_voxel_recall",
        "search_volume_gt_voxel_f1",
        "outside_search_hallucination_fraction",
        "observed_crop_leakage_fraction",
        "uod_entropy_3d",
        "uod_cross_entropy_3d",
        "uod_dnn_3d",
        "uod_fn_rate",
        "uod_tp_rate",
    ]
    lines = [
        "# Metric Tables",
        "",
        "Detection rate: empirical frequency of target-object detection over all samples.",
        "Chamfer distance: mean bidirectional NN distance between GT and sample clouds, clipped to a compact GT-centered AABB whose scale is set by the largest detected sample extent. Computed only over detected samples.",
        "Search-volume metrics: GT containment, volume efficiency, voxel precision/recall/F1, outside-volume hallucination, and observed-crop leakage.",
        "Energy score: proper scoring rule over detected-sample centroids vs GT centroid. Lower is better.",
        "Support energy score: energy-style score using 5cm voxel Jaccard distance between sample target support and GT target support. Lower is better; best/union support overlap columns are planner-facing existential summaries.",
        "Spatial KL is retained for compatibility but is no longer the primary belief metric.",
        "UOD-style 3D metrics: computed only for unobserved targets (`observation == on_image_outside_crop`). Targets partially/already in the observed crop are excluded from UOD aggregates because the unobserved-object question no longer applies.",
        "",
        "## Object x Scene x Regime",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in aggregate_rows:
        lines.append("| " + " | ".join(_fmt(row.get(c, "")) for c in cols) + " |")
    lines.extend(["", "## Task Rows", "", f"Task rows: {len(rows)}"])
    path.write_text("\n".join(lines) + "\n")


def _task_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if (p / "metadata" / "point_clouds.json").exists())


def _manifest_rows(
    task_manifest: Path,
    with_object_root: Path,
    without_object_root: Path,
    benchmark_gt_root: Path,
    voxel_size: float,
    spatial_alpha: float,
    prompt_regimes: list[str],
) -> list[dict[str, Any]]:
    tasks = _load_jsonl(task_manifest)
    rows: list[dict[str, Any]] = []
    if "with_object" in prompt_regimes:
        for task in tasks:
            rows.append(
                _evaluate_task(
                    with_object_root / str(task["task_id"]),
                    "with_object",
                    benchmark_gt_root,
                    voxel_size,
                    spatial_alpha,
                    task,
                )
            )
    if "without_object" in prompt_regimes:
        for task in tasks:
            rows.append(
                _evaluate_task(
                    without_object_root / str(task["image_id"]),
                    "without_object",
                    benchmark_gt_root,
                    voxel_size,
                    spatial_alpha,
                    task,
                )
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build object x scene metric tables for benchmark outputs.")
    parser.add_argument("--with-object-root", type=Path, default=Path("outputs/with_object"))
    parser.add_argument("--without-object-root", type=Path, default=Path("outputs/without_object"))
    parser.add_argument("--benchmark-gt-root", type=Path, default=Path("benchmark/data/gt_package"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/metric_tables"))
    parser.add_argument(
        "--task-manifest",
        type=Path,
        default=None,
        help="Optional JSONL manifest. When set, emit one with/no-object row for every task in this file.",
    )
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--spatial-alpha", type=float, default=1e-3)
    parser.add_argument(
        "--prompt-regimes",
        default="with_object,without_object",
        help="Comma-separated list: with_object,without_object",
    )
    args = parser.parse_args()
    prompt_regimes = [r.strip() for r in str(args.prompt_regimes).split(",") if r.strip()]
    unknown = set(prompt_regimes) - {"with_object", "without_object"}
    if unknown:
        raise SystemExit(f"Unsupported prompt regimes: {sorted(unknown)}")
    if not prompt_regimes:
        raise SystemExit("At least one prompt regime is required")

    if args.task_manifest is not None:
        rows = _manifest_rows(
            args.task_manifest,
            args.with_object_root,
            args.without_object_root,
            args.benchmark_gt_root,
            args.voxel_size,
            args.spatial_alpha,
            prompt_regimes,
        )
    else:
        rows = []
        for regime, root in (("with_object", args.with_object_root), ("without_object", args.without_object_root)):
            if regime not in prompt_regimes:
                continue
            for task_dir in _task_dirs(root):
                rows.append(_evaluate_task(task_dir, regime, args.benchmark_gt_root, args.voxel_size, args.spatial_alpha))

    aggregate_rows = _aggregate(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "task_metrics.csv", rows)
    _write_csv(args.out_dir / "object_scene_metrics.csv", aggregate_rows)
    _write_markdown(args.out_dir / "metric_tables.md", rows, aggregate_rows)

    summary = {
        "n_task_rows": len(rows),
        "n_object_scene_rows": len(aggregate_rows),
        "n_empty_task_rows": sum(1 for row in rows if int(row.get("n_samples") or 0) == 0),
        "with_object_root": str(args.with_object_root),
        "without_object_root": str(args.without_object_root),
        "task_manifest": str(args.task_manifest) if args.task_manifest is not None else None,
        "prompt_regimes": prompt_regimes,
        "voxel_size_m": args.voxel_size,
        "spatial_alpha": args.spatial_alpha,
        "outputs": {
            "task_metrics_csv": str(args.out_dir / "task_metrics.csv"),
            "object_scene_metrics_csv": str(args.out_dir / "object_scene_metrics.csv"),
            "markdown": str(args.out_dir / "metric_tables.md"),
        },
    }
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
