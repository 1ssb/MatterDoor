#!/usr/bin/env python3
"""Build planner-frame sidecars by calibrating DepthPro clouds to room geometry.

This is intentionally a one-package production path first. It uses non-target
Matterport/GT room geometry as a calibration witness, then applies one bounded
camera-depth affine correction to dense estimated evidence:

    z_aligned = scale * z_depthpro + offset

The planner sidecar is still built from DepthPro/sample/segmentation evidence;
GT room geometry is written only as diagnostics/calibration metadata and is not
used as target evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from regenerate_mesh_oriented_gt_from_sources import load_json, read_xyz_ply, save_json
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]


def log(args: argparse.Namespace, message: str, *, always: bool = False) -> None:
    if always or not getattr(args, "quiet", False):
        print(message, flush=True)


def review_to_floor_frame(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    out = np.empty_like(points, dtype=np.float32)
    out[:, 0] = points[:, 0]
    out[:, 1] = points[:, 2]
    out[:, 2] = -points[:, 1]
    return out


def floor_to_review_frame(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    out = np.empty_like(points, dtype=np.float32)
    out[:, 0] = points[:, 0]
    out[:, 1] = -points[:, 2]
    out[:, 2] = points[:, 1]
    return out


def camera_to_floor(points: np.ndarray, T_floor_from_camera: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    homog = np.column_stack([points.astype(np.float64), np.ones(len(points), dtype=np.float64)])
    return (T_floor_from_camera @ homog.T).T[:, :3].astype(np.float32)


def floor_to_camera(points: np.ndarray, T_floor_from_camera: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    T_camera_from_floor = np.linalg.inv(T_floor_from_camera)
    homog = np.column_stack([points.astype(np.float64), np.ones(len(points), dtype=np.float64)])
    return (T_camera_from_floor @ homog.T).T[:, :3].astype(np.float32)


def write_xyz_ply_atomic(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", suffix=".ply", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(pts)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("end_header\n")
            for x, y, z in pts:
                f.write(f"{float(x):.6f} {float(y):.6f} {float(z):.6f}\n")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def np_from_ply(path: Path) -> np.ndarray:
    points = read_xyz_ply(path)
    if not points:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(pts) == 0:
        return pts
    voxel = max(float(voxel_size), 1e-4)
    keys = np.floor(pts / voxel).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    counts = np.bincount(inverse).astype(np.float64)
    np.add.at(sums, inverse, pts.astype(np.float64))
    return (sums / counts[:, None]).astype(np.float32)


def stable_subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if max_points <= 0 or len(pts) <= max_points:
        return pts
    step = int(math.ceil(len(pts) / max_points))
    return pts[::step][:max_points]


def finite_positive_z(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    keep = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.1) & (pts[:, 2] < 80.0)
    return pts[keep]


def bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return None
    return pts.min(axis=0), pts.max(axis=0)


def inside_aabb(points: np.ndarray, box: tuple[np.ndarray, np.ndarray] | None, margin_m: float) -> np.ndarray:
    if box is None or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    lo, hi = box
    margin = float(margin_m)
    return np.all((points >= (lo - margin)) & (points <= (hi + margin)), axis=1)


def nearest_summary(query: np.ndarray, support: np.ndarray, *, workers: int) -> dict[str, Any]:
    if len(query) == 0 or len(support) == 0:
        return {"count": int(len(query)), "nearest_mean_m": None, "nearest_median_m": None, "nearest_p95_m": None, "nearest_max_m": None}
    distances, _ = cKDTree(support).query(query, k=1, workers=workers)
    return {
        "count": int(len(query)),
        "nearest_mean_m": float(np.mean(distances)),
        "nearest_median_m": float(np.median(distances)),
        "nearest_p95_m": float(np.percentile(distances, 95)),
        "nearest_max_m": float(np.max(distances)),
        "fraction_within_0p25m": float(np.mean(distances <= 0.25)),
        "fraction_within_0p50m": float(np.mean(distances <= 0.50)),
        "fraction_within_1m": float(np.mean(distances <= 1.0)),
    }


def matrix_translation(matrix: Any) -> np.ndarray | None:
    if not isinstance(matrix, list) or len(matrix) < 3:
        return None
    try:
        return np.asarray([float(matrix[0][3]), float(matrix[1][3]), float(matrix[2][3])], dtype=np.float32)
    except (IndexError, TypeError, ValueError):
        return None


def floor_frame_delta(planner_dir: Path) -> np.ndarray:
    package = load_json(planner_dir / "metrics" / "package.json")
    transforms = package.get("transforms") if isinstance(package.get("transforms"), dict) else {}
    current = matrix_translation(transforms.get("T_floor_from_camera"))
    original = matrix_translation(transforms.get("T_floor_from_camera_original"))
    if original is None:
        original = current
    if current is None or original is None:
        return np.zeros(3, dtype=np.float32)
    return (current - original).astype(np.float32)


def locate_planner_dir(package_dir: Path, intermediate_root: Path) -> Path | None:
    task_id = package_dir.name
    root = intermediate_root / "planner_packages" / "with_object"
    candidates = [root / task_id, root / f"{task_id}_e2e"]
    crop_id = str(load_json(package_dir / "metadata" / "final_package_index.json").get("crop_full_id") or "")
    if crop_id:
        candidates.extend(sorted(root.glob(f"{crop_id}*")))
    for candidate in candidates:
        if (candidate / "model_space" / "samples").is_dir():
            return candidate
    return None


def target_metadata(package_dir: Path) -> dict[str, Any]:
    doc = load_json(package_dir / "GT_package" / "GT_target_object_metadata.json")
    target = doc.get("target_object") if isinstance(doc.get("target_object"), dict) else {}
    return target if isinstance(target, dict) else {}


def room_source_files(package_dir: Path, planner_dir: Path, args: argparse.Namespace) -> tuple[list[Path], dict[str, Any]]:
    target = target_metadata(package_dir)
    target_id = target.get("object_id")
    target_class = str(target.get("mpcat40_name") or "").lower()
    source_dir = planner_dir / "model_space" / "gt" / "objects_floor"
    files = sorted(source_dir.glob("*.ply")) if source_dir.is_dir() else []
    kept: list[Path] = []
    excluded: list[str] = []
    for path in files:
        stem = path.stem
        object_id = stem.split("_", 1)[0]
        label = stem.split("_", 1)[1].lower() if "_" in stem else ""
        is_target_id = target_id is not None and object_id == str(target_id)
        is_target_class = bool(args.exclude_target_class and target_class and label == target_class)
        if is_target_id or is_target_class:
            excluded.append(path.name)
            continue
        kept.append(path)
    return kept, {
        "source_dir": str(source_dir),
        "n_source_files": int(len(files)),
        "n_kept_non_target_files": int(len(kept)),
        "n_excluded_target_files": int(len(excluded)),
        "excluded_target_files": excluded[:25],
        "target_object_id": target_id,
        "target_class": target_class,
        "exclude_target_class": bool(args.exclude_target_class),
    }


def load_room_support(package_dir: Path, planner_dir: Path, args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    files, meta = room_source_files(package_dir, planner_dir, args)
    delta = floor_frame_delta(planner_dir)
    clouds: list[np.ndarray] = []
    for path in files:
        pts = np_from_ply(path)
        if len(pts) > 0:
            clouds.append(pts + delta[None, :])
    if not clouds:
        meta.update({"status": "empty_room_support", "floor_frame_delta_xyz": delta.tolist(), "n_points_raw": 0, "n_points_voxel": 0})
        return np.zeros((0, 3), dtype=np.float32), meta
    room = np.concatenate(clouds, axis=0).astype(np.float32)
    raw_n = int(len(room))
    room = room[np.isfinite(room).all(axis=1)]
    if args.room_support_voxel_size_m > 0:
        room = voxel_downsample(room, args.room_support_voxel_size_m)
    room = stable_subsample(room, args.max_room_support_points)
    meta.update(
        {
            "status": "ok",
            "floor_frame_delta_xyz": delta.tolist(),
            "n_points_raw": raw_n,
            "n_points_voxel": int(len(room)),
            "room_support_voxel_size_m": float(args.room_support_voxel_size_m),
            "max_room_support_points": int(args.max_room_support_points),
        }
    )
    return room.astype(np.float32), meta


def load_sample_records(package_dir: Path, max_samples: int) -> list[dict[str, Any]]:
    doc = load_json(package_dir / "metadata" / "sample_point_clouds.json")
    rows = doc.get("samples") if isinstance(doc.get("samples"), list) else []
    records = [row for row in rows if isinstance(row, dict)]
    records.sort(key=lambda row: int(row.get("index", 0)))
    if max_samples > 0:
        records = records[:max_samples]
    return records


def sample_floor_offset(record: dict[str, Any]) -> float:
    cleanup = record.get("handoff_floor_cleanup") if isinstance(record.get("handoff_floor_cleanup"), dict) else {}
    try:
        return float(cleanup.get("floor_y_offset_m") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def apply_depth_affine_camera(points_camera: np.ndarray, scale: float, offset: float) -> np.ndarray:
    pts = finite_positive_z(points_camera)
    if len(pts) == 0:
        return pts
    z = pts[:, 2].astype(np.float32)
    z_aligned = scale * z + offset
    keep = np.isfinite(z_aligned) & (z_aligned > 0.1) & (z_aligned < 80.0)
    pts = pts[keep]
    if len(pts) == 0:
        return pts.reshape(0, 3).astype(np.float32)
    ratio = (z_aligned[keep] / pts[:, 2]).astype(np.float32)
    return (pts * ratio[:, None]).astype(np.float32)


def camera_points_to_aligned_floor(points_camera: np.ndarray, T_floor: np.ndarray, scale: float, offset: float, floor_offset: float) -> np.ndarray:
    aligned_camera = apply_depth_affine_camera(points_camera, scale, offset)
    floor = camera_to_floor(aligned_camera, T_floor)
    if len(floor) > 0 and floor_offset:
        floor[:, 1] -= np.float32(floor_offset)
    return floor.astype(np.float32)


def clean_planner_cloud(points_floor: np.ndarray, *, voxel_size_m: float, max_points: int, floor_min_y_m: float) -> tuple[np.ndarray, dict[str, Any]]:
    pts = np.asarray(points_floor, dtype=np.float32).reshape(-1, 3)
    stats: dict[str, Any] = {
        "n_input": int(len(pts)),
        "voxel_size_m": float(voxel_size_m),
        "max_points": int(max_points),
        "floor_min_y_m": float(floor_min_y_m),
    }
    if len(pts) == 0:
        stats.update({"n_after_finite_floor": 0, "n_after_voxel": 0, "n_output": 0})
        return pts.reshape(0, 3), stats
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = pts[pts[:, 1] >= float(floor_min_y_m)]
    stats["n_after_finite_floor"] = int(len(pts))
    if voxel_size_m > 0:
        pts = voxel_downsample(pts, voxel_size_m)
    stats["n_after_voxel"] = int(len(pts))
    pts = stable_subsample(pts, max_points)
    stats["n_output"] = int(len(pts))
    return pts.astype(np.float32), stats


def unproject_depth(depth: np.ndarray, K: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask & np.isfinite(depth) & (depth > 0.1) & (depth < 80.0)
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32)
    rows, cols = np.where(valid)
    z = depth[rows, cols].astype(np.float32)
    x = (cols.astype(np.float32) - float(K[0, 2])) * z / float(K[0, 0])
    y = (rows.astype(np.float32) - float(K[1, 2])) * z / float(K[1, 1])
    return np.stack([x, y, z], axis=1).astype(np.float32)


def gt_depth_path(package_dir: Path, planner_dir: Path) -> Path | None:
    candidates = [
        planner_dir / "model_space" / "gt" / "gt_rgb_depthpro_depth.npy",
        planner_dir / "gt_rgb_depthpro_depth.npy",
    ]
    crop_id = str(load_json(package_dir / "metadata" / "final_package_index.json").get("crop_full_id") or "")
    if crop_id:
        candidates.append(ROOT / "benchmark" / "data" / "gt_package" / crop_id / "image_depth.npy")
    for path in candidates:
        if path.exists():
            return path
    return None


def load_gt_observation_camera_points(package_dir: Path, planner_dir: Path, max_points: int) -> tuple[np.ndarray, dict[str, Any]]:
    cam = load_json(package_dir / "metadata" / "GT_camera.json")
    K = np.asarray(cam.get("K", []), dtype=np.float64)
    crop_xyxy = [int(v) for v in cam.get("crop_xyxy", [])] if isinstance(cam.get("crop_xyxy"), list) else []
    depth_path = gt_depth_path(package_dir, planner_dir)
    if K.shape != (3, 3) or len(crop_xyxy) != 4 or depth_path is None:
        return np.zeros((0, 3), dtype=np.float32), {"status": "missing_gt_observation_inputs", "depth_path": str(depth_path) if depth_path else None}
    depth = np.load(depth_path).astype(np.float32)
    h, w = depth.shape
    x0, y0, x1, y1 = crop_xyxy
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    mask = np.ones((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = False
    pts = unproject_depth(depth, K, mask)
    pts = stable_subsample(pts, max_points)
    return pts, {"status": "ok", "depth_path": str(depth_path), "n_points_camera_sampled": int(len(pts)), "crop_xyxy": [x0, y0, x1, y1]}


def correspondence_arrays(
    *,
    camera_points: np.ndarray,
    floor_offsets: np.ndarray,
    T_floor: np.ndarray,
    room_tree: cKDTree,
    room_support_floor: np.ndarray,
    target_box: tuple[np.ndarray, np.ndarray] | None,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    points = finite_positive_z(camera_points)
    offsets = np.asarray(floor_offsets, dtype=np.float32).reshape(-1)
    if len(offsets) != len(camera_points):
        offsets = np.zeros(len(camera_points), dtype=np.float32)
    offsets = offsets[np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > 0.1) & (camera_points[:, 2] < 80.0)]
    if len(points) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), {"n_input": 0, "n_after_filters": 0}

    floor = camera_to_floor(points, T_floor)
    floor[:, 1] -= offsets
    target_mask = inside_aabb(floor, target_box, args.exclude_target_aabb_margin_m)
    finite = np.isfinite(floor).all(axis=1) & ~target_mask
    floor = floor[finite]
    points = points[finite]
    offsets = offsets[finite]
    if len(points) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), {"n_input": int(len(camera_points)), "n_after_filters": 0}

    distances, indices = room_tree.query(floor, k=1, workers=args.kdtree_workers)
    keep = np.isfinite(distances) & (distances <= float(args.max_correspondence_distance_m))
    if not keep.any():
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), {
            "n_input": int(len(camera_points)),
            "n_after_target_filter": int(len(floor)),
            "n_correspondences": 0,
            "nearest_median_m": float(np.median(distances)) if len(distances) else None,
        }

    obs_z = points[keep, 2].astype(np.float32)
    matched_floor = room_support_floor[indices[keep]].astype(np.float32)
    matched_floor[:, 1] += offsets[keep]
    ref_camera = floor_to_camera(matched_floor, T_floor)
    ref_z = ref_camera[:, 2].astype(np.float32)
    valid = np.isfinite(obs_z) & np.isfinite(ref_z) & (obs_z > 0.1) & (ref_z > 0.1)
    stats = {
        "n_input": int(len(camera_points)),
        "n_after_target_filter": int(len(floor)),
        "n_correspondences": int(keep.sum()),
        "n_valid_depth_pairs": int(valid.sum()),
        "nearest_median_m": float(np.median(distances[keep])) if keep.any() else None,
        "nearest_p95_m": float(np.percentile(distances[keep], 95)) if keep.any() else None,
    }
    return ref_z[valid], obs_z[valid], stats


def ransac_affine_depth(ref_z: np.ndarray, obs_z: np.ndarray, args: argparse.Namespace) -> tuple[float, float, dict[str, Any]]:
    valid = np.isfinite(ref_z) & np.isfinite(obs_z) & (ref_z > 0.1) & (obs_z > 0.1)
    ref = ref_z[valid].astype(np.float32, copy=False)
    obs = obs_z[valid].astype(np.float32, copy=False)
    n = int(len(ref))
    stats: dict[str, Any] = {
        "model": "z_room_nearest_camera ~= scale * z_depthpro_camera + offset",
        "n_valid_pairs": n,
        "scale": 1.0,
        "offset_m": 0.0,
        "applied": False,
    }
    if n < args.min_fit_pairs:
        stats["status"] = "failed_too_few_pairs"
        return 1.0, 0.0, stats

    rng = np.random.RandomState(args.ransac_seed)
    n_iter = int(args.ransac_iter)
    idx = rng.choice(n, size=(n_iter, 2), replace=True).astype(np.int64)
    same = idx[:, 0] == idx[:, 1]
    while same.any():
        idx[same, 1] = rng.choice(n, size=int(same.sum()), replace=True).astype(np.int64)
        same = idx[:, 0] == idx[:, 1]
    obs_pairs = obs[idx]
    ref_pairs = ref[idx]
    denom = obs_pairs[:, 0] - obs_pairs[:, 1]
    ok = np.abs(denom) >= 1e-8
    scale_all = np.zeros(n_iter, dtype=np.float32)
    np.divide(ref_pairs[:, 0] - ref_pairs[:, 1], denom, out=scale_all, where=ok)
    offset_all = np.where(ok, ref_pairs[:, 0] - scale_all * obs_pairs[:, 0], np.float32(0.0))
    ok &= (scale_all >= args.scale_min) & (scale_all <= args.scale_max) & (np.abs(offset_all) <= args.offset_abs_max)
    if not ok.any():
        stats["status"] = "failed_no_bounded_hypotheses"
        return 1.0, 0.0, stats

    scales = scale_all[ok]
    offsets = offset_all[ok]
    screen_n = min(int(args.ransac_screen_points), n)
    screen_idx = rng.choice(n, size=screen_n, replace=False)
    ref_s = ref[screen_idx]
    obs_s = obs[screen_idx]
    best_i = 0
    best_count = -1
    threshold = float(args.ransac_inlier_thresh_m)
    for start in range(0, len(scales), int(args.ransac_batch_size)):
        end = min(start + int(args.ransac_batch_size), len(scales))
        residual = np.abs(ref_s[None, :] - (scales[start:end, None] * obs_s[None, :] + offsets[start:end, None]))
        counts = (residual <= threshold).sum(axis=1)
        local = int(counts.argmax())
        if int(counts[local]) > best_count:
            best_count = int(counts[local])
            best_i = start + local

    scale = float(scales[best_i])
    offset = float(offsets[best_i])
    residual = np.abs(ref - (scale * obs + offset))
    inliers = residual <= threshold
    if int(inliers.sum()) >= 2:
        A = np.column_stack([obs[inliers], np.ones(int(inliers.sum()), dtype=np.float32)])
        scale, offset = np.linalg.lstsq(A, ref[inliers], rcond=None)[0]
        scale = float(scale)
        offset = float(offset)
        residual = np.abs(ref - (scale * obs + offset))
        inliers = residual <= threshold

    n_inliers = int(inliers.sum())
    inlier_fraction = float(n_inliers / max(n, 1))
    stats.update(
        {
            "scale": scale,
            "offset_m": offset,
            "n_inliers": n_inliers,
            "inlier_fraction": inlier_fraction,
            "residual_median_m": float(np.median(residual[inliers])) if inliers.any() else None,
            "residual_p95_m": float(np.percentile(residual[inliers], 95)) if inliers.any() else None,
        }
    )
    if not (args.scale_min <= scale <= args.scale_max):
        stats["status"] = "rejected_scale_out_of_bounds"
        return 1.0, 0.0, stats
    if abs(offset) > args.offset_abs_max:
        stats["status"] = "rejected_offset_out_of_bounds"
        return 1.0, 0.0, stats
    if n_inliers < args.min_fit_inliers or inlier_fraction < args.min_fit_inlier_fraction:
        stats["status"] = "rejected_too_few_inliers"
        return 1.0, 0.0, stats
    stats["status"] = "ok"
    stats["applied"] = True
    return scale, offset, stats


def write_frame_contract(out_dir: Path, package_dir: Path, diagnostics: dict[str, Any]) -> None:
    save_json(
        out_dir / "planner_frame" / "frame_contract.json",
        {
            "canonical_frame": "floor_frame",
            "unit": "metres",
            "package": package_dir.name,
            "source_package": str(package_dir),
            "policy": "DepthPro/sample-derived evidence aligned by one bounded room-geometry camera-depth affine; GT room geometry is calibration-only.",
            "depth_affine": diagnostics.get("depth_affine"),
            "planner_inputs": {
                "gt_observation": "planner_frame/GT_package/GT_observation_unprojected_point_cloud.ply",
                "sample_occupancy": "planner_frame/point_clouds/occupancy/sample_XX.ply",
                "sample_segmentations": "planner_frame/point_clouds/segmentations/sample_XX.ply",
                "common_floor": "planner_frame/GT_package/common_floor_for_samples_and_GT.ply",
            },
            "oracle_boundary": "Non-target Matterport room geometry is used only for calibration/diagnostics. Target-object GT geometry is excluded from fit support.",
        },
    )


def process_package(args: argparse.Namespace) -> dict[str, Any]:
    package_dir = args.package_root / args.package_name
    log(args, f"[start] package={package_dir.name}", always=True)
    log(args, f"[config] max_samples={args.max_samples} dry_run={args.dry_run} sidecar_root={args.sidecar_root}")
    planner_dir = locate_planner_dir(package_dir, args.intermediate_root)
    if planner_dir is None:
        raise SystemExit(f"No planner intermediate package found for {package_dir.name}")
    log(args, f"[source] planner_intermediate={planner_dir}")

    cam = load_json(package_dir / "metadata" / "GT_camera.json")
    T_floor = np.asarray(cam.get("T_floor_from_camera", []), dtype=np.float64)
    if T_floor.shape != (4, 4):
        raise SystemExit(f"Missing/invalid T_floor_from_camera for {package_dir.name}")

    records = load_sample_records(package_dir, args.max_samples)
    log(args, f"[source] sample_records={len(records)}")
    out_dir = args.sidecar_root / "with_GT" / package_dir.name
    planner_out = out_dir / "planner_frame"
    room_support, room_meta = load_room_support(package_dir, planner_dir, args)
    if len(room_support) == 0:
        raise SystemExit(f"No non-target room support found for {package_dir.name}")
    log(
        args,
        "[room] "
        f"kept_files={room_meta.get('n_kept_non_target_files')} "
        f"excluded_target_files={room_meta.get('n_excluded_target_files')} "
        f"raw_points={room_meta.get('n_points_raw')} "
        f"support_points={len(room_support)}",
    )
    room_tree = cKDTree(room_support)

    target_floor = review_to_floor_frame(np_from_ply(package_dir / "GT_package" / "GT_target_object_point_cloud.ply"))
    target_box = bounds(target_floor)
    log(args, f"[target] diagnostic_points={len(target_floor)} excluded_aabb={target_box is not None}")

    fit_ref_parts: list[np.ndarray] = []
    fit_obs_parts: list[np.ndarray] = []
    fit_sources: list[dict[str, Any]] = []

    gt_obs_camera, gt_obs_meta = load_gt_observation_camera_points(package_dir, planner_dir, args.max_gt_observation_fit_points)
    if len(gt_obs_camera) > 0:
        offsets = np.zeros(len(gt_obs_camera), dtype=np.float32)
        ref, obs, stats = correspondence_arrays(
            camera_points=gt_obs_camera,
            floor_offsets=offsets,
            T_floor=T_floor,
            room_tree=room_tree,
            room_support_floor=room_support,
            target_box=target_box,
            args=args,
        )
        fit_ref_parts.append(ref)
        fit_obs_parts.append(obs)
        fit_sources.append({"source": "gt_observation_depthpro", **gt_obs_meta, **stats})

    sample_fit_count = 0
    for record in records:
        seed_name = str(record.get("source_seed_name") or "")
        npz_path = planner_dir / "model_space" / "samples" / f"{seed_name}.npz"
        if not seed_name or not npz_path.exists():
            fit_sources.append({"source": "sample", "seed_name": seed_name, "status": "missing_npz"})
            continue
        try:
            data = np.load(npz_path, allow_pickle=True)
            occ_camera = stable_subsample(data["occupancy_camera"].astype(np.float32), args.max_fit_points_per_sample)
        except (OSError, KeyError, ValueError):
            fit_sources.append({"source": "sample", "seed_name": seed_name, "status": "unreadable_npz"})
            continue
        floor_offset = sample_floor_offset(record)
        offsets = np.full(len(occ_camera), floor_offset, dtype=np.float32)
        ref, obs, stats = correspondence_arrays(
            camera_points=occ_camera,
            floor_offsets=offsets,
            T_floor=T_floor,
            room_tree=room_tree,
            room_support_floor=room_support,
            target_box=target_box,
            args=args,
        )
        fit_ref_parts.append(ref)
        fit_obs_parts.append(obs)
        fit_sources.append({"source": "sample", "seed_name": seed_name, "sample_index": record.get("index"), "floor_y_offset_m": floor_offset, **stats})
        sample_fit_count += 1
        if sample_fit_count <= 3 or sample_fit_count % max(1, int(args.progress_every)) == 0:
            log(
                args,
                "[fit:sample] "
                f"{sample_fit_count}/{len(records)} seed={seed_name} "
                f"valid_depth_pairs={len(ref)} nearest_median_m={stats.get('nearest_median_m')}",
            )

    ref_z = np.concatenate(fit_ref_parts).astype(np.float32) if fit_ref_parts else np.zeros(0, dtype=np.float32)
    obs_z = np.concatenate(fit_obs_parts).astype(np.float32) if fit_obs_parts else np.zeros(0, dtype=np.float32)
    if args.max_total_fit_pairs > 0 and len(ref_z) > args.max_total_fit_pairs:
        idx = np.linspace(0, len(ref_z) - 1, args.max_total_fit_pairs).astype(np.int64)
        ref_z = ref_z[idx]
        obs_z = obs_z[idx]
    log(args, f"[fit] total_depth_pairs={len(ref_z)} samples_used={sample_fit_count}")
    scale, offset, fit_stats = ransac_affine_depth(ref_z, obs_z, args)
    log(
        args,
        "[fit] "
        f"status={fit_stats.get('status')} scale={fit_stats.get('scale')} "
        f"offset_m={fit_stats.get('offset_m')} inliers={fit_stats.get('n_inliers')} "
        f"inlier_fraction={fit_stats.get('inlier_fraction')} "
        f"residual_median_m={fit_stats.get('residual_median_m')}",
        always=True,
    )

    diagnostics: dict[str, Any] = {
        "package": package_dir.name,
        "source_package": str(package_dir),
        "planner_intermediate_package": str(planner_dir),
        "sidecar_package": str(out_dir),
        "status": "ok" if fit_stats.get("status") == "ok" else "invalid_depth_affine",
        "max_samples": int(args.max_samples),
        "n_sample_records": int(len(records)),
        "n_samples_used_for_fit": int(sample_fit_count),
        "canonical_frame": "floor_frame",
        "depth_affine": fit_stats,
        "room_support": room_meta,
        "fit_sources": fit_sources,
        "oracle_boundary": {
            "policy": "GT room geometry is calibration-only; target object GT geometry is excluded from fit support and written only for diagnostics.",
            "target_aabb_exclusion_margin_m": float(args.exclude_target_aabb_margin_m),
        },
    }

    should_write_sidecars = (not args.dry_run) and (fit_stats.get("status") == "ok" or bool(args.write_invalid))
    log(
        args,
        f"[write] planner_sidecars={should_write_sidecars} diagnostics={not args.dry_run} write_invalid={args.write_invalid}",
        always=True,
    )
    if not args.dry_run and args.write_calibration_support:
        write_xyz_ply_atomic(out_dir / "diagnostics" / "non_target_room_support_floor.ply", room_support)
    if should_write_sidecars:
        common_floor = review_to_floor_frame(np_from_ply(package_dir / "GT_package" / "common_floor_for_samples_and_GT.ply"))
        write_xyz_ply_atomic(planner_out / "GT_package" / "common_floor_for_samples_and_GT.ply", common_floor)

    sample_rows: list[dict[str, Any]] = []
    before_probe: list[np.ndarray] = []
    after_probe: list[np.ndarray] = []
    segmentation_probe: list[np.ndarray] = []
    for record in records:
        seed_name = str(record.get("source_seed_name") or "")
        index = int(record.get("index", len(sample_rows)))
        npz_path = planner_dir / "model_space" / "samples" / f"{seed_name}.npz"
        row: dict[str, Any] = {"index": index, "seed_name": seed_name, "source_npz": str(npz_path)}
        if not seed_name or not npz_path.exists():
            row["status"] = "missing_npz"
            sample_rows.append(row)
            continue
        try:
            data = np.load(npz_path, allow_pickle=True)
            occ_camera = data["occupancy_camera"].astype(np.float32)
            sem_camera = data["semantic_camera"].astype(np.float32) if "semantic_camera" in data.files else np.zeros((0, 3), dtype=np.float32)
        except (OSError, KeyError, ValueError):
            row["status"] = "unreadable_npz"
            sample_rows.append(row)
            continue
        floor_offset = sample_floor_offset(record)
        occ_before = camera_points_to_aligned_floor(occ_camera, T_floor, 1.0, 0.0, floor_offset)
        occ_after = camera_points_to_aligned_floor(occ_camera, T_floor, scale, offset, floor_offset)
        sem_after = camera_points_to_aligned_floor(sem_camera, T_floor, scale, offset, floor_offset)
        occ_clean, occ_stats = clean_planner_cloud(
            occ_after,
            voxel_size_m=args.occupancy_voxel_size_m,
            max_points=args.max_occupancy_points,
            floor_min_y_m=args.floor_min_y_m,
        )
        sem_clean, sem_stats = clean_planner_cloud(
            sem_after,
            voxel_size_m=args.segmentation_voxel_size_m,
            max_points=args.max_segmentation_points,
            floor_min_y_m=args.floor_min_y_m,
        )
        before_probe.append(stable_subsample(occ_before, args.max_distance_probe_points_per_sample))
        after_probe.append(stable_subsample(occ_clean, args.max_distance_probe_points_per_sample))
        segmentation_probe.append(stable_subsample(sem_clean, args.max_distance_probe_points_per_sample))
        if should_write_sidecars:
            occ_rel = Path("point_clouds") / "occupancy" / f"sample_{index:02d}.ply"
            sem_rel = Path("point_clouds") / "segmentations" / f"sample_{index:02d}.ply"
            write_xyz_ply_atomic(planner_out / occ_rel, occ_clean)
            write_xyz_ply_atomic(planner_out / sem_rel, sem_clean)
            row["occupancy_cloud"] = (Path("planner_frame") / occ_rel).as_posix()
            row["segmentation_cloud"] = (Path("planner_frame") / sem_rel).as_posix()
        row.update(
            {
                "status": "ok",
                "floor_y_offset_m": floor_offset,
                "n_occupancy_input": int(len(occ_camera)),
                "n_segmentation_input": int(len(sem_camera)),
                "occupancy_cleanup": occ_stats,
                "segmentation_cleanup": sem_stats,
            }
        )
        sample_rows.append(row)
        completed = len(sample_rows)
        if completed <= 3 or completed % max(1, int(args.progress_every)) == 0 or completed == len(records):
            log(
                args,
                "[write:sample] "
                f"{completed}/{len(records)} seed={seed_name} "
                f"occ_out={occ_stats.get('n_output')} sem_out={sem_stats.get('n_output')}",
            )

    gt_obs_aligned = np.zeros((0, 3), dtype=np.float32)
    gt_obs_stats: dict[str, Any] = {"status": "missing"}
    if len(gt_obs_camera) > 0:
        gt_obs_floor = camera_points_to_aligned_floor(gt_obs_camera, T_floor, scale, offset, 0.0)
        gt_obs_aligned, gt_obs_stats = clean_planner_cloud(
            gt_obs_floor,
            voxel_size_m=args.gt_observation_voxel_size_m,
            max_points=args.max_gt_observation_points,
            floor_min_y_m=args.floor_min_y_m,
        )
        if should_write_sidecars:
            write_xyz_ply_atomic(planner_out / "GT_package" / "GT_observation_unprojected_point_cloud.ply", gt_obs_aligned)

    before_union = np.concatenate(before_probe, axis=0) if before_probe else np.zeros((0, 3), dtype=np.float32)
    after_union = np.concatenate(after_probe, axis=0) if after_probe else np.zeros((0, 3), dtype=np.float32)
    semantic_union = np.concatenate(segmentation_probe, axis=0) if segmentation_probe else np.zeros((0, 3), dtype=np.float32)
    before_union = stable_subsample(before_union, args.max_distance_probe_total_points)
    after_union = stable_subsample(after_union, args.max_distance_probe_total_points)
    semantic_union = stable_subsample(semantic_union, args.max_distance_probe_total_points)
    diagnostics["distance_to_non_target_room_before"] = nearest_summary(before_union, room_support, workers=args.kdtree_workers)
    diagnostics["distance_to_non_target_room_after"] = nearest_summary(after_union, room_support, workers=args.kdtree_workers)
    diagnostics["semantic_to_target_diagnostic"] = nearest_summary(semantic_union, target_floor, workers=args.kdtree_workers)
    diagnostics["target_to_semantic_diagnostic"] = nearest_summary(target_floor, semantic_union, workers=args.kdtree_workers)
    log(
        args,
        "[diagnostics] "
        f"room_median_before={diagnostics['distance_to_non_target_room_before'].get('nearest_median_m')} "
        f"room_median_after={diagnostics['distance_to_non_target_room_after'].get('nearest_median_m')} "
        f"semantic_to_target_median={diagnostics['semantic_to_target_diagnostic'].get('nearest_median_m')}",
        always=True,
    )
    diagnostics["gt_observation"] = {**gt_obs_meta, "cleanup": gt_obs_stats}
    diagnostics["samples"] = sample_rows
    diagnostics["outputs"] = {
        "planner_frame_root": str(planner_out),
        "diagnostics_json": str(out_dir / "metadata" / "depth_room_alignment_diagnostics.json"),
        "manifest_csv": str(args.manifest),
        "wrote_planner_sidecars": bool(should_write_sidecars),
    }

    if not args.dry_run:
        save_json(out_dir / "metadata" / "depth_room_alignment_diagnostics.json", diagnostics)
    if should_write_sidecars:
        write_frame_contract(out_dir, package_dir, diagnostics)
        save_json(
            out_dir / "planner_frame" / "metadata" / "sample_point_clouds.json",
            {
                "coordinate_frame": "floor_frame",
                "source": "intermediate camera-space DepthPro/sample NPZs",
                "depth_affine": fit_stats,
                "samples": sample_rows,
            },
        )

    return {
        "package": package_dir.name,
        "status": diagnostics["status"],
        "dry_run": bool(args.dry_run),
        "wrote_planner_sidecars": bool(should_write_sidecars),
        "sidecar_package": str(out_dir),
        "planner_frame_root": str(planner_out),
        "scale": fit_stats.get("scale"),
        "offset_m": fit_stats.get("offset_m"),
        "fit_status": fit_stats.get("status"),
        "n_valid_pairs": fit_stats.get("n_valid_pairs"),
        "n_inliers": fit_stats.get("n_inliers"),
        "inlier_fraction": fit_stats.get("inlier_fraction"),
        "residual_median_m": fit_stats.get("residual_median_m"),
        "samples": len(records),
        "samples_ok": sum(1 for row in sample_rows if row.get("status") == "ok"),
        "before_room_nearest_median_m": diagnostics["distance_to_non_target_room_before"].get("nearest_median_m"),
        "after_room_nearest_median_m": diagnostics["distance_to_non_target_room_after"].get("nearest_median_m"),
        "semantic_to_target_nearest_median_m": diagnostics["semantic_to_target_diagnostic"].get("nearest_median_m"),
        "target_to_semantic_nearest_median_m": diagnostics["target_to_semantic_diagnostic"].get("nearest_median_m"),
        "diagnostics_json": str(out_dir / "metadata" / "depth_room_alignment_diagnostics.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path("shared/packages/with_GT"))
    parser.add_argument("--package-name", required=True, help="Exact shared/packages/with_GT package directory name to align.")
    parser.add_argument("--intermediate-root", type=Path, default=Path("outputs/full_benchmark_intermediates"))
    parser.add_argument("--sidecar-root", type=Path, default=Path("shared/depth_room_alignment_sidecars"))
    parser.add_argument("--manifest", type=Path, default=Path("shared/depth_room_alignment_sidecars/manifest.csv"))
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--progress-every", type=int, default=10, help="Print progress every N samples during fit and sidecar generation.")
    parser.add_argument("--quiet", action="store_true", help="Suppress nonessential progress logs; final status still prints.")
    parser.add_argument("--dry-run", action="store_true", help="Fit and report only; do not write sidecar PLYs/metadata.")
    parser.add_argument("--write-invalid", action="store_true", help="Write planner_frame sidecars even when the bounded depth affine is rejected.")
    parser.add_argument("--exclude-target-class", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exclude-target-aabb-margin-m", type=float, default=0.75)
    parser.add_argument("--room-support-voxel-size-m", type=float, default=0.05)
    parser.add_argument("--max-room-support-points", type=int, default=350000)
    parser.add_argument("--max-correspondence-distance-m", type=float, default=0.60)
    parser.add_argument("--max-fit-points-per-sample", type=int, default=6000)
    parser.add_argument("--max-gt-observation-fit-points", type=int, default=50000)
    parser.add_argument("--max-total-fit-pairs", type=int, default=350000)
    parser.add_argument("--min-fit-pairs", type=int, default=2000)
    parser.add_argument("--min-fit-inliers", type=int, default=1000)
    parser.add_argument("--min-fit-inlier-fraction", type=float, default=0.10)
    parser.add_argument("--scale-min", type=float, default=0.50)
    parser.add_argument("--scale-max", type=float, default=1.50)
    parser.add_argument("--offset-abs-max", type=float, default=3.0)
    parser.add_argument("--ransac-iter", type=int, default=2500)
    parser.add_argument("--ransac-seed", type=int, default=42)
    parser.add_argument("--ransac-inlier-thresh-m", type=float, default=0.25)
    parser.add_argument("--ransac-screen-points", type=int, default=12000)
    parser.add_argument("--ransac-batch-size", type=int, default=64)
    parser.add_argument("--kdtree-workers", type=int, default=-1)
    parser.add_argument("--occupancy-voxel-size-m", type=float, default=0.04)
    parser.add_argument("--segmentation-voxel-size-m", type=float, default=0.035)
    parser.add_argument("--gt-observation-voxel-size-m", type=float, default=0.04)
    parser.add_argument("--max-occupancy-points", type=int, default=120000)
    parser.add_argument("--max-segmentation-points", type=int, default=80000)
    parser.add_argument("--max-gt-observation-points", type=int, default=250000)
    parser.add_argument("--floor-min-y-m", type=float, default=-0.05)
    parser.add_argument("--max-distance-probe-points-per-sample", type=int, default=5000)
    parser.add_argument("--max-distance-probe-total-points", type=int, default=200000)
    parser.add_argument("--write-calibration-support", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    row = process_package(args)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(row))
        writer.writeheader()
        writer.writerow(row)
    log(args, f"[done] manifest={args.manifest}", always=True)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
