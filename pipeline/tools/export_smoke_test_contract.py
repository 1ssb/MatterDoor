#!/usr/bin/env python3
"""Export a single-task final validation bundle with the frozen contract.

Contract layout:
  package/
    metadata/
      transformation_point_clouds.json
      VLM_outputs.json
      GT_task_benchmark_details.json
      point_cloud2floor_adjustments.json
      coordinate_system_transformations.json
      GT_camera.json
    samples/
      sample_00.png ... sample_NN.png
    crop.png
    GT_package/
      mesh_oriented.ply
      GT_observation.png
      GT_observation_unprojected_point_cloud.ply
      GT_target_object_point_cloud.ply
      GT_target_object_bbox.ply
      GT_target_object_points_and_bbox.ply
      common_floor_for_samples_and_GT.ply
    point_clouds/
      occupancy/
      segmentations/
    search_volume.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROBOT_APERTURE_WIDTH_M = 1.0
GT_OBSERVATION_FLOOR_REMOVAL_BAND_M = 0.20
MESH_ORIENTED_FLOOR_HEIGHT_BAND_M = 0.15


def _copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_json(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _floor_clip(pts: np.ndarray) -> np.ndarray:
    """Remove below-floor points (Y<0) from floor-frame clouds.

    After floor alignment (T_floor_from_camera), Y=0 is the GT floor plane.
    Monocular depth noise at large distances produces physically implausible
    points below the floor -- exclude them from all downstream processing.
    """
    if len(pts) == 0:
        return pts
    return pts[pts[:, 1] >= 0]


def _voxel_centroid_downsample(pts: np.ndarray, voxel_size_m: float) -> np.ndarray:
    if len(pts) == 0:
        return pts.reshape(0, 3).astype(np.float32)
    voxel = max(float(voxel_size_m), 1e-3)
    keys = np.floor(pts / voxel).astype(np.int32)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    counts = np.bincount(inverse).astype(np.float64)
    np.add.at(sums, inverse, pts.astype(np.float64))
    return (sums / counts[:, None]).astype(np.float32)


def _optimize_static_cloud(
    pts: np.ndarray,
    *,
    voxel_size_m: float,
    max_points: int,
    floor_clip: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    pts = np.asarray(pts, dtype=np.float32)
    stats: dict[str, Any] = {
        "policy": "finite_filter_optional_floor_clip_voxel_centroid_downsample_cap",
        "voxel_size_m": float(voxel_size_m),
        "max_points": int(max_points),
        "floor_clip": bool(floor_clip),
        "n_input": int(len(pts)),
        "n_after_finite": 0,
        "n_after_floor_clip": 0,
        "n_after_downsample": 0,
        "n_after_cap": 0,
    }
    if len(pts) == 0:
        return pts.reshape(0, 3), stats
    pts = pts[np.isfinite(pts).all(axis=1)]
    stats["n_after_finite"] = int(len(pts))
    if floor_clip:
        pts = _floor_clip(pts)
    stats["n_after_floor_clip"] = int(len(pts))
    pts = _voxel_centroid_downsample(pts, voxel_size_m)
    stats["n_after_downsample"] = int(len(pts))
    if max_points > 0 and len(pts) > max_points:
        step = int(np.ceil(len(pts) / max_points))
        pts = pts[::step][:max_points]
    stats["n_after_cap"] = int(len(pts))
    return pts.astype(np.float32), stats


def _remove_near_floor_band(
    pts: np.ndarray,
    *,
    band_m: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    pts = np.asarray(pts, dtype=np.float32)
    stats: dict[str, Any] = {
        "policy": "remove_floor_points_by_canonical_floor_height_band",
        "band_m": float(band_m),
        "n_input": int(len(pts)),
    }
    if len(pts) == 0:
        stats["n_after"] = 0
        stats["n_removed"] = 0
        return pts.reshape(0, 3), stats
    finite = np.isfinite(pts).all(axis=1)
    keep = finite & (pts[:, 1] > float(band_m))
    out = pts[keep]
    stats["n_nonfinite_removed"] = int((~finite).sum())
    stats["n_removed"] = int(len(pts) - len(out))
    stats["n_after"] = int(len(out))
    return out.astype(np.float32), stats


def _radial_artifact_cleanup(
    pts: np.ndarray,
    *,
    cleanup_voxel_size_m: float = 0.08,
    downsample_voxel_size_m: float = 0.05,
    max_points: int = 120_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove sparse radial/depth-ray artifacts from floor-frame sample clouds.

    The input is already floor-rooted and semantically floor-removed. DepthPro
    can still leave fan-like rays at extreme per-angle ranges or sparse floating
    surfaces. We remove only those handoff artifacts here, before final PLY save.
    """
    pts = np.asarray(pts, dtype=np.float32)
    stats: dict[str, Any] = {
        "policy": "floor_clip_then_per_angle_radial_quantile_then_voxel_density_neighbor_support_then_voxel_downsample",
        "cleanup_voxel_size_m": cleanup_voxel_size_m,
        "downsample_voxel_size_m": downsample_voxel_size_m,
        "max_points": int(max_points),
        "n_input": int(len(pts)),
        "n_after_finite_floor": 0,
        "n_after_radial": 0,
        "n_after_density": 0,
        "n_after_neighbor_support": 0,
        "n_after_downsample": 0,
        "n_after_cap": 0,
        "n_removed_total": int(len(pts)),
    }
    if len(pts) == 0:
        return pts.reshape(0, 3), stats

    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    pts = _floor_clip(pts)
    stats["n_after_finite_floor"] = int(len(pts))
    if len(pts) < 64:
        stats["n_after_radial"] = int(len(pts))
        stats["n_after_density"] = int(len(pts))
        stats["n_after_neighbor_support"] = int(len(pts))
        stats["n_after_downsample"] = int(len(pts))
        stats["n_after_cap"] = int(len(pts))
        stats["n_removed_total"] = int(stats["n_input"] - len(pts))
        return pts.astype(np.float32), stats

    xz = pts[:, [0, 2]].astype(np.float64)
    radius = np.linalg.norm(xz, axis=1)
    keep = np.ones(len(pts), dtype=bool)

    # Global safety cap catches extreme rays even if an angular bin is small.
    global_hi = float(np.quantile(radius, 0.998))
    keep &= radius <= global_hi

    # Per-angle clipping removes the far tail of projective/radial streaks while
    # preserving nearby object-contact geometry.
    theta = np.arctan2(xz[:, 1], xz[:, 0])
    bins = np.floor((theta + np.pi) / (2.0 * np.pi) * 96).astype(np.int32)
    bins = np.clip(bins, 0, 95)
    for bin_id in np.unique(bins):
        idx = np.where(bins == bin_id)[0]
        if len(idx) < 256:
            continue
        r_bin = radius[idx]
        q1, q3 = np.quantile(r_bin, [0.25, 0.75])
        iqr = max(float(q3 - q1), 1e-3)
        robust_hi = float(q3 + 2.5 * iqr)
        quantile_hi = float(np.quantile(r_bin, 0.992))
        keep[idx] &= r_bin <= max(float(q3), min(robust_hi, quantile_hi))

    pts = pts[keep]
    stats["n_after_radial"] = int(len(pts))
    if len(pts) < 512:
        stats["n_after_density"] = int(len(pts))
        stats["n_after_neighbor_support"] = int(len(pts))
        pts = _voxel_centroid_downsample(pts, downsample_voxel_size_m)
        stats["n_after_downsample"] = int(len(pts))
        stats["n_after_cap"] = int(len(pts))
        stats["n_removed_total"] = int(stats["n_input"] - len(pts))
        return pts.astype(np.float32), stats

    # Thin ray artifacts usually occupy isolated low-density voxels. Require
    # each retained voxel to have local support; dense surfaces/object bodies stay.
    voxel = max(float(cleanup_voxel_size_m), 1e-3)
    keys = np.floor(pts / voxel).astype(np.int32)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    min_count = 2 if len(pts) < 25_000 else 3
    dense = counts[inverse] >= min_count
    pts = pts[dense]
    stats["n_after_density"] = int(len(pts))

    if len(pts) >= 512:
        keys = np.floor(pts / voxel).astype(np.int32)
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        occupied = {tuple(int(v) for v in row) for row in unique_keys}
        min_neighbors = 3 if len(unique_keys) < 10_000 else 4
        supported_voxel = np.zeros(len(unique_keys), dtype=bool)
        for i, key in enumerate(unique_keys):
            kx, ky, kz = (int(key[0]), int(key[1]), int(key[2]))
            support = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if (kx + dx, ky + dy, kz + dz) in occupied:
                            support += 1
            supported_voxel[i] = support >= min_neighbors
        pts = pts[supported_voxel[inverse]]
    stats["n_after_neighbor_support"] = int(len(pts))

    pts = _voxel_centroid_downsample(pts, downsample_voxel_size_m)
    stats["n_after_downsample"] = int(len(pts))
    if max_points > 0 and len(pts) > max_points:
        step = int(np.ceil(len(pts) / max_points))
        pts = pts[::step][:max_points]
    stats["n_after_cap"] = int(len(pts))
    stats["n_removed_total"] = int(stats["n_input"] - len(pts))
    return pts.astype(np.float32), stats


def _sample_handoff_clip(
    pts: np.ndarray,
    *,
    downsample_voxel_size_m: float = 0.05,
    max_points: int = 120_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return cleaned aligned sample handoff points after semantic floor removal."""
    return _radial_artifact_cleanup(
        np.asarray(pts, dtype=np.float32),
        downsample_voxel_size_m=downsample_voxel_size_m,
        max_points=max_points,
    )


def _signed_area_xz(polygon_xz: np.ndarray) -> float:
    if len(polygon_xz) < 3:
        return 0.0
    x = polygon_xz[:, 0]
    z = polygon_xz[:, 1]
    return 0.5 * float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))


def _points_on_polygon_boundary_xz(points_xz: np.ndarray, polygon_xz: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if len(points_xz) == 0:
        return np.zeros((0,), dtype=bool)
    if len(polygon_xz) < 3:
        return np.zeros((len(points_xz),), dtype=bool)

    poly = np.asarray(polygon_xz, dtype=np.float64)
    pts = np.asarray(points_xz, dtype=np.float64)
    p0 = poly[None, :, :]
    p1 = np.roll(poly, -1, axis=0)[None, :, :]
    edges = p1 - p0
    rel = pts[:, None, :] - p0
    cross = np.abs(edges[:, :, 0] * rel[:, :, 1] - edges[:, :, 1] * rel[:, :, 0])
    dot = rel[:, :, 0] * edges[:, :, 0] + rel[:, :, 1] * edges[:, :, 1]
    edge_len2 = np.sum(edges * edges, axis=2)
    on_segment = (
        (cross <= tol)
        & (dot >= -tol)
        & (dot <= edge_len2 + tol)
    )
    return np.any(on_segment, axis=1)


def _points_in_polygon_xz(points_xz: np.ndarray, polygon_xz: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if len(points_xz) == 0:
        return np.zeros((0,), dtype=bool)
    if len(polygon_xz) < 3:
        return np.zeros((len(points_xz),), dtype=bool)

    pts = np.asarray(points_xz, dtype=np.float64)
    poly = np.asarray(polygon_xz, dtype=np.float64)
    x = pts[:, 0]
    z = pts[:, 1]
    x0 = poly[:, 0]
    z0 = poly[:, 1]
    x1 = np.roll(x0, -1)
    z1 = np.roll(z0, -1)

    inside = np.zeros(len(pts), dtype=bool)
    for i in range(len(poly)):
        z0_i = z0[i]
        z1_i = z1[i]
        x0_i = x0[i]
        x1_i = x1[i]
        crosses = (z0_i > z) != (z1_i > z)
        denom = (z1_i - z0_i) if abs(z1_i - z0_i) > tol else (tol if z1_i >= z0_i else -tol)
        x_intersect = x0_i + (x1_i - x0_i) * (z - z0_i) / denom
        inside ^= crosses & (x < x_intersect)

    return inside | _points_on_polygon_boundary_xz(pts, poly, tol=tol)


def _convex_hull_xz(points_xz: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xz, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.unique(pts[np.isfinite(pts).all(axis=1)], axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _points_in_search_volume(
    pts: np.ndarray,
    *,
    polygon_xz: np.ndarray,
    y_min_m: float,
    y_max_m: float,
    floor_tol_m: float = 0.15,
) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0,), dtype=bool)
    inside_y = (pts[:, 1] >= (float(y_min_m) - float(floor_tol_m))) & (pts[:, 1] <= (float(y_max_m) + 1e-6))
    inside_xz = _points_in_polygon_xz(pts[:, [0, 2]], polygon_xz)
    return inside_y & inside_xz


def _build_search_polygon_from_union_support(
    *,
    support_points_floor: np.ndarray,
    max_sample_y_m: float,
    support_voxel_size_m: float = 0.05,
    angular_bin_deg: float = 1.0,
    allowed_footprint_xz: np.ndarray | None = None,
    allowed_tolerance_m: float = 0.08,
) -> dict[str, Any]:
    pts = np.asarray(support_points_floor, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)] if len(pts) else np.zeros((0, 3), dtype=np.float64)
    pts = pts[pts[:, 1] >= -1e-6] if len(pts) else pts

    polygon_xz: list[list[float]] = []
    polygon_area_m2 = 0.0

    if len(pts) > 0:
        xz = pts[:, [0, 2]]
        if support_voxel_size_m > 0:
            voxel = float(max(1e-3, support_voxel_size_m))
            keys = np.floor(xz / voxel).astype(np.int32)
            unique_keys = np.unique(keys, axis=0)
            xz = (unique_keys.astype(np.float64) + 0.5) * voxel

        allowed_poly = np.asarray(allowed_footprint_xz, dtype=np.float64) if allowed_footprint_xz is not None else None
        if allowed_poly is not None and allowed_poly.shape[0] >= 3:
            keep = _points_in_polygon_xz(xz, allowed_poly, tol=float(allowed_tolerance_m))
            xz = xz[keep]

        radii = np.linalg.norm(xz, axis=1)
        valid = radii > 1e-6
        xz = xz[valid]
        radii = radii[valid]

        if len(xz) > 0:
            theta = np.mod(np.arctan2(xz[:, 1], xz[:, 0]), 2.0 * np.pi)
            order = np.argsort(theta)
            theta_sorted = theta[order]
            gaps = np.diff(np.r_[theta_sorted, theta_sorted[0] + 2.0 * np.pi])
            cut = int(np.argmax(gaps))
            rot_idx = np.r_[order[cut + 1 :], order[: cut + 1]]
            theta_contig = theta[rot_idx].astype(np.float64)
            wrap_start = len(order) - (cut + 1)
            if wrap_start < len(theta_contig):
                theta_contig[wrap_start:] += 2.0 * np.pi
            radii_contig = radii[rot_idx]

            t_min = float(theta_contig.min())
            t_max = float(theta_contig.max())
            if t_max - t_min < 1e-6:
                boundary = np.array([[0.0, 0.0], [float(radii_contig.max()), 0.0]], dtype=np.float64)
            else:
                bin_count = max(16, int(np.ceil((t_max - t_min) / np.deg2rad(max(0.25, angular_bin_deg)))) + 1)
                theta_bins = np.linspace(t_min, t_max, bin_count)
                radius_bins = np.full(bin_count, np.nan, dtype=np.float64)
                bin_ids = np.clip(
                    np.round((theta_contig - t_min) / (t_max - t_min) * (bin_count - 1)).astype(np.int32),
                    0,
                    bin_count - 1,
                )
                for idx, radius in zip(bin_ids, radii_contig, strict=False):
                    radius_bins[idx] = radius if np.isnan(radius_bins[idx]) else max(radius_bins[idx], radius)
                valid_bins = np.flatnonzero(np.isfinite(radius_bins))
                if len(valid_bins) == 1:
                    radius_bins[:] = radius_bins[valid_bins[0]]
                elif len(valid_bins) >= 2:
                    radius_bins = np.interp(np.arange(bin_count), valid_bins, radius_bins[valid_bins])
                radius_bins = np.maximum.reduce(
                    [
                        radius_bins,
                        np.r_[radius_bins[0], radius_bins[:-1]],
                        np.r_[radius_bins[1:], radius_bins[-1]],
                    ]
                )
                boundary = np.stack(
                    [radius_bins * np.cos(theta_bins), radius_bins * np.sin(theta_bins)],
                    axis=1,
                )

            if len(boundary) >= 2:
                polygon = np.vstack([np.array([[0.0, 0.0]], dtype=np.float64), boundary])
                polygon_xz = polygon.tolist()
                polygon_area_m2 = abs(_signed_area_xz(polygon))

    ceiling_m = min(3.0, max(1.35, float(max_sample_y_m) + 0.20))
    if polygon_xz:
        poly = np.asarray(polygon_xz, dtype=np.float64)
        x_min, z_min = float(poly[:, 0].min()), float(poly[:, 1].min())
        x_max, z_max = float(poly[:, 0].max()), float(poly[:, 1].max())
    else:
        x_min = z_min = x_max = z_max = 0.0

    return {
        "polygon_xz": polygon_xz,
        "polygon_area_m2": polygon_area_m2,
        "min_xyz": [x_min, 0.0, z_min],
        "max_xyz": [x_max, ceiling_m, z_max],
        "center_xyz": [(x_min + x_max) * 0.5, ceiling_m * 0.5, (z_min + z_max) * 0.5],
        "extent_xyz": [x_max - x_min, ceiling_m, z_max - z_min],
        "volume_m3": float(polygon_area_m2 * ceiling_m),
        "construction": {
            "camera_origin_floor_xz": [0.0, 0.0],
            "policy": "union_of_all_sample_support_points_projected_to_xz_then_star_polygon_reduction",
            "support_voxel_size_m": float(support_voxel_size_m),
            "angular_bin_deg": float(angular_bin_deg),
            "n_support_points": int(len(pts)),
            "max_sample_y_m": float(max_sample_y_m),
            "allowed_footprint_policy": (
                "expanded_canvas_truncated_frustum_floor_footprint_with_camera_origin_relaxation"
                if allowed_footprint_xz is not None
                else None
            ),
            "allowed_tolerance_m": float(allowed_tolerance_m) if allowed_footprint_xz is not None else None,
        },
    }


def _write_points_ply(points: np.ndarray, out_ply: Path) -> None:
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    with open(out_ply, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def _write_colored_points_ply(points: np.ndarray, colors: np.ndarray, out_ply: Path) -> None:
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    rgb = np.asarray(colors, dtype=np.uint8)
    if len(rgb) != len(pts):
        rgb = np.zeros((len(pts), 3), dtype=np.uint8)
    with open(out_ply, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts, rgb, strict=True):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def _rotate_x_anticlockwise_90(points: np.ndarray) -> np.ndarray:
    """Rotate floor-frame points into the final review handoff frame.

    Standard +90 degree rotation about X: x'=x, y'=-z, z'=y. This makes saved
    PLYs z-up/forward-facing for review while internal alignment remains Y-up.
    """
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        return pts.reshape(0, 3)
    out = pts.copy()
    out[:, 1] = -pts[:, 2]
    out[:, 2] = pts[:, 1]
    return out.astype(np.float32)


def _unproject_depth_to_camera(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if depth.ndim != 2 or K.shape != (3, 3):
        return np.zeros((0, 3), dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 50.0)
    if mask is not None:
        valid &= mask
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    rows, cols = np.where(valid)
    z = depth[rows, cols].astype(np.float32)
    x = (cols.astype(np.float32) - cx) * z / fx
    y = (rows.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _read_ply_xyz(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 3), dtype=np.float32)
    vertex_count = 0
    fmt = "ascii"
    vertex_properties: list[tuple[str, str]] = []
    with open(path, "rb") as f:
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                return np.zeros((0, 3), dtype=np.float32)
            line = raw.decode("ascii", errors="replace").strip()
            if line.startswith("format"):
                parts = line.split()
                fmt = parts[1] if len(parts) > 1 else fmt
            if line.startswith("element vertex"):
                parts = line.split()
                if len(parts) >= 3:
                    vertex_count = int(parts[2])
                    in_vertex = True
                    vertex_properties = []
                    continue
            if line.startswith("element ") and not line.startswith("element vertex"):
                in_vertex = False
            if in_vertex and line.startswith("property"):
                parts = line.split()
                if len(parts) >= 3 and parts[1] != "list":
                    vertex_properties.append((parts[1], parts[2]))
            if line == "end_header":
                break

        if fmt == "ascii":
            pts = []
            for _ in range(vertex_count):
                raw = f.readline()
                if not raw:
                    break
                parts = raw.decode("ascii", errors="replace").split()
                if len(parts) >= 3:
                    pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            return np.asarray(pts, dtype=np.float32)

        if fmt != "binary_little_endian":
            return np.zeros((0, 3), dtype=np.float32)

        type_map = {
            "char": ("b", 1),
            "uchar": ("B", 1),
            "int8": ("b", 1),
            "uint8": ("B", 1),
            "short": ("h", 2),
            "ushort": ("H", 2),
            "int16": ("h", 2),
            "uint16": ("H", 2),
            "int": ("i", 4),
            "uint": ("I", 4),
            "int32": ("i", 4),
            "uint32": ("I", 4),
            "float": ("f", 4),
            "float32": ("f", 4),
            "double": ("d", 8),
            "float64": ("d", 8),
        }
        struct_fmt = "<" + "".join(type_map[prop_type][0] for prop_type, _name in vertex_properties)
        stride = sum(type_map[prop_type][1] for prop_type, _name in vertex_properties)
        names = [name for _prop_type, name in vertex_properties]
        try:
            x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
        except ValueError:
            return np.zeros((0, 3), dtype=np.float32)

        pts = np.zeros((vertex_count, 3), dtype=np.float32)
        for idx in range(vertex_count):
            row = f.read(stride)
            if len(row) != stride:
                return pts[:idx]
            values = struct.unpack(struct_fmt, row)
            pts[idx] = [float(values[x_idx]), float(values[y_idx]), float(values[z_idx])]
    return np.asarray(pts, dtype=np.float32)


def _read_gt_objects_floor_source(source_dirs: list[Path]) -> tuple[np.ndarray, dict[str, Any]]:
    for source_dir in source_dirs:
        paths = sorted(source_dir.glob("*.ply")) if source_dir.is_dir() else []
        clouds = [_read_ply_xyz(path) for path in paths]
        clouds = [cloud for cloud in clouds if len(cloud) > 0]
        if clouds:
            return np.concatenate(clouds, axis=0).astype(np.float32), {
                "mesh_source_policy": "frustum_free_gt_objects_floor_sources",
                "source_dir": str(source_dir),
                "n_source_files": int(len(paths)),
                "n_nonempty_source_files": int(len(clouds)),
            }
    return np.zeros((0, 3), dtype=np.float32), {
        "mesh_source_policy": "source_missing_or_empty",
        "source_dirs_checked": [str(path) for path in source_dirs],
        "n_source_files": 0,
        "n_nonempty_source_files": 0,
    }


def _obb_edge_points(corners: np.ndarray, points_per_edge: int = 64) -> np.ndarray:
    pts = np.asarray(corners, dtype=np.float64)
    if pts.shape != (8, 3):
        return np.zeros((0, 3), dtype=np.float32)
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    out = []
    for a, b in edges:
        ts = np.linspace(0.0, 1.0, points_per_edge)
        out.append(pts[a][None, :] * (1.0 - ts[:, None]) + pts[b][None, :] * ts[:, None])
    return np.concatenate(out, axis=0).astype(np.float32)


def _camera_points_to_floor(points_camera: np.ndarray, T_floor_from_camera: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_camera, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    homog = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    return (T_floor_from_camera @ homog.T).T[:, :3].astype(np.float32)


def _floor_grid_points(min_xyz: np.ndarray, max_xyz: np.ndarray, n: int = 80) -> np.ndarray:
    xs = np.linspace(float(min_xyz[0]), float(max_xyz[0]), n)
    zs = np.linspace(float(min_xyz[2]), float(max_xyz[2]), n)
    xx, zz = np.meshgrid(xs, zs)
    yy = np.zeros_like(xx)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float32)


def _write_colored_mesh_ply(vertices: np.ndarray, colors: np.ndarray, faces: list[tuple[int, int, int]], out_ply: Path) -> None:
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float32)
    rgb = np.asarray(colors, dtype=np.uint8)
    if len(rgb) != len(verts):
        rgb = np.zeros((len(verts), 3), dtype=np.uint8)
    with open(out_ply, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(verts, rgb, strict=True):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")


def _expanded_frustum_floor_vertices(
    *,
    frustum_corners_floor: dict[str, list[list[float]]],
    camera_origin_floor: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    far = np.asarray(frustum_corners_floor.get("far", []), dtype=np.float64)
    cam = np.asarray(camera_origin_floor, dtype=np.float64)
    if far.shape != (4, 3) or cam.shape != (3,):
        return np.zeros((0, 3), dtype=np.float64), []

    floor_vertices = []
    floor_modes = []
    for p_far in far:
        ray = p_far - cam
        t_floor = float((0.0 - cam[1]) / ray[1]) if abs(float(ray[1])) > 1e-9 else float("nan")
        if np.isfinite(t_floor) and 0.0 <= t_floor <= 1.0:
            p_floor = cam + t_floor * ray
            p_floor[1] = 0.0
            mode = "ray_floor_intersection"
        else:
            p_floor = p_far.copy()
            p_floor[1] = 0.0
            mode = "far_corner_vertical_floor_projection"
        floor_vertices.append(p_floor)
        floor_modes.append({"mode": mode, "t_floor": None if not np.isfinite(t_floor) else t_floor})
    return np.asarray(floor_vertices, dtype=np.float64), floor_modes


def _robot_aperture_points_xz(footprint_xz: np.ndarray, aperture_width_m: float = ROBOT_APERTURE_WIDTH_M) -> np.ndarray:
    footprint = np.asarray(footprint_xz, dtype=np.float64)
    if len(footprint) > 0:
        center = footprint.mean(axis=0)
        forward = center / max(float(np.linalg.norm(center)), 1e-9)
    else:
        forward = np.array([0.0, -1.0], dtype=np.float64)
    lateral = np.array([-forward[1], forward[0]], dtype=np.float64)
    lateral /= max(float(np.linalg.norm(lateral)), 1e-9)
    half_width = 0.5 * float(aperture_width_m)
    return np.vstack([-half_width * lateral, half_width * lateral])


def _write_search_volume_prism_overlay(
    *,
    polygon_xz: np.ndarray,
    ceiling_m: float,
    out_dir: Path,
    aperture_width_m: float = ROBOT_APERTURE_WIDTH_M,
) -> dict[str, Any]:
    poly = np.asarray(polygon_xz, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2 or ceiling_m <= 0.0:
        return {"exported": False, "reason": "invalid_polygon_or_ceiling", "path": None}

    bottom = np.column_stack([poly[:, 0], np.zeros(len(poly), dtype=np.float64), poly[:, 1]])
    top = np.column_stack([poly[:, 0], np.full(len(poly), float(ceiling_m), dtype=np.float64), poly[:, 1]])
    vertices_floor = np.vstack([bottom, top])
    vertices_review = _rotate_x_anticlockwise_90(vertices_floor)
    n = len(poly)

    faces: list[tuple[int, int, int]] = []
    open_aperture_edges: list[list[int]] = []
    for idx in range(n):
        j = (idx + 1) % n
        is_aperture_edge = (
            np.linalg.norm(poly[idx]) <= (0.5 * float(aperture_width_m) + 1e-6)
            and np.linalg.norm(poly[j]) <= (0.5 * float(aperture_width_m) + 1e-6)
        )
        if is_aperture_edge:
            open_aperture_edges.append([int(idx), int(j)])
            continue
        faces.append((idx, j, n + j))
        faces.append((idx, n + j, n + idx))

    colors = np.vstack(
        [
            np.tile(np.array([[60, 220, 80]], dtype=np.uint8), (n, 1)),
            np.tile(np.array([[80, 255, 220]], dtype=np.uint8), (n, 1)),
        ]
    )
    overlay_ply = out_dir / "search_volume_belief_prism.ply"
    overlay_json = out_dir / "search_volume_belief_prism.json"
    _write_colored_mesh_ply(vertices_review, colors, faces, overlay_ply)
    meta = {
        "exported": True,
        "path": str(overlay_ply),
        "metadata_path": str(overlay_json),
        "coordinate_frame": "review_handoff_frame",
        "source_coordinate_frame": "floor_frame",
        "final_rotation": "+90deg_about_x_axis",
        "vertex_order": {
            "0_to_n_minus_1": "floor polygon vertices at y=0",
            "n_to_2n_minus_1": "ceiling polygon vertices at y=ceiling_m",
        },
        "n_polygon_vertices": int(n),
        "ceiling_m": float(ceiling_m),
        "floor_frame_vertices": vertices_floor.tolist(),
        "review_frame_vertices": vertices_review.tolist(),
        "faces": [list(face) for face in faces],
        "face_policy": "side_walls_only_no_top_bottom_or_aperture_cap",
        "open_aperture_edges": open_aperture_edges,
        "aperture_width_m": float(aperture_width_m),
        "colors": {
            "floor_vertices_rgb": [60, 220, 80],
            "ceiling_vertices_rgb": [80, 255, 220],
        },
        "note": "Visualization PLY for the actual search-volume side-wall prism after frustum-footprint constraint; the robot aperture is open.",
    }
    _save_json(overlay_json, meta)
    return meta


def _ensure_planner_package(task_dir: Path, planner_package: Path | None) -> Path:
    if planner_package is not None and planner_package.exists():
        return planner_package
    sys.path.insert(0, str(ROOT))
    from tools.assemble_planner_package import assemble

    temp_out = Path(tempfile.mkdtemp(prefix="smoke_contract_pkg_"))
    assemble(str(task_dir), str(temp_out), e2e_dir=None)
    return temp_out


def _load_gating_for_task(image_id: str, side: str, hypernym: str) -> dict[str, Any]:
    gating_path = ROOT / "benchmark" / "data" / "vlm_gating_decisions.json"
    gating = _load_json(gating_path, {})
    decisions = gating.get("decisions", {})
    key = f"{image_id}__{side}"
    record = decisions.get(key, {})
    branch = record.get(hypernym, {}) if isinstance(record, dict) else {}
    return {
        "key": key,
        "record": record,
        "branch": branch,
    }


def _load_selected_prompt_audit(task_id: str) -> dict[str, Any]:
    selected_path = ROOT / "benchmark" / "data" / "vlm_prompts_selected_by_gate.json"
    selected = _load_json(selected_path, {})
    task_prompts = selected.get("task_prompts", {}) if isinstance(selected, dict) else {}
    return task_prompts.get(task_id, {}) if isinstance(task_prompts, dict) else {}


def _load_without_object_prompt_audit(task_id: str, image_id: str) -> dict[str, Any]:
    prompt_path = ROOT / "benchmark" / "data" / "vlm_prompts_without_object.json"
    data = _load_json(prompt_path, {})
    if not isinstance(data, dict):
        return {}
    task_prompts = data.get("task_prompts", {})
    if isinstance(task_prompts, dict) and task_id in task_prompts:
        return task_prompts[task_id]
    prompts = data.get("prompts", {})
    return prompts.get(image_id, {}) if isinstance(prompts, dict) else {}


def _reinforce_prompt_for_metadata(base_prompt: str, target: str) -> str:
    target_clean = str(target).replace("_", " ").strip()
    clean_prompt = " ".join(str(base_prompt or "").strip().split())
    if not clean_prompt:
        clean_prompt = "Complete the room with realistic furniture and lighting."
    if target_clean:
        return (
            f"Prominent visible {target_clean}, dominant benchmark target in the newly generated area, "
            "large enough for reliable segmentation, unobstructed from the camera view, fully inside the outpainted pixels, "
            "correct scale and perspective, clear silhouette, class-specific visual details, physically supported by the "
            f"floor, wall, or nearby furniture. {clean_prompt.rstrip('.')}, photorealistic, empty uninhabited room, "
            "furniture only, pristine clean surfaces, well-lit, high detail, professional interior photograph"
        )
    return f"{clean_prompt.rstrip('.')}, photorealistic, empty uninhabited room, furniture only, pristine clean surfaces, well-lit, high detail, professional interior photograph"


def _reinforce_scene_continuation_for_metadata(base_prompt: str) -> str:
    clean_prompt = " ".join(str(base_prompt or "").strip().split())
    if not clean_prompt:
        clean_prompt = "Complete the visible indoor scene with realistic furniture and lighting."
    return (
        "Continue the visible crop with matching perspective, floor and wall geometry, lighting direction, "
        f"material continuity, realistic furniture layout, and clear spatial depth. {clean_prompt.rstrip('.')}, "
        "photorealistic, empty uninhabited room, furniture only, pristine clean surfaces, well-lit, high detail, "
        "professional interior photograph"
    )


def export_contract(
    task_dir: Path,
    output_dir: Path,
    planner_package_dir: Path | None,
    small_gate_threshold: float,
    robot_clearance_m: float,
    morph_iterations: int,
    include_gt_target_object_geometry: bool = True,
    output_kind: str = "benchmark_task",
) -> dict[str, Any]:
    planner = _ensure_planner_package(task_dir, planner_package_dir)
    _ = _load_json(planner / "index.json", {})
    e2e = _load_json(planner / "metrics" / "package.json", {})
    manifest = _load_json(task_dir / "manifest.json", {})
    image_id = e2e.get("image_id") or manifest.get("image_id")
    task_id = e2e.get("task_id") or manifest.get("task_id")
    hypernym = e2e.get("hypernym") or manifest.get("hypernym")
    side = e2e.get("side") or manifest.get("side")
    gt_dir = ROOT / "benchmark" / "data" / "gt_package" / image_id
    transforms = e2e.get("transforms", {})
    intrinsics = e2e.get("intrinsics", {})
    T_floor = np.array(transforms.get("T_floor_from_camera", np.eye(4)), dtype=np.float64)
    K_canvas = np.array(intrinsics.get("K_canvas") or [[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = _mkdir(output_dir / "metadata")
    samples_dir = _mkdir(output_dir / "samples")
    gt_out = _mkdir(output_dir / "GT_package")
    point_clouds_dir = _mkdir(output_dir / "point_clouds")
    occupancy_clouds_dir = _mkdir(point_clouds_dir / "occupancy")
    segmentation_clouds_dir = _mkdir(point_clouds_dir / "segmentations")

    # -------- samples --------
    seeds = [int(s) for s in manifest.get("seeds", [])]
    if not seeds:
        seeds = [int(p.stem[1:]) for p in sorted((planner / "observations" / "gen").glob("s*.png"))]
    expected_sample_count = int(manifest.get("nsamples") or len(seeds))
    sample_npzs = {p.stem: p for p in sorted((planner / "model_space" / "samples").glob("s*.npz"))}
    e2e_per_sample = {
        int(row.get("seed")): row
        for row in e2e.get("per_sample", [])
        if isinstance(row, dict) and row.get("seed") is not None
    }
    sample_records: list[dict[str, Any]] = []
    seed_to_sample_record: dict[int, dict[str, Any]] = {}
    for idx, seed in enumerate(seeds):
        seed_name = f"s{seed:04d}"
        gen_src = planner / "observations" / "gen" / f"{seed_name}.png"
        sample_name = f"sample_{idx:02d}.png"
        occupancy_cloud_name = f"sample_{idx:02d}.ply"
        segmentation_cloud_name = f"sample_{idx:02d}.ply"
        _copy(gen_src, samples_dir / sample_name)
        npz_path = sample_npzs.get(seed_name)
        e2e_row = e2e_per_sample.get(seed, {})
        record = {
            "seed": seed,
            "index": idx,
            "image": f"samples/{sample_name}",
            "occupancy_cloud": f"point_clouds/occupancy/{occupancy_cloud_name}",
            "segmentation_cloud": f"point_clouds/segmentations/{segmentation_cloud_name}",
            "source_seed_name": seed_name,
            "n_points_floor": 0,
            "n_occupancy_points_floor": 0,
            "n_segmentation_points_floor": 0,
            "target_detected_in_segmentation": False,
            "benchmark_object_generation_status": "unknown",
        }
        occupancy_floor = np.zeros((0, 3), dtype=np.float32)
        occupancy_handoff = np.zeros((0, 3), dtype=np.float32)
        occupancy_cleanup: dict[str, Any] = {}
        segmentation_floor = np.zeros((0, 3), dtype=np.float32)
        segmentation_handoff = np.zeros((0, 3), dtype=np.float32)
        segmentation_cleanup: dict[str, Any] = {}
        segmentation_labels: list[str] = []
        if npz_path:
            try:
                d = np.load(npz_path)
                occupancy_floor = _floor_clip(d["occupancy_floor"])
                occupancy_handoff, occupancy_cleanup = _sample_handoff_clip(d["occupancy_floor"])
                segmentation_floor = _floor_clip(d["semantic_floor"])
                segmentation_handoff, segmentation_cleanup = _sample_handoff_clip(
                    d["semantic_floor"],
                    downsample_voxel_size_m=0.04,
                    max_points=60_000,
                )
                if "semantic_labels" in d.files:
                    segmentation_labels = sorted({str(label) for label in d["semantic_labels"].tolist()})
                record["n_points_floor"] = int(len(occupancy_floor))
                record["n_occupancy_points_floor"] = int(len(occupancy_floor))
                record["n_segmentation_points_floor"] = int(len(segmentation_floor))
                record["n_occupancy_points_handoff"] = int(len(occupancy_handoff))
                record["n_segmentation_points_handoff"] = int(len(segmentation_handoff))
                record["handoff_floor_cleanup"] = {
                    "coordinate_frame": "review_handoff_frame",
                    "source_coordinate_frame": "floor_frame",
                    "final_rotation": "+90deg_about_x_axis",
                    "rule": "floor pixels are removed using per-sample SegFormer floor masks after depth/floor alignment; exporter then removes below-floor and radial/depth-ray outliers before final PLY save",
                    "canonical_floor_source": "GT_package/common_floor_for_samples_and_GT.ply",
                    "floor_mask": f"planner_package/observations/seg/{seed_name}_floor.png",
                    "floor_y_offset_m": e2e_row.get("floor_y_offset_m"),
                    "occupancy_cleanup": occupancy_cleanup,
                    "segmentation_cleanup": segmentation_cleanup,
                }
                record["segmentation_labels"] = segmentation_labels
                record["target_detected_in_segmentation"] = bool(len(segmentation_handoff) > 0)
                record["benchmark_object_generation_status"] = (
                    "segmentation_cloud_non_empty"
                    if len(segmentation_handoff) > 0
                    else "not_detected_empty_segmentation_cloud"
                )
            except (ValueError, KeyError, OSError):
                record["benchmark_object_generation_status"] = "point_cloud_npz_unreadable"
        else:
            record["benchmark_object_generation_status"] = "point_cloud_npz_missing"
        occupancy_handoff_rot = _rotate_x_anticlockwise_90(occupancy_handoff)
        segmentation_handoff_rot = _rotate_x_anticlockwise_90(segmentation_handoff)
        _write_points_ply(occupancy_handoff_rot, occupancy_clouds_dir / occupancy_cloud_name)
        _write_points_ply(segmentation_handoff_rot, segmentation_clouds_dir / segmentation_cloud_name)
        sample_records.append(record)
        seed_to_sample_record[seed] = record

    _save_json(
        meta_dir / "sample_point_clouds.json",
        {
            "task_id": task_id,
            "coordinate_frame": "review_handoff_frame",
            "source_coordinate_frame": "floor_frame",
            "final_rotation": "+90deg_about_x_axis",
            "layout": {
                "occupancy_clouds": "point_clouds/occupancy/sample_XX.ply",
                "segmentation_clouds": "point_clouds/segmentations/sample_XX.ply",
            },
            "notes": (
                "Sample PNGs are the visual evidence. Occupancy clouds are full-canvas non-floor sample support, "
                "including the crop region; segmentation clouds are XYZ-only target/benchmark-object semantic points; "
                "empty PLY files are intentional when FLUX/SegFormer did not produce the benchmark object."
            ),
            "samples": sample_records,
        },
    )
    _save_json(meta_dir / "point_clouds.json", _load_json(meta_dir / "sample_point_clouds.json", {}))

    # -------- GT_package --------
    common_floor_name = "common_floor_for_samples_and_GT.ply"
    scene_floor_ply = planner / "model_space" / "gt" / "scene_floor.ply"
    T_floor_original = np.array(transforms.get("T_floor_from_camera_original", T_floor), dtype=np.float64)
    floor_frame_delta = T_floor[:3, 3] - T_floor_original[:3, 3]
    scene_floor_points = _read_ply_xyz(scene_floor_ply)
    if len(scene_floor_points) > 0:
        scene_floor_points = scene_floor_points + floor_frame_delta.astype(scene_floor_points.dtype)
        scene_floor_points = scene_floor_points[np.abs(scene_floor_points[:, 1]) <= MESH_ORIENTED_FLOOR_HEIGHT_BAND_M]
    mesh_source_points, mesh_source_meta = _read_gt_objects_floor_source(
        [
            planner / "model_space" / "gt" / "objects_floor",
            gt_dir / "floor_frame" / "objects",
        ]
    )
    static_cloud_optimization: dict[str, Any] = {}
    if len(mesh_source_points) > 0:
        mesh_source_points = mesh_source_points + floor_frame_delta.astype(mesh_source_points.dtype)
        mesh_points_optimized, mesh_optimization = _optimize_static_cloud(
            mesh_source_points,
            voxel_size_m=0.05,
            max_points=200_000,
            floor_clip=False,
        )
        mesh_optimization.update(mesh_source_meta)
        mesh_optimization["frustum_visualization_policy"] = (
            "scene_floor_ply_not_used_for_mesh_oriented_because_it_contains_camera_frustum_visualization"
        )
        static_cloud_optimization["mesh_oriented"] = mesh_optimization
        _write_points_ply(_rotate_x_anticlockwise_90(mesh_points_optimized), gt_out / "mesh_oriented.ply")
    else:
        static_cloud_optimization["mesh_oriented"] = {
            **mesh_source_meta,
            "policy": "source_missing_or_empty",
            "n_input": 0,
            "n_after_cap": 0,
        }
        _write_points_ply(np.zeros((0, 3), dtype=np.float32), gt_out / "mesh_oriented.ply")
    _copy(gt_dir / "image_rgb.png", gt_out / "GT_observation.png")
    crop_png = gt_dir / "crop.png"
    if crop_png.exists():
        _copy(crop_png, output_dir / "crop.png")
    else:
        _copy(planner / "observations" / "crop.png", output_dir / "crop.png")
    gt_observation_points_floor = np.zeros((0, 3), dtype=np.float32)
    crop_points_floor = np.zeros((0, 3), dtype=np.float32)
    gt_depth = planner / "model_space" / "gt" / "gt_rgb_depthpro_depth.npy"
    if not gt_depth.exists():
        gt_depth = gt_dir / "image_depth.npy"
    try:
        gt_camera_json = _load_json(gt_dir / "camera.json", {})
        K_orig = np.asarray(gt_camera_json.get("K", []), dtype=np.float64)
        crop_xyxy = [int(v) for v in gt_camera_json.get("crop_xyxy", [])]
        depth_full = np.load(gt_depth).astype(np.float32)
        keep_mask = np.ones(depth_full.shape, dtype=bool)
        crop_mask = np.zeros(depth_full.shape, dtype=bool)
        if len(crop_xyxy) == 4:
            x0, y0, x1, y1 = crop_xyxy
            keep_mask[y0:y1, x0:x1] = False
            crop_mask[y0:y1, x0:x1] = True
        obs_cam = _unproject_depth_to_camera(depth_full, K_orig, keep_mask)
        crop_cam = _unproject_depth_to_camera(depth_full, K_orig, crop_mask)
        gt_observation_points_floor = _camera_points_to_floor(obs_cam, T_floor)
        crop_points_floor = _camera_points_to_floor(crop_cam, T_floor)
    except (ValueError, OSError, KeyError, TypeError):
        gt_observation_points_floor = np.zeros((0, 3), dtype=np.float32)
        crop_points_floor = np.zeros((0, 3), dtype=np.float32)
    gt_observation_points_floor, gt_observation_floor_removal = _remove_near_floor_band(
        gt_observation_points_floor,
        band_m=GT_OBSERVATION_FLOOR_REMOVAL_BAND_M,
    )
    gt_observation_points_floor, gt_observation_optimization = _optimize_static_cloud(
        gt_observation_points_floor,
        voxel_size_m=0.05,
        max_points=250_000,
        floor_clip=True,
    )
    gt_observation_optimization["floor_surface_removal"] = gt_observation_floor_removal
    static_cloud_optimization["gt_observation_without_crop"] = gt_observation_optimization
    _write_points_ply(
        _rotate_x_anticlockwise_90(gt_observation_points_floor),
        gt_out / "GT_observation_unprojected_point_cloud.ply",
    )
    _write_points_ply(_rotate_x_anticlockwise_90(crop_points_floor), output_dir / "crop.ply")
    if len(scene_floor_points) > 0:
        _write_points_ply(
            _rotate_x_anticlockwise_90(_floor_grid_points(scene_floor_points.min(axis=0), scene_floor_points.max(axis=0), n=120)),
            gt_out / common_floor_name,
        )
    else:
        _write_points_ply(np.zeros((0, 3), dtype=np.float32), gt_out / common_floor_name)
    target_object: dict[str, Any] = {}
    target_bbox_floor = np.zeros((0, 3), dtype=np.float32)
    target_points_floor = np.zeros((0, 3), dtype=np.float32)
    target_object_cleanup: dict[str, Any] = {}
    if include_gt_target_object_geometry:
        gt_task_json = _load_json(gt_dir / "tasks" / f"{task_id}.json", {})
        target_object = gt_task_json.get("target_object", {}) if isinstance(gt_task_json, dict) else {}
        target_object_id = target_object.get("object_id")
        target_mpcat40 = str(target_object.get("mpcat40_name") or hypernym or "object")
        gt_target_floor_ply = gt_dir / "floor_frame" / "objects" / f"{target_object_id}_{target_mpcat40}.ply"
        if not gt_target_floor_ply.exists() and target_object_id is not None:
            gt_target_floor_ply = next(
                iter(sorted((gt_dir / "floor_frame" / "objects").glob(f"{target_object_id}_*.ply"))),
                gt_target_floor_ply,
            )
        gt_target_camera_ply = gt_dir / "tasks" / f"{task_id}_object.ply"
        target_floor_points_from_gt = _read_ply_xyz(gt_target_floor_ply)
        if len(target_floor_points_from_gt) > 0:
            target_points_floor = target_floor_points_from_gt + floor_frame_delta.astype(target_floor_points_from_gt.dtype)
        elif len(_read_ply_xyz(gt_target_camera_ply)) > 0:
            camera_points = _read_ply_xyz(gt_target_camera_ply)
            target_points_floor = _camera_points_to_floor(camera_points, T_floor)
        else:
            target_points_floor = np.zeros((0, 3), dtype=np.float32)
        target_points_raw_count = int(len(target_points_floor))
        target_points_floor, target_object_cleanup = _sample_handoff_clip(
            target_points_floor,
            downsample_voxel_size_m=0.03,
            max_points=50_000,
        )
        _write_points_ply(_rotate_x_anticlockwise_90(target_points_floor), gt_out / "GT_target_object_point_cloud.ply")

        corners_camera = np.asarray(target_object.get("obb_corners_camera") or [], dtype=np.float64)
        if corners_camera.shape == (8, 3):
            corners_floor = _camera_points_to_floor(corners_camera, T_floor)
            target_bbox_floor = _obb_edge_points(corners_floor)
        _write_points_ply(_rotate_x_anticlockwise_90(target_bbox_floor), gt_out / "GT_target_object_bbox.ply")

        combined_target_points = (
            np.concatenate([target_points_floor, target_bbox_floor], axis=0)
            if len(target_bbox_floor) > 0
            else target_points_floor
        )
        combined_target_colors = np.concatenate(
            [
                np.tile(np.array([[40, 220, 80]], dtype=np.uint8), (len(target_points_floor), 1)),
                np.tile(np.array([[255, 40, 40]], dtype=np.uint8), (len(target_bbox_floor), 1)),
            ],
            axis=0,
        )
        _write_colored_points_ply(
            _rotate_x_anticlockwise_90(combined_target_points),
            combined_target_colors,
            gt_out / "GT_target_object_points_and_bbox.ply",
        )
        _save_json(
            gt_out / "GT_target_object_metadata.json",
            {
                "task_id": task_id,
                "image_id": image_id,
                "coordinate_frame": "review_handoff_frame",
                "source_coordinate_frame": "floor_frame",
                "target_object": target_object,
                "files": {
                    "points": "GT_target_object_point_cloud.ply",
                    "bbox": "GT_target_object_bbox.ply",
                    "points_and_bbox": "GT_target_object_points_and_bbox.ply",
                },
                "counts": {
                    "n_target_object_points": int(len(target_points_floor)),
                    "n_target_object_points_before_cleanup": target_points_raw_count,
                    "n_bbox_edge_points": int(len(target_bbox_floor)),
                },
                "target_object_cleanup": target_object_cleanup,
            },
        )

    # -------- metadata: VLM outputs and gate --------
    vlm_prompt = _load_json(planner / "metadata" / "vlm_prompt.json", {})
    selected_prompt_audit = _load_selected_prompt_audit(str(task_id))
    without_object_prompt_audit = _load_without_object_prompt_audit(str(task_id), str(image_id))
    gate = _load_gating_for_task(image_id, side, hypernym)
    gate_branch = gate.get("branch", {}) if isinstance(gate.get("branch", {}), dict) else {}
    responses = gate_branch.get("responses", {}) if isinstance(gate_branch.get("responses", {}), dict) else {}
    single_pass = responses.get("single_pass", {}) if isinstance(responses.get("single_pass", {}), dict) else {}
    score = single_pass.get("score")
    score_based_gate_no = isinstance(score, int | float) and float(score) < small_gate_threshold
    prior_gate_no = gate_branch.get("plausible") is False
    final_binary_decision = (
        "no"
        if score_based_gate_no
        else "yes"
        if gate_branch.get("plausible") is True
        else "no"
        if prior_gate_no
        else "unknown"
    )
    manifest_raw_prompt = manifest.get("prompt_raw_vlm") or manifest.get("prompt") or vlm_prompt.get("prompt")
    manifest_reinforced_prompt = manifest.get("prompt_reinforced_sampling")
    uses_with_object_prompt = bool(include_gt_target_object_geometry or output_kind == "vlm_plausible_with_object_no_gt")
    expected_prompt_policy = (
        "force_with_object_prompt_for_benchmark_sampling"
        if uses_with_object_prompt
        else "force_without_object_prompt_for_benchmark_sampling"
    )
    production_reinforced_prompt = manifest_reinforced_prompt or (
        _reinforce_prompt_for_metadata(str(manifest_raw_prompt or ""), str(hypernym or ""))
        if uses_with_object_prompt
        else _reinforce_scene_continuation_for_metadata(str(manifest_raw_prompt or ""))
    )
    manifest_guidance = manifest.get("guidance")
    artifact_prompt_mode = (
        "reinforced_sampling_prompt"
        if manifest_reinforced_prompt
        else "legacy_raw_vlm_prompt"
        if manifest_raw_prompt
        else "unknown"
    )
    artifact_generation_matches_current_policy = bool(
        manifest_reinforced_prompt
        and isinstance(manifest_guidance, int | float)
        and abs(float(manifest_guidance) - 30.0) < 1e-6
    )

    vlm_outputs = {
        "output_kind": output_kind,
        "gt_target_object_geometry_required": include_gt_target_object_geometry,
        "task_id": task_id,
        "image_id": image_id,
        "side": side,
        "hypernym": hypernym,
        "vlm_prompt": vlm_prompt,
        "prompt_attribution": {
            "current_artifact_prompt_mode": artifact_prompt_mode,
            "current_artifact_matches_current_sampling_policy": artifact_generation_matches_current_policy,
            "current_artifact_guidance": manifest_guidance,
            "current_artifact_raw_prompt": manifest_raw_prompt,
            "current_artifact_reinforced_prompt": manifest_reinforced_prompt,
            "current_sampling_policy": {
                "reruns_ollama": False,
                "base_prompt_source": "stored VLM prompt",
                "object_prompt_policy": expected_prompt_policy,
                "reinforcement_applied_at_sampling": True,
                "guidance": 30.0,
            },
            "current_sampling_reinforced_prompt_preview": production_reinforced_prompt,
            "notes": (
                "Existing reused smoke images may predate prompt reinforcement. Future --force generation uses "
                "the reinforced sampling prompt and guidance=30 without rerunning Ollama."
            ),
        },
        "prompt_scores": {
            "vlm_score": selected_prompt_audit.get("vlm_score", score),
            "prompt_score": selected_prompt_audit.get("prompt_score"),
            "selected_by_gate_policy": selected_prompt_audit.get("policy"),
            "selected_by_gate_prompt": selected_prompt_audit.get("prompt"),
            "selected_by_gate_target_ade20k": selected_prompt_audit.get("target_ade20k"),
            "without_object_prompt_for_crop_branch": without_object_prompt_audit.get("prompt"),
            "without_object_prompt_source_mode": without_object_prompt_audit.get("mode", "without_object_name"),
            "with_object_prompt_used_for_benchmark_sampling": manifest_raw_prompt
            if include_gt_target_object_geometry
            else None,
            "prompt_generation_time_s": vlm_prompt.get("time_s"),
            "single_pass_score": score,
            "single_pass_threshold": single_pass.get("threshold"),
        },
        "vlm_task_response": responses,
        "object_task_presence_decision": gate_branch.get("plausible"),
        "confidence_score": score,
        "gating_threshold": single_pass.get("threshold"),
        "raw_vlm_output": gate_branch,
        "parsed_vlm_output": {
            "single_pass": single_pass,
            "room_hypotheses": responses.get("room_hypotheses"),
            "base_ok": single_pass.get("base_ok"),
            "prior_ok": single_pass.get("prior_ok"),
        },
        "final_binary_decision": final_binary_decision,
        "gating_lookup_key": gate.get("key"),
        "gating_branch": gate_branch,
        "small_threshold_test": {
            "threshold": small_gate_threshold,
            "score": score,
            "score_gate_no": bool(score_based_gate_no),
            "prior_gate_no": bool(prior_gate_no),
            "notes": (
                "If score is unavailable, prior_gate_no is used as fallback. "
                "score_gate_no is only meaningful when single_pass.score exists."
            ),
        },
    }
    _save_json(meta_dir / "VLM_outputs.json", vlm_outputs)
    _copy(planner / "metadata" / "task.json", meta_dir / "GT_task_benchmark_details.json")

    # -------- metadata: coordinate transforms --------
    T_camera0_from_camera = np.eye(4, dtype=np.float64)
    T_gt_floor_from_camera0 = T_floor @ np.linalg.inv(T_camera0_from_camera)
    T_planning_from_gt_floor = np.eye(4, dtype=np.float64)
    T_planning_from_camera = T_planning_from_gt_floor @ T_gt_floor_from_camera0 @ T_camera0_from_camera
    R = T_floor[:3, :3]
    ortho_err = float(np.linalg.norm(R @ R.T - np.eye(3)))
    det_R = float(np.linalg.det(R))
    cam_origin_floor = (T_floor @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]
    chain_error = float(np.linalg.norm(T_planning_from_camera - T_floor))
    coord_meta = {
        "task_id": task_id,
        "original_dataset_coordinate_system": "matterport_world",
        "camera_coordinate_system": "opencv_camera",
        "camera0_coordinate_system": "opencv_camera_identity_camera0",
        "gt_floor_coordinate_system": "floor_frame",
        "final_shared_planning_coordinate_system": "floor_frame",
        "coordinate_frame": transforms.get("coordinate_frame"),
        "conventions": transforms.get("conventions", {}),
        "T_floor_from_camera": transforms.get("T_floor_from_camera"),
        "T_camera_to_world": transforms.get("T_camera_to_world"),
        "transformation_matrices": {
            "T_camera0_from_camera": T_camera0_from_camera.tolist(),
            "T_gt_floor_from_camera0": T_gt_floor_from_camera0.tolist(),
            "T_planning_from_gt_floor": T_planning_from_gt_floor.tolist(),
            "T_planning_from_camera_composed": T_planning_from_camera.tolist(),
            "T_camera_to_world": transforms.get("T_camera_to_world"),
            "T_floor_from_camera": transforms.get("T_floor_from_camera"),
        },
        "camera_origin_in_floor_frame_xyz": cam_origin_floor.tolist(),
        "rotation_checks": {
            "orthonormal_error_l2": ortho_err,
            "determinant": det_R,
            "is_rotation_well_formed": bool(ortho_err < 1e-2 and abs(det_R - 1.0) < 1e-2),
        },
        "composition_checks": {
            "chain_error_l2": chain_error,
            "camera_to_camera0_valid": True,
            "camera0_to_gt_floor_valid": bool(ortho_err < 1e-2 and abs(det_R - 1.0) < 1e-2),
            "final_projected_floor_frame_consistent": bool(chain_error < 1e-8),
        },
    }
    _save_json(meta_dir / "coordinate_system_transformations.json", coord_meta)

    # -------- metadata: point-cloud to floor adjustments --------
    per_sample = e2e.get("per_sample", [])
    adjustments = [
        {
            "seed": row.get("seed"),
            "status": row.get("status"),
            "affine_s": row.get("affine_s"),
            "affine_t": row.get("affine_t"),
            "n_inliers": row.get("n_inliers"),
            "residual_median_m": row.get("residual_median_m"),
            "n_expansion_points": row.get("n_expansion_points"),
            "n_target_points": row.get("n_target_points"),
        }
        for row in per_sample
    ]
    gt_anchor_for_floor = planner / "model_space" / "gt" / "anchor_cloud.npz"
    gt_anchor_min_y_for_floor = None
    gt_anchor_nonneg_ratio_for_floor = None
    if gt_anchor_for_floor.exists():
        gt_anchor_points_for_floor = np.load(gt_anchor_for_floor)["points_floor"]
        if len(gt_anchor_points_for_floor) > 0:
            gt_anchor_min_y_for_floor = float(np.min(gt_anchor_points_for_floor[:, 1]))
            gt_anchor_nonneg_ratio_for_floor = float(np.mean(gt_anchor_points_for_floor[:, 1] >= -0.10))
    _save_json(
        meta_dir / "point_cloud2floor_adjustments.json",
        {
            "task_id": task_id,
            "depth_to_gt_affine_model": "d_gt = s * d_pred + t",
            "estimated_floor_plane": transforms.get("floor_plane_world"),
            "floor_normal": (transforms.get("floor_plane_world") or {}).get("normal"),
            "rotation_to_floor_aligned_frame": T_floor[:3, :3].tolist(),
            "translation_to_floor_frame": T_floor[:3, 3].tolist(),
            "residual_floor_alignment_error": {
                "gt_anchor_min_y_m": gt_anchor_min_y_for_floor,
                "gt_anchor_points_with_y_ge_neg0p10_ratio": gt_anchor_nonneg_ratio_for_floor,
                "per_sample_depth_residual_median_m": [
                    row.get("residual_median_m") for row in adjustments if row.get("residual_median_m") is not None
                ],
            },
            "per_sample_adjustments": adjustments,
        },
    )

    # -------- metadata: transformation + point cloud inventory --------
    transformation_point_clouds = {
        "output_kind": output_kind,
        "gt_target_object_geometry_required": include_gt_target_object_geometry,
        "task_id": task_id,
        "source_point_cloud_frame": "opencv_camera",
        "target_point_cloud_frame": "floor_frame",
        "final_transformed_point_cloud_frame": "floor_frame",
        "scale_conventions": {
            "length_unit": "metres",
            "depth_unit": "metres",
            "voxel_size_m": e2e.get("voxels", {}).get("voxel_size_m"),
        },
        "axis_conventions": transforms.get("conventions", {}),
        "transformation_matrices": coord_meta["transformation_matrices"],
        "intermediate_transformation_outputs": {
            "gt_anchor_cloud_npz": "planner_package/model_space/gt/anchor_cloud.npz",
            "per_sample_clouds_npz": "planner_package/model_space/samples/sXXXX.npz",
            "occupancy_cloud_npz": "planner_package/model_space/occupancy_cloud.npz",
            "semantic_cloud_npz": "planner_package/model_space/semantic_cloud.npz",
        },
        "cloud_inventory": {
            "sample_occupancy_point_clouds": [r["occupancy_cloud"] for r in sample_records],
            "sample_segmentation_point_clouds": [r["segmentation_cloud"] for r in sample_records],
            "gt_observation_point_cloud": "GT_package/GT_observation_unprojected_point_cloud.ply",
            "crop_point_cloud": "crop.ply",
            "crop_image": "crop.png",
            "mesh_oriented": "GT_package/mesh_oriented.ply",
            "floor_plane": f"GT_package/{common_floor_name}",
        },
        "counts": {
            "n_samples": len(sample_records),
            "n_segmentation_masks_copied": 0,
            "n_depth_maps_copied": 0,
            "n_sample_rgb_clouds": 0,
            "n_sample_occupancy_clouds": len(sample_records),
            "n_sample_segmentation_clouds": len(sample_records),
            "n_nonempty_sample_segmentation_clouds": sum(
                1 for r in sample_records if r.get("n_segmentation_points_handoff", 0) > 0
            ),
            "n_gt_target_object_points": int(len(target_points_floor)),
            "n_gt_target_object_bbox_points": int(len(target_bbox_floor)),
            "n_gt_observation_points": int(len(gt_observation_points_floor)),
            "n_mesh_oriented_points": int(static_cloud_optimization.get("mesh_oriented", {}).get("n_after_cap", 0)),
        },
        "static_cloud_optimization": static_cloud_optimization,
        "point_cloud_metadata_ref": "metadata/point_clouds.json",
        "sample_point_cloud_metadata_ref": "metadata/sample_point_clouds.json",
        "transforms_ref": "metadata/coordinate_system_transformations.json",
    }
    if include_gt_target_object_geometry:
        transformation_point_clouds["cloud_inventory"].update(
            {
                "gt_target_object_point_cloud": "GT_package/GT_target_object_point_cloud.ply",
                "gt_target_object_bbox": "GT_package/GT_target_object_bbox.ply",
                "gt_target_object_points_and_bbox": "GT_package/GT_target_object_points_and_bbox.ply",
            }
        )
    _save_json(meta_dir / "transformation_point_clouds.json", transformation_point_clouds)

    # -------- metadata: GT camera --------
    gt_camera = _load_json(gt_dir / "camera.json", {})
    gt_camera["camera0_transform"] = {
        "description": "Camera frame is used as camera0 for final validation handoff.",
        "T_camera0_from_camera": np.eye(4).tolist(),
    }
    gt_camera["camera0_to_gt_floor_projected_transform"] = {
        "description": "Camera0 to final floor-projected planning frame.",
        "T_gt_floor_from_camera0": T_gt_floor_from_camera0.tolist(),
    }
    gt_camera["final_perpendicular_projection_onto_gt_floor"] = {
        "floor_plane_world": transforms.get("floor_plane_world"),
        "camera_origin_in_floor_frame_xyz": cam_origin_floor.tolist(),
        "T_floor_from_camera": transforms.get("T_floor_from_camera"),
    }
    gt_camera["depth_scale"] = "metres"
    gt_camera["camera_convention"] = transforms.get("conventions", {}).get("opencv_camera")
    _save_json(meta_dir / "GT_camera.json", gt_camera)

    # -------- search volume + envelope checks --------
    sv = e2e.get("search_volume_floor_frame", {})
    legacy_sv_min = np.array(sv.get("min_xyz", [0, 0, 0]), dtype=np.float64)
    legacy_sv_max = np.array(sv.get("max_xyz", [0, 0, 0]), dtype=np.float64)
    planner_polygon = np.asarray(sv.get("polygon_xz", []), dtype=np.float64)
    planner_polygon_area = float(sv.get("polygon_area_m2", 0.0))
    ceiling_m = float(sv.get("ceiling_m", legacy_sv_max[1] if len(legacy_sv_max) == 3 else 0.0))
    frustum = (sv.get("audit_only", {}) or {}).get("raw_frustum_aabb", {}) or sv.get("frustum_aabb", {})

    sem_npz = planner / "model_space" / "semantic_cloud.npz"
    sem_points, _ = _sample_handoff_clip(
        np.load(sem_npz)["points_floor"] if sem_npz.exists() else np.zeros((0, 3), dtype=np.float32),
        downsample_voxel_size_m=0.04,
        max_points=120_000,
    )
    if len(sem_points) > 0:
        in_semantic_aabb = np.all((sem_points >= legacy_sv_min) & (sem_points <= legacy_sv_max), axis=1)
        raw_ratio = float(in_semantic_aabb.mean())
    else:
        raw_ratio = 0.0

    K_canvas = intrinsics.get("K_canvas") or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    fx = float(K_canvas[0][0])
    fy = float(K_canvas[1][1])
    cx = float(K_canvas[0][2])
    cy = float(K_canvas[1][2])
    pixel_bounds = frustum.get("pixel_bounds_uv", [0, 0, 0, 0]) if isinstance(frustum, dict) else [0, 0, 0, 0]
    depth_range = frustum.get("depth_range_m", [0.0, 0.0]) if isinstance(frustum, dict) else [0.0, 0.0]
    u0, v0, u1, v1 = (float(x) for x in pixel_bounds)
    near_m, far_m = (float(x) for x in depth_range)
    hfov_rad = float(np.arctan2(u1 - cx, fx) - np.arctan2(u0 - cx, fx))
    vfov_rad = float(np.arctan2(v1 - cy, fy) - np.arctan2(v0 - cy, fy))

    def _cam_to_floor(u: float, v: float, z: float) -> list[float]:
        p_cam = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z, 1.0], dtype=np.float64)
        return (T_floor @ p_cam)[:3].tolist()

    frustum_corners_floor = {
        "near": [_cam_to_floor(u, v, near_m) for u, v in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]],
        "far": [_cam_to_floor(u, v, far_m) for u, v in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]],
    }
    expanded_floor_vertices, expanded_floor_modes = _expanded_frustum_floor_vertices(
        frustum_corners_floor=frustum_corners_floor,
        camera_origin_floor=cam_origin_floor,
    )
    expanded_floor_footprint_xz = (
        _convex_hull_xz(expanded_floor_vertices[:, [0, 2]])
        if expanded_floor_vertices.shape == (4, 3)
        else np.zeros((0, 2), dtype=np.float64)
    )
    robot_aperture_xz = (
        _robot_aperture_points_xz(expanded_floor_footprint_xz, ROBOT_APERTURE_WIDTH_M)
        if len(expanded_floor_footprint_xz) >= 3
        else np.zeros((0, 2), dtype=np.float64)
    )
    relaxed_constraint_xz = (
        _convex_hull_xz(np.vstack([expanded_floor_footprint_xz, robot_aperture_xz]))
        if len(expanded_floor_footprint_xz) >= 3
        else np.zeros((0, 2), dtype=np.float64)
    )

    gt_anchor_npz_path = planner / "model_space" / "gt" / "anchor_cloud.npz"
    gt_pf_bounds = np.zeros((0, 3), dtype=np.float32)
    if gt_anchor_npz_path.exists():
        try:
            gt_pf_bounds = np.load(gt_anchor_npz_path)["points_floor"]
        except (ValueError, KeyError, OSError):
            gt_pf_bounds = np.zeros((0, 3), dtype=np.float32)

    if len(gt_pf_bounds) > 0:
        gt_anchor_min = gt_pf_bounds.min(axis=0)
        gt_anchor_max = gt_pf_bounds.max(axis=0)
    else:
        gt_anchor_min = legacy_sv_min.copy()
        gt_anchor_max = legacy_sv_max.copy()

    occ_chunks: list[np.ndarray] = []
    max_sample_y = 0.0
    for seed in seeds:
        stem = f"s{seed:04d}"
        npz_path = sample_npzs.get(stem)
        if not npz_path:
            continue
        try:
            occ, _ = _sample_handoff_clip(np.load(npz_path)["occupancy_floor"])
        except (ValueError, KeyError, OSError):
            continue
        if len(occ) == 0:
            continue
        max_sample_y = max(max_sample_y, float(np.nanmax(occ[:, 1])))
        step = max(1, len(occ) // 120_000)
        occ_chunks.append(occ[::step])

    occ_sampled = np.concatenate(occ_chunks, axis=0) if occ_chunks else np.zeros((0, 3), dtype=np.float32)

    sv_construction_in = sv.get("construction", {}) if isinstance(sv.get("construction", {}), dict) else {}
    current_policy = sv_construction_in.get("policy")
    current_allowed_policy = sv_construction_in.get("allowed_footprint_policy")
    search_definition = sv.get(
        "definition",
        "union-optimized floor polygon from all cleaned sample support rays, lifted by Y∈[0, ceiling_m]",
    )
    if (
        len(planner_polygon) < 3
        or current_policy != "union_of_all_sample_support_points_projected_to_xz_then_star_polygon_reduction"
        or current_allowed_policy != "expanded_canvas_truncated_frustum_floor_footprint_with_camera_origin_relaxation"
    ):
        derived_sv = _build_search_polygon_from_union_support(
            support_points_floor=occ_sampled,
            max_sample_y_m=max_sample_y,
            allowed_footprint_xz=expanded_floor_footprint_xz if len(expanded_floor_footprint_xz) >= 3 else None,
        )
        planner_polygon = np.asarray(derived_sv["polygon_xz"], dtype=np.float64)
        planner_polygon_area = float(derived_sv["polygon_area_m2"])
        ceiling_m = float(derived_sv["max_xyz"][1])
        sv_min = np.array(derived_sv["min_xyz"], dtype=np.float64)
        sv_max = np.array(derived_sv["max_xyz"], dtype=np.float64)
        sv_center = np.array(derived_sv["center_xyz"], dtype=np.float64)
        sv_extent = np.array(derived_sv["extent_xyz"], dtype=np.float64)
        sv_volume = float(derived_sv["volume_m3"])
        sv_construction = derived_sv["construction"]
        search_definition = "union-optimized floor polygon from all cleaned sample support rays, lifted by Y∈[0, ceiling_m]"
    else:
        sv_min = np.array(sv.get("min_xyz", [0, 0, 0]), dtype=np.float64)
        sv_max = np.array(sv.get("max_xyz", [0, 0, 0]), dtype=np.float64)
        sv_center = np.array(sv.get("center_xyz", ((sv_min + sv_max) * 0.5).tolist()), dtype=np.float64)
        sv_extent = np.array(sv.get("extent_xyz", (sv_max - sv_min).tolist()), dtype=np.float64)
        sv_volume = float(sv.get("volume_m3", 0.0))
        sv_construction = sv.get("construction", {})

    if len(relaxed_constraint_xz) >= 3:
        # Final handoff search volume is the convex hull of the expanded-canvas
        # truncated-frustum floor footprint plus a fixed robot aperture at the
        # origin. This keeps the volume strictly above the floor and inside the
        # frustum representation, while leaving space for the embodied robot at
        # the clearing.
        planner_polygon = relaxed_constraint_xz
        planner_polygon_area = abs(_signed_area_xz(planner_polygon))
        x_min, z_min = float(planner_polygon[:, 0].min()), float(planner_polygon[:, 1].min())
        x_max, z_max = float(planner_polygon[:, 0].max()), float(planner_polygon[:, 1].max())
        sv_min = np.array([x_min, 0.0, z_min], dtype=np.float64)
        sv_max = np.array([x_max, ceiling_m, z_max], dtype=np.float64)
        sv_center = (sv_min + sv_max) * 0.5
        sv_extent = sv_max - sv_min
        sv_volume = float(planner_polygon_area * ceiling_m)
        sv_construction = {
            **(sv_construction if isinstance(sv_construction, dict) else {}),
            "policy": "expanded_canvas_truncated_frustum_convex_hull_with_robot_aperture",
            "allowed_footprint_policy": "expanded_canvas_truncated_frustum_floor_footprint_with_camera_origin_relaxation",
            "robot_aperture_width_m": float(ROBOT_APERTURE_WIDTH_M),
        }
        search_definition = (
            "convex hull of the expanded-canvas truncated-frustum floor footprint plus a fixed robot aperture, "
            "lifted by Y∈[0, ceiling_m]"
        )

    if len(relaxed_constraint_xz) >= 3 and len(planner_polygon) >= 3:
        search_polygon_inside_relaxed_frustum = _points_in_polygon_xz(
            planner_polygon,
            relaxed_constraint_xz,
            tol=0.10,
        )
        search_polygon_inside_relaxed_frustum_ratio = float(search_polygon_inside_relaxed_frustum.mean())
    else:
        search_polygon_inside_relaxed_frustum_ratio = 0.0
    occ_inside = _points_in_search_volume(
        occ_sampled,
        polygon_xz=planner_polygon,
        y_min_m=0.0,
        y_max_m=ceiling_m,
    )
    occupancy_planning_ratio = float(occ_inside.mean()) if len(occ_inside) else 0.0

    sem_inside = _points_in_search_volume(
        sem_points,
        polygon_xz=planner_polygon,
        y_min_m=0.0,
        y_max_m=ceiling_m,
    )
    planning_ratio = float(sem_inside.mean()) if len(sem_points) > 0 else 1.0

    gt_inside = _points_in_search_volume(
        gt_pf_bounds,
        polygon_xz=planner_polygon,
        y_min_m=0.0,
        y_max_m=ceiling_m,
    )
    gt_anchor_planning_ratio = float(gt_inside.mean()) if len(gt_inside) else 0.0

    planner_extent = sv_extent if len(sv_extent) == 3 else (sv_max - sv_min)
    origin_inside_polygon = bool(
        len(planner_polygon) >= 3
        and _points_in_polygon_xz(
            np.array([[0.0, 0.0]], dtype=np.float64),
            planner_polygon,
            tol=1e-6,
        )[0]
    )
    robot_feasible = bool(
        origin_inside_polygon
        and ceiling_m > 0.0
        and float(planner_extent[0]) > (2.0 * float(robot_clearance_m))
        and float(planner_extent[2]) > (2.0 * float(robot_clearance_m))
    )

    search_doc = {
        "task_id": task_id,
        "frame": "floor",
        "source": "e2e package search_volume_floor_frame",
        "definition": search_definition,
        "camera_frustum_parameters": {
            "pixel_bounds_uv": pixel_bounds,
            "near_plane_m": near_m,
            "far_plane_m": far_m,
            "horizontal_fov_rad": hfov_rad,
            "vertical_fov_rad": vfov_rad,
            "camera_origin_floor_xyz": cam_origin_floor.tolist(),
            "camera_orientation_floor_from_camera": T_floor[:3, :3].tolist(),
            "frustum_corner_coordinates_floor": frustum_corners_floor,
        },
        "expansion_rule": {
            "type": "farthest_valid_sample_depth",
            "far_plane_source": "max corrected valid generated-sample depth over expansion support",
            "far_plane_m": float(sv.get("far_plane_m", far_m)),
            "raw_frustum_is_audit_only": True,
        },
        "far_plane_m": float(sv.get("far_plane_m", far_m)),
        "ceiling_m": ceiling_m,
        "polygon_xz": planner_polygon.tolist(),
        "polygon_area_m2": planner_polygon_area,
        "belief_aabb": {
            "min_xyz": sv_min.tolist(),
            "max_xyz": sv_max.tolist(),
            "extent_xyz": planner_extent.tolist(),
            "center_xyz": sv_center.tolist(),
            "volume_m3": sv_volume,
        },
        "aabb": {
            "min_xyz": sv_min.tolist(),
            "max_xyz": sv_max.tolist(),
            "extent_xyz": planner_extent.tolist(),
            "center_xyz": sv_center.tolist(),
            "volume_m3": sv_volume,
        },
        "construction": sv_construction,
        "frustum_constraint": {
            "policy": "Search support is constrained to the expanded-canvas truncated-frustum floor footprint; a fixed-width origin aperture is retained for robot embodiment.",
            "expanded_frustum_floor_footprint_xz": expanded_floor_footprint_xz.tolist(),
            "robot_aperture_xz": robot_aperture_xz.tolist(),
            "robot_aperture_width_m": float(ROBOT_APERTURE_WIDTH_M),
            "relaxed_constraint_polygon_xz": relaxed_constraint_xz.tolist(),
            "floor_vertex_modes": expanded_floor_modes,
            "search_polygon_inside_relaxed_frustum_ratio": search_polygon_inside_relaxed_frustum_ratio,
            "floor_min_y_m": float(sv_min[1]),
        },
        "robot_feasibility": {
            "robot_clearance_m": float(robot_clearance_m),
            "origin_floor_xz": [0.0, 0.0],
            "origin_inside_polygon": origin_inside_polygon,
            "ceiling_m": ceiling_m,
            "aabb_extent_xyz": planner_extent.tolist(),
            "feasible": robot_feasible,
            "note": "Simple feasibility check: origin inside polygon and planner AABB wide enough for robot clearance.",
        },
        "audit_only": {
            "raw_frustum_aabb": frustum,
            "semantic_aabb": {
                "min_xyz": legacy_sv_min.tolist(),
                "max_xyz": legacy_sv_max.tolist(),
            },
            "gt_anchor_aabb": {
                "min_xyz": gt_anchor_min.tolist(),
                "max_xyz": gt_anchor_max.tolist(),
            },
        },
        "coverage_checks": {
            "semantic_points_in_semantic_aabb_ratio": raw_ratio,
            "semantic_points_in_belief_volume_ratio": planning_ratio,
            "occupancy_points_in_belief_volume_ratio": occupancy_planning_ratio,
            "gt_anchor_points_in_belief_volume_ratio": gt_anchor_planning_ratio,
            "floor_tolerance_for_coverage_m": 0.15,
            "coverage_note": (
                "Coverage uses the frustum-floor polygon in XZ and a soft Y tolerance only for below-floor noise; "
                "the handed-off search volume itself remains clipped to Y>=0."
            ),
        },
    }
    belief_overlay = _write_search_volume_prism_overlay(
        polygon_xz=planner_polygon,
        ceiling_m=ceiling_m,
        out_dir=output_dir,
        aperture_width_m=ROBOT_APERTURE_WIDTH_M,
    )
    search_doc["visual_overlays"] = {
        "belief_search_volume_prism_overlay": belief_overlay,
    }
    _save_json(output_dir / "search_volume.json", search_doc)

    # Expansion contract check
    exp = manifest.get("expand", {})
    exp_left = int(exp.get("left", 0))
    exp_right = int(exp.get("right", 0))
    side_ok = exp_left == 512 and exp_right == 512

    # Floor-frame consistency check
    gt_anchor = planner / "model_space" / "gt" / "anchor_cloud.npz"
    floor_min_y = None
    floor_pct_nonneg = None
    if gt_anchor.exists():
        g = np.load(gt_anchor)
        pf = g["points_floor"]
        floor_min_y = float(np.min(pf[:, 1])) if len(pf) else None
        floor_pct_nonneg = float(np.mean(pf[:, 1] >= -0.10)) if len(pf) else None

    sample_cloud_inside_ratios = []
    sample_relevant_inside_ratios = []
    for seed in seeds:
        stem = f"s{seed:04d}"
        npz_path = sample_npzs.get(stem)
        if not npz_path:
            sample_cloud_inside_ratios.append(0.0)
            sample_relevant_inside_ratios.append(None)
            continue
        sample_npz = np.load(npz_path)
        pts, _ = _sample_handoff_clip(sample_npz["occupancy_floor"])
        inside = _points_in_search_volume(
            pts,
            polygon_xz=planner_polygon,
            y_min_m=0.0,
            y_max_m=ceiling_m,
        )
        sample_cloud_inside_ratios.append(float(inside.mean()) if len(pts) else 0.0)
        relevant_pts, _ = _sample_handoff_clip(
            sample_npz["semantic_floor"],
            downsample_voxel_size_m=0.04,
            max_points=60_000,
        )
        if len(relevant_pts):
            relevant_inside = _points_in_search_volume(
                relevant_pts,
                polygon_xz=planner_polygon,
                y_min_m=0.0,
                y_max_m=ceiling_m,
            )
            sample_relevant_inside_ratios.append(float(relevant_inside.mean()))
        else:
            sample_relevant_inside_ratios.append(None)
    gt_inside_ratio = gt_anchor_planning_ratio

    vlm_parseable = isinstance(gate_branch, dict) and bool(gate_branch)
    vlm_has_decision = isinstance(gate_branch.get("plausible"), bool)
    vlm_has_score = isinstance(score, int | float)
    vlm_has_threshold = isinstance(single_pass.get("threshold"), int | float)
    vlm_prompt_metadata_available = bool(
        manifest_raw_prompt
        and production_reinforced_prompt
        and manifest.get("prompt_selection_policy") == expected_prompt_policy
    )
    vlm_gate_or_prompt_valid = bool(
        (vlm_parseable and vlm_has_decision and vlm_has_score and vlm_has_threshold)
        or (not vlm_parseable and vlm_prompt_metadata_available)
    )
    vlm_gate_nonblocking_reason = (
        "parseable_gating_record"
        if (vlm_parseable and vlm_has_decision and vlm_has_score and vlm_has_threshold)
        else "descriptor_prompt_metadata_fallback"
        if (not vlm_parseable and vlm_prompt_metadata_available)
        else "missing_or_unparseable_gating_metadata"
    )
    vlm_final_gate = (
        "no" if bool(score_based_gate_no) else "yes" if vlm_has_decision and gate_branch.get("plausible") else "unknown"
    )

    gt_required_files = [
        "mesh_oriented.ply",
        "GT_observation.png",
        "GT_observation_unprojected_point_cloud.ply",
        common_floor_name,
    ]
    gt_target_files = [
        "GT_target_object_point_cloud.ply",
        "GT_target_object_bbox.ply",
        "GT_target_object_points_and_bbox.ply",
        "GT_target_object_metadata.json",
    ]
    if include_gt_target_object_geometry:
        gt_required_files.extend(gt_target_files)

    samples_generated = len(list(samples_dir.glob("sample_*.png")))
    crop_png_exists = (output_dir / "crop.png").exists()
    segmentations_generated = 0
    depth_maps_generated = 0
    rgb_clouds_generated = 0
    occupancy_clouds_generated = len(list(occupancy_clouds_dir.glob("sample_*.ply")))
    segmentation_clouds_generated = len(list(segmentation_clouds_dir.glob("sample_*.ply")))

    stage_gate = {
        "sample_count_matches_manifest": len(seeds) == expected_sample_count,
        "all_samples_exist": samples_generated == expected_sample_count,
        "crop_png_exists": crop_png_exists,
        "no_final_segmentation_masks_exported": not (output_dir / "segmentations").exists(),
        "no_final_depth_maps_exported": not (output_dir / "depths").exists(),
        "no_untransformed_clouds_exported": not (output_dir / "untransformed_clouds").exists(),
        "no_verification_3d_exported": not (output_dir / "verification_3D").exists(),
        "no_final_rgb_clouds_exported": not (point_clouds_dir / "rgb").exists(),
        "gt_package_complete": all((gt_out / name).exists() for name in gt_required_files),
        "shared_floor_present": (gt_out / common_floor_name).exists(),
        "gt_target_object_geometry_requirement_satisfied": bool(
            not include_gt_target_object_geometry
            or (all((gt_out / name).exists() for name in gt_target_files) and len(target_bbox_floor) > 0)
        ),
        "all_sample_occupancy_clouds_exist": occupancy_clouds_generated == expected_sample_count,
        "all_sample_segmentation_clouds_exist": segmentation_clouds_generated == expected_sample_count,
        "coordinate_transforms_compose": bool(coord_meta["rotation_checks"]["is_rotation_well_formed"]),
        "search_volume_present": bool(len(planner_polygon) >= 3 and planner_polygon_area > 0.0),
        "robot_feasible_volume_non_empty": robot_feasible,
    }
    if expected_sample_count == 8:
        stage_gate.update(
            {
                "all_8_samples_exist": stage_gate["all_samples_exist"],
                "all_8_sample_occupancy_clouds_exist": stage_gate["all_sample_occupancy_clouds_exist"],
                "all_8_sample_segmentation_clouds_exist": stage_gate["all_sample_segmentation_clouds_exist"],
            }
        )
    stage_gate["pass"] = all(stage_gate.values())
    stage_gate["quality_metrics"] = {
        "search_polygon_inside_relaxed_frustum_ratio": search_polygon_inside_relaxed_frustum_ratio,
        "occupancy_points_in_belief_volume_ratio": occupancy_planning_ratio,
        "semantic_points_in_belief_volume_ratio": planning_ratio,
        "origin_inside_polygon": origin_inside_polygon,
        "floor_min_y_m": float(sv_min[1]),
        "thresholds": {
            "search_polygon_inside_relaxed_frustum_ratio": 0.99,
            "occupancy_points_in_belief_volume_ratio": 0.985,
            "semantic_points_in_belief_volume_ratio": 0.95,
            "floor_min_y_m_min": -1e-6,
        },
        "note": (
            "These ratios are diagnostic: they describe how well the belief search volume "
            "covers the occupancy / semantic / GT clouds. They are not part of the structural "
            "stage_gate.pass; the only review-worthy benchmark failure is n_detected == 0 "
            "(the target object never appears in any sample)."
        ),
    }

    verification = {
        "output_kind": output_kind,
        "gt_target_object_geometry_required": include_gt_target_object_geometry,
        "task_id": task_id,
        "sample_count_contract": {
            "expected_sample_count": expected_sample_count,
            "manifest_nsamples": manifest.get("nsamples"),
            "seed_count": len(seeds),
            "samples_generated": samples_generated,
            "segmentations_generated": segmentations_generated,
            "depth_maps_generated": depth_maps_generated,
            "rgb_clouds_generated": rgb_clouds_generated,
            "occupancy_clouds_generated": occupancy_clouds_generated,
            "segmentation_clouds_generated": segmentation_clouds_generated,
        },
        "vlm_gating_verification": {
            "parseable": vlm_parseable,
            "task_object_decision_present": vlm_has_decision,
            "confidence_score_present": vlm_has_score,
            "threshold_recorded": vlm_has_threshold,
            "prompt_metadata_fallback_valid": vlm_prompt_metadata_available,
            "valid_or_prompt_fallback": vlm_gate_or_prompt_valid,
            "nonblocking_package_check": True,
            "nonblocking_reason": vlm_gate_nonblocking_reason,
            "final_yes_no_gate": vlm_final_gate,
            "negative_gate_under_small_threshold_accepted": bool(score_based_gate_no),
        },
        "nonblocking_audit_checks": {
            "vlm_gating_valid_parseable": vlm_gate_or_prompt_valid,
        },
        "expansion_contract": {
            "side": side,
            "expand_left": exp_left,
            "expand_right": exp_right,
            "expected": {"left": 512, "right": 512},
            "pass": bool(side_ok),
        },
        "vlm_gate_small_threshold": vlm_outputs["small_threshold_test"],
        "coordinate_transform_checks": coord_meta["rotation_checks"],
        "coordinate_system_consistency": {
            "sample_clouds_share_floor_frame": all(r["n_points_floor"] > 0 for r in sample_records),
            "gt_point_cloud_floor_frame_available": len(gt_pf_bounds) > 0,
            "camera_to_camera0_valid": True,
            "camera0_to_gt_floor_valid": bool(coord_meta["rotation_checks"]["is_rotation_well_formed"]),
            "composed_chain_checked": True,
        },
        "sample_point_cloud_outputs": {
            "metadata": "metadata/point_clouds.json",
            "legacy_metadata_alias": "metadata/sample_point_clouds.json",
            "rgb_clouds_directory": None,
            "occupancy_clouds_directory": "point_clouds/occupancy",
            "segmentation_clouds_directory": "point_clouds/segmentations",
            "rgb_files_generated": rgb_clouds_generated,
            "occupancy_files_generated": occupancy_clouds_generated,
            "segmentation_files_generated": segmentation_clouds_generated,
            "sample_handoff_floor_cleanup": {
                "coordinate_frame": "floor_frame",
                "applies_to": ["point_clouds/occupancy", "point_clouds/segmentations"],
                "rule": "remove sample floor pixels semantically; do not apply a height cutoff to object-contact geometry",
                "canonical_floor_source": "GT_package/common_floor_for_samples_and_GT.ply",
            },
            "nonempty_segmentation_clouds": sum(
                1 for r in sample_records if r.get("n_segmentation_points_handoff", 0) > 0
            ),
            "empty_segmentation_clouds_are_valid": True,
            "note": (
                "Empty segmentation clouds mean FLUX/SegFormer did not produce the benchmark object "
                "for that sample; the file is still emitted to preserve one-to-one indexing."
            ),
        },
        "gt_target_object_geometry": (
            {
                "required": True,
                "metadata": "GT_package/GT_target_object_metadata.json",
                "point_cloud": "GT_package/GT_target_object_point_cloud.ply",
                "bbox_edges": "GT_package/GT_target_object_bbox.ply",
                "combined_points_and_bbox": "GT_package/GT_target_object_points_and_bbox.ply",
                "n_target_object_points": int(len(target_points_floor)),
                "n_bbox_edge_points": int(len(target_bbox_floor)),
                "coordinate_frame": "floor_frame",
            }
            if include_gt_target_object_geometry
            else {
                "required": False,
                "status": "not_applicable_for_no_object_crop_contract",
                "note": "No-object/crop branch has no query target and therefore does not export GT target bbox.",
            }
        ),
        "floor_alignment_checks": {
            "gt_anchor_floor_min_y_m": floor_min_y,
            "gt_anchor_points_with_y_ge_neg0p10_ratio": floor_pct_nonneg,
            "camera_origin_floor_y_m": float(cam_origin_floor[1]),
            "camera_height_above_floor_m": float(transforms.get("camera_height_above_floor_m", 0.0)),
            "floor_normal_consistent": bool(coord_meta["rotation_checks"]["is_rotation_well_formed"]),
            "shared_floor_file": f"GT_package/{common_floor_name}",
        },
        "search_volume_checks": {
            **search_doc["coverage_checks"],
            "sample_occupancy_inside_belief_volume_ratios": sample_cloud_inside_ratios,
            "sample_relevant_semantic_inside_belief_volume_ratios": sample_relevant_inside_ratios,
            "gt_anchor_inside_belief_volume_ratio": gt_inside_ratio,
            "far_plane_m": search_doc["far_plane_m"],
            "frame": "floor",
        },
        "robot_feasibility": search_doc["robot_feasibility"],
        "verification_3d_outputs": None,
        "stage_gate": stage_gate,
    }
    _save_json(meta_dir / "stage_gate_report.json", verification)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description="Export smoke_test contract bundle")
    parser.add_argument("--task", required=True, help="Ablation task dir (contains manifest.json)")
    parser.add_argument("--output", required=True, help="Output smoke_test directory")
    parser.add_argument(
        "--planner-package",
        default=None,
        help="Existing planner package directory (if omitted, it will be built)",
    )
    parser.add_argument("--small-gate-threshold", type=float, default=0.05)
    parser.add_argument("--robot-clearance-m", type=float, default=0.20)
    parser.add_argument("--morph-iterations", type=int, default=2)
    args = parser.parse_args()

    verification = export_contract(
        task_dir=Path(args.task),
        output_dir=Path(args.output),
        planner_package_dir=Path(args.planner_package) if args.planner_package else None,
        small_gate_threshold=float(args.small_gate_threshold),
        robot_clearance_m=float(args.robot_clearance_m),
        morph_iterations=int(args.morph_iterations),
    )
    print(json.dumps({"status": "ok", "verification": verification}, indent=2))


if __name__ == "__main__":
    main()
