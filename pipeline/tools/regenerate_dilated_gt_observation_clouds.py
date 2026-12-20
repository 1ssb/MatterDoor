#!/usr/bin/env python3
"""Build sidecar GT observation cleanup and geometry-audit outputs.

This tool is intentionally conservative for shared handoff packages:

- originals are left untouched by default;
- cleaned clouds are written under a sidecar root;
- the GT crop/object observation region is dilated before unprojection;
- crop/depth geometry is audited before the outputs are marked planner-ready.

The depth correction path is also conservative. DepthPro is expected to be
metric, so an optional reference crop depth can only apply a bounded affine
correction ``d_ref ~= scale * d_depthpro + offset``. Implausible corrections are
reported as invalid instead of silently rewriting geometry.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from contextlib import suppress
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
GT_OBSERVATION_FLOOR_REMOVAL_BAND_M = 0.05


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def floor_to_review_frame(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    out = np.empty_like(points, dtype=np.float32)
    out[:, 0] = points[:, 0]
    out[:, 1] = -points[:, 2]
    out[:, 2] = points[:, 1]
    return out


def review_to_floor_frame(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    out = np.empty_like(points, dtype=np.float32)
    out[:, 0] = points[:, 0]
    out[:, 1] = points[:, 2]
    out[:, 2] = -points[:, 1]
    return out


def unproject(depth: np.ndarray, K: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask & np.isfinite(depth) & (depth > 0.1) & (depth < 50.0)
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32)
    rows, cols = np.where(valid)
    z = depth[rows, cols].astype(np.float32)
    x = (cols.astype(np.float32) - float(K[0, 2])) * z / float(K[0, 0])
    y = (rows.astype(np.float32) - float(K[1, 2])) * z / float(K[1, 1])
    return np.stack([x, y, z], axis=1).astype(np.float32)


def camera_to_floor(points: np.ndarray, T_floor_from_camera: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    homog = np.column_stack([points, np.ones(len(points), dtype=np.float32)])
    return (T_floor_from_camera @ homog.T).T[:, :3].astype(np.float32)


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3).astype(np.float32)
    voxel = max(float(voxel_size), 1e-4)
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    counts = np.bincount(inverse).astype(np.float64)
    np.add.at(sums, inverse, points.astype(np.float64))
    return (sums / counts[:, None]).astype(np.float32)


def statistical_outlier_filter(points: np.ndarray, neighbors: int, std_ratio: float, min_points: int) -> tuple[np.ndarray, dict[str, Any]]:
    stats: dict[str, Any] = {"neighbors": int(neighbors), "std_ratio": float(std_ratio), "min_points_for_sor": int(min_points)}
    if len(points) < min_points or len(points) <= neighbors + 2:
        stats.update({"n_after_sor": int(len(points)), "n_sor_removed": 0, "threshold_mean_distance_m": None})
        return points, stats
    k = min(int(neighbors) + 1, len(points))
    distances, _ = cKDTree(points).query(points, k=k, workers=1)
    neighbor_distances = distances[:, 1:] if distances.ndim == 2 else distances.reshape(-1, 1)
    mean_distances = neighbor_distances.mean(axis=1)
    finite = np.isfinite(mean_distances)
    if not finite.any():
        stats.update({"n_after_sor": 0, "n_sor_removed": int(len(points)), "threshold_mean_distance_m": None})
        return points[:0], stats
    mu = float(mean_distances[finite].mean())
    sigma = float(mean_distances[finite].std())
    threshold = mu + float(std_ratio) * sigma
    keep = finite & (mean_distances <= threshold)
    out = points[keep]
    stats.update(
        {
            "mean_neighbor_distance_m": mu,
            "std_neighbor_distance_m": sigma,
            "threshold_mean_distance_m": threshold,
            "n_after_sor": int(len(out)),
            "n_sor_removed": int(len(points) - len(out)),
        }
    )
    return out.astype(np.float32), stats


def clean_points(points: np.ndarray, *, floor_band_m: float, voxel_size_m: float, neighbors: int, std_ratio: float, max_points: int) -> tuple[np.ndarray, dict[str, Any]]:
    stats: dict[str, Any] = {
        "policy": "dilated_crop_mask_unprojection_then_floor_band_voxel_sor_cap",
        "floor_band_m": float(floor_band_m),
        "voxel_size_m": float(voxel_size_m),
        "neighbors": int(neighbors),
        "std_ratio": float(std_ratio),
        "max_points": int(max_points),
        "n_input": int(len(points)),
    }
    if len(points) == 0:
        stats.update({"n_after_finite": 0, "n_after_floor_band": 0, "n_after_voxel": 0, "n_output": 0})
        return points.reshape(0, 3).astype(np.float32), stats
    pts = points[np.isfinite(points).all(axis=1)]
    stats["n_after_finite"] = int(len(pts))
    pts = pts[pts[:, 1] > float(floor_band_m)] if floor_band_m > 0 else pts[pts[:, 1] >= 0]
    stats["n_after_floor_band"] = int(len(pts))
    pts = voxel_downsample(pts, voxel_size_m)
    stats["n_after_voxel"] = int(len(pts))
    pts, sor = statistical_outlier_filter(pts, neighbors=neighbors, std_ratio=std_ratio, min_points=80)
    stats.update(sor)
    if max_points > 0 and len(pts) > max_points:
        step = int(math.ceil(len(pts) / max_points))
        pts = pts[::step][:max_points]
    stats["n_output"] = int(len(pts))
    return pts.astype(np.float32), stats


def write_xyz_ply_atomic(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.cleanup.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("end_header\n")
            for x, y, z in points:
                f.write(f"{float(x):.6f} {float(y):.6f} {float(z):.6f}\n")
        os.replace(tmp_name, path)
    except Exception:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise


def load_xyz_ply(path: Path, *, max_points: int | None = None) -> np.ndarray:
    points: list[tuple[float, float, float]] = []
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip() == "end_header":
                    break
            for line in f:
                fields = line.split()
                if len(fields) < 3:
                    continue
                try:
                    points.append((float(fields[0]), float(fields[1]), float(fields[2])))
                except ValueError:
                    continue
                if max_points is not None and len(points) >= max_points:
                    break
    except OSError:
        return np.zeros((0, 3), dtype=np.float32)
    if not points:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(points) == 0:
        return None
    finite = points[np.isfinite(points).all(axis=1)]
    if len(finite) == 0:
        return None
    return finite.min(axis=0), finite.max(axis=0)


def outside_bounds_fraction(points: np.ndarray, box: tuple[np.ndarray, np.ndarray] | None, margin_m: float) -> float | None:
    if box is None or len(points) == 0:
        return None
    lo, hi = box
    margin = float(margin_m)
    outside = np.any((points < (lo - margin)) | (points > (hi + margin)), axis=1)
    return float(outside.mean())


def nearest_distance_summary(query: np.ndarray, support: np.ndarray, *, support_voxel_size: float | None = None) -> dict[str, Any]:
    if support_voxel_size and len(support) > 0:
        support = voxel_downsample(support, support_voxel_size)
    if len(query) == 0 or len(support) == 0:
        return {"nearest_min_m": None, "nearest_mean_m": None, "nearest_p95_m": None, "fraction_within_1m": None}
    distances, _ = cKDTree(support).query(query, k=1, workers=1)
    return {
        "nearest_min_m": float(np.min(distances)),
        "nearest_mean_m": float(np.mean(distances)),
        "nearest_p95_m": float(np.percentile(distances, 95)),
        "fraction_within_1m": float(np.mean(distances <= 1.0)),
    }


def ransac_affine_depth(d_ref: np.ndarray, d_pred: np.ndarray, *, n_iter: int, inlier_thresh: float) -> tuple[float | None, float | None, int, float, int]:
    valid = (d_ref > 0) & (d_pred > 0) & np.isfinite(d_ref) & np.isfinite(d_pred)
    ref = d_ref[valid].astype(np.float32, copy=False)
    pred = d_pred[valid].astype(np.float32, copy=False)
    n_valid = int(len(ref))
    if n_valid < 10:
        return None, None, 0, float("inf"), n_valid
    rng = np.random.RandomState(42)
    idx = rng.choice(n_valid, size=(int(n_iter), 2), replace=True).astype(np.int64)
    same = idx[:, 0] == idx[:, 1]
    while same.any():
        idx[same, 1] = rng.choice(n_valid, size=int(same.sum()), replace=True).astype(np.int64)
        same = idx[:, 0] == idx[:, 1]
    pred_pairs = pred[idx]
    ref_pairs = ref[idx]
    denom = pred_pairs[:, 0] - pred_pairs[:, 1]
    ok = np.abs(denom) >= 1e-8
    scales = np.zeros(int(n_iter), dtype=np.float32)
    np.divide(ref_pairs[:, 0] - ref_pairs[:, 1], denom, out=scales, where=ok)
    offsets = np.where(ok, ref_pairs[:, 0] - scales * pred_pairs[:, 0], np.float32(0.0))
    ok &= scales > 0.0
    if not ok.any():
        return None, None, 0, float("inf"), n_valid
    scales = scales[ok]
    offsets = offsets[ok]
    screen_n = min(8000, n_valid)
    screen_idx = rng.choice(n_valid, size=screen_n, replace=False)
    ref_s = ref[screen_idx]
    pred_s = pred[screen_idx]
    best_i = 0
    best_n = -1
    for start in range(0, len(scales), 64):
        end = min(start + 64, len(scales))
        residual = np.abs(ref_s[None, :] - (scales[start:end, None] * pred_s[None, :] + offsets[start:end, None]))
        counts = (residual < float(inlier_thresh)).sum(axis=1)
        local = int(counts.argmax())
        if int(counts[local]) > best_n:
            best_n = int(counts[local])
            best_i = start + local
    scale = float(scales[best_i])
    offset = float(offsets[best_i])
    residual = np.abs(ref - (scale * pred + offset))
    inliers = residual < float(inlier_thresh)
    if int(inliers.sum()) >= 2:
        A = np.column_stack([pred[inliers], np.ones(int(inliers.sum()), dtype=np.float32)])
        scale, offset = np.linalg.lstsq(A, ref[inliers], rcond=None)[0]
        scale = float(scale)
        offset = float(offset)
        residual = np.abs(ref - (scale * pred + offset))
        inliers = residual < float(inlier_thresh)
    return scale, offset, int(inliers.sum()), float(np.median(residual[inliers])) if inliers.any() else float("inf"), n_valid


def depth_path_for_package(package_dir: Path, intermediate_root: Path) -> Path | None:
    task_id = package_dir.name
    candidates = [
        intermediate_root / "planner_packages" / "with_object" / f"{task_id}_e2e" / "gt_rgb_depthpro_depth.npy",
        intermediate_root / "planner_packages" / "with_object" / task_id / "model_space" / "gt" / "gt_rgb_depthpro_depth.npy",
    ]
    crop_id = str(load_json(package_dir / "metadata" / "final_package_index.json").get("crop_full_id") or "")
    if crop_id:
        candidates.extend(sorted((intermediate_root / "planner_packages" / "with_object").glob(f"{crop_id}*/*/gt_rgb_depthpro_depth.npy")))
        candidates.extend(sorted((intermediate_root / "planner_packages" / "with_object").glob(f"{crop_id}*/model_space/gt/gt_rgb_depthpro_depth.npy")))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def reference_depth_for_package(package_dir: Path, reference_depth_root: Path, cam: dict[str, Any]) -> Path | None:
    image_id = str(cam.get("image_id") or "")
    if image_id:
        for name in ("crop_depth.npy", "depth.npy", "image_depth.npy"):
            candidate = reference_depth_root / image_id / name
            if candidate.exists():
                return candidate
    return None


def reference_crop_depth(path: Path | None, crop_xyxy: list[int], crop_size: tuple[int, int], image_size: tuple[int, int] | None) -> tuple[np.ndarray | None, str]:
    if path is None:
        return None, "missing_reference_depth"
    try:
        depth = np.load(path).astype(np.float32)
    except Exception:
        return None, "unreadable_reference_depth"
    crop_w, crop_h = crop_size
    if depth.shape == (crop_h, crop_w):
        return depth, "reference_is_crop_depth"
    if image_size is not None and depth.shape == (image_size[1], image_size[0]):
        x0, y0, x1, y1 = crop_xyxy
        return depth[y0:y1, x0:x1], "reference_cropped_from_full_depth"
    return None, f"reference_shape_mismatch:{depth.shape}"


def fit_depth_correction(
    depth: np.ndarray,
    reference_crop: np.ndarray | None,
    crop_xyxy: list[int],
    *,
    scale_min: float,
    scale_max: float,
    offset_abs_max: float,
    n_iter: int,
    inlier_thresh_m: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    stats: dict[str, Any] = {
        "model": "d_ref = scale * d_depthpro + offset",
        "scale": 1.0,
        "offset_m": 0.0,
        "applied": False,
    }
    if reference_crop is None:
        stats["status"] = "no_reference_depth_identity"
        return depth, stats
    x0, y0, x1, y1 = crop_xyxy
    crop = depth[y0:y1, x0:x1]
    if crop.shape != reference_crop.shape:
        stats.update({"status": "crop_reference_shape_mismatch", "crop_shape": list(crop.shape), "reference_shape": list(reference_crop.shape)})
        return depth, stats
    scale, offset, n_inliers, residual_median, n_valid = ransac_affine_depth(reference_crop, crop, n_iter=n_iter, inlier_thresh=inlier_thresh_m)
    stats.update({"n_valid_overlap": n_valid, "n_inliers": n_inliers, "residual_median_m": residual_median})
    if scale is None or offset is None:
        stats["status"] = "ransac_failed"
        return depth, stats
    stats.update({"scale": float(scale), "offset_m": float(offset)})
    if not (float(scale_min) <= scale <= float(scale_max)):
        stats["status"] = "rejected_scale_out_of_bounds"
        return depth, stats
    if abs(offset) > float(offset_abs_max):
        stats["status"] = "rejected_offset_out_of_bounds"
        return depth, stats
    if n_inliers < max(50, int(0.01 * max(n_valid, 1))):
        stats["status"] = "rejected_too_few_inliers"
        return depth, stats
    corrected = (scale * depth + offset).astype(np.float32)
    stats.update({"status": "ok", "applied": True})
    return corrected, stats


def write_overlay(package_dir: Path, out_path: Path, crop_xyxy: list[int], dilation_px: int, image_size_hw: tuple[int, int]) -> str | None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    src = package_dir / "GT_package" / "GT_observation.png"
    if not src.exists():
        src = package_dir / "crop.png"
    if not src.exists():
        return None
    try:
        img = Image.open(src).convert("RGB")
    except OSError:
        return None
    h, w = image_size_hw
    sx = img.width / float(w) if w else 1.0
    sy = img.height / float(h) if h else 1.0
    x0, y0, x1, y1 = crop_xyxy
    dilated = [x0 - dilation_px, y0 - dilation_px, x1 + dilation_px, y1 + dilation_px]
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=(255, 255, 0), width=3)
    draw.rectangle([dilated[0] * sx, dilated[1] * sy, dilated[2] * sx, dilated[3] * sy], outline=(255, 64, 64), width=3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return str(out_path)


def package_output_dir(package_dir: Path, sidecar_root: Path, package_root: Path, in_place: bool) -> Path:
    if in_place:
        return package_dir
    try:
        rel = package_dir.relative_to(package_root)
    except ValueError:
        rel = Path(package_dir.name)
    return sidecar_root / rel


def planner_frame_inventory(package_dir: Path) -> list[Path]:
    rels: list[Path] = [
        Path("crop.ply"),
        Path("search_volume_belief_prism.ply"),
        Path("GT_package") / "mesh_oriented.ply",
        Path("GT_package") / "common_floor_for_samples_and_GT.ply",
        Path("GT_package") / "GT_target_object_point_cloud.ply",
        Path("GT_package") / "GT_target_object_bbox.ply",
        Path("GT_package") / "GT_target_object_points_and_bbox.ply",
    ]
    for subdir in ("occupancy", "segmentations"):
        cloud_dir = package_dir / "point_clouds" / subdir
        if cloud_dir.exists():
            rels.extend(path.relative_to(package_dir) for path in sorted(cloud_dir.glob("sample_*.ply")))
    return rels


def write_planner_frame_sidecar(package_dir: Path, out_dir: Path, *, obs_floor: np.ndarray, crop_floor: np.ndarray) -> dict[str, Any]:
    planner_root = out_dir / "planner_frame"
    written: list[str] = []
    skipped: list[str] = []

    generated = {
        Path("GT_package") / "GT_observation_unprojected_point_cloud.ply": obs_floor,
        Path("crop.ply"): crop_floor,
    }
    for rel, points in generated.items():
        write_xyz_ply_atomic(planner_root / rel, points)
        written.append(rel.as_posix())

    for rel in planner_frame_inventory(package_dir):
        if rel in generated:
            continue
        src = package_dir / rel
        if not src.exists():
            skipped.append(rel.as_posix())
            continue
        review_points = load_xyz_ply(src)
        floor_points = review_to_floor_frame(review_points)
        write_xyz_ply_atomic(planner_root / rel, floor_points)
        written.append(rel.as_posix())

    contract = {
        "canonical_frame": "floor_frame",
        "source_package_ply_frame": "review_handoff_frame",
        "transform_review_handoff_to_floor_frame": "floor = [x, z, -y] for each review-frame point [x, y, z]",
        "transform_floor_to_review_handoff_frame": "review = [x, -z, y] for each floor-frame point [x, y, z]",
        "planner_frame_root": str(planner_root),
        "written_clouds": written,
        "skipped_missing_clouds": skipped,
        "notes": "Planner-frame sidecar clouds are metric metres in floor_frame, with Y as height above the GT floor plane.",
    }
    save_json(planner_root / "frame_contract.json", contract)
    return contract


def process_package(args: tuple[str, dict[str, Any]]) -> list[dict[str, Any]]:
    package_dir = Path(args[0])
    cfg = args[1]
    intermediate_root = Path(cfg["intermediate_root"])
    package_root = Path(cfg["package_root"])
    sidecar_root = Path(cfg["sidecar_root"])
    reference_depth_root = Path(cfg["reference_depth_root"])
    dilation_px = int(cfg["dilation_px"])
    crop_extra_px = int(cfg["crop_extra_px"])

    cam = load_json(package_dir / "metadata" / "GT_camera.json")
    K = np.asarray(cam.get("K", []), dtype=np.float64)
    T_floor = np.asarray(cam.get("T_floor_from_camera", []), dtype=np.float64)
    crop_xyxy = [int(v) for v in cam.get("crop_xyxy", [])]
    image_size_raw = cam.get("image_size")
    image_size = tuple(int(v) for v in image_size_raw[:2]) if isinstance(image_size_raw, list) and len(image_size_raw) >= 2 else None
    crop_size_raw = cam.get("crop_size")
    crop_size = tuple(int(v) for v in crop_size_raw[:2]) if isinstance(crop_size_raw, list) and len(crop_size_raw) >= 2 else None
    depth_path = depth_path_for_package(package_dir, intermediate_root)
    if K.shape != (3, 3) or T_floor.shape != (4, 4) or len(crop_xyxy) != 4 or depth_path is None or crop_size is None:
        return [{"package": package_dir.name, "status": "missing_inputs", "depth_path": str(depth_path) if depth_path else ""}]

    depth = np.load(depth_path).astype(np.float32)
    h, w = depth.shape
    shape_status = "ok"
    if image_size is not None and depth.shape != (image_size[1], image_size[0]):
        shape_status = f"depth_shape_mismatch_expected_hw_{image_size[1]}x{image_size[0]}_got_{h}x{w}"
    x0, y0, x1, y1 = crop_xyxy
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    crop_xyxy = [x0, y0, x1, y1]

    ref_path = reference_depth_for_package(package_dir, reference_depth_root, cam)
    ref_crop, ref_status = reference_crop_depth(ref_path, crop_xyxy, crop_size, image_size)
    corrected_depth, depth_fit = fit_depth_correction(
        depth,
        ref_crop,
        crop_xyxy,
        scale_min=float(cfg["scale_min"]),
        scale_max=float(cfg["scale_max"]),
        offset_abs_max=float(cfg["offset_abs_max"]),
        n_iter=int(cfg["ransac_iter"]),
        inlier_thresh_m=float(cfg["ransac_inlier_thresh_m"]),
    )

    crop_mask = np.zeros((h, w), dtype=bool)
    crop_mask[y0:y1, x0:x1] = True
    if dilation_px > 0:
        structure = np.ones((2 * dilation_px + 1, 2 * dilation_px + 1), dtype=bool)
        dilated = ndimage.binary_dilation(crop_mask, structure=structure)
    else:
        dilated = crop_mask
    if crop_extra_px > 0:
        structure_crop = np.ones((2 * crop_extra_px + 1, 2 * crop_extra_px + 1), dtype=bool)
        crop_out_mask = ndimage.binary_dilation(crop_mask, structure=structure_crop)
    else:
        crop_out_mask = dilated

    crop_before_floor = camera_to_floor(unproject(corrected_depth, K, crop_mask), T_floor)
    obs_floor = camera_to_floor(unproject(corrected_depth, K, ~dilated), T_floor)
    crop_floor = camera_to_floor(unproject(corrected_depth, K, crop_out_mask), T_floor)
    obs_clean, obs_stats = clean_points(
        obs_floor,
        floor_band_m=GT_OBSERVATION_FLOOR_REMOVAL_BAND_M,
        voxel_size_m=0.04,
        neighbors=12,
        std_ratio=2.0,
        max_points=250_000,
    )
    crop_clean, crop_stats = clean_points(
        crop_floor,
        floor_band_m=0.0,
        voxel_size_m=0.04,
        neighbors=12,
        std_ratio=2.0,
        max_points=250_000,
    )
    obs_review = floor_to_review_frame(obs_clean)
    crop_review = floor_to_review_frame(crop_clean)

    room_points_review = load_xyz_ply(package_dir / "GT_package" / "mesh_oriented.ply", max_points=int(cfg["max_room_points"]))
    if len(room_points_review) == 0:
        room_points_review = load_xyz_ply(package_dir / "GT_package" / "common_floor_for_samples_and_GT.ply", max_points=int(cfg["max_room_points"]))
    room_points_floor = review_to_floor_frame(room_points_review)
    room_bounds_floor = bounds(room_points_floor)
    target_points_review = load_xyz_ply(package_dir / "GT_package" / "GT_target_object_point_cloud.ply")
    target_points_floor = review_to_floor_frame(target_points_review)
    semantic_points: list[np.ndarray] = []
    for seg_path in sorted((package_dir / "point_clouds" / "segmentations").glob("sample_*.ply")):
        pts = load_xyz_ply(seg_path)
        if len(pts) > 0:
            semantic_points.append(review_to_floor_frame(pts))
    semantic_union_floor = np.concatenate(semantic_points, axis=0) if semantic_points else np.zeros((0, 3), dtype=np.float32)

    outside_room_fraction = outside_bounds_fraction(obs_clean, room_bounds_floor, float(cfg["room_bounds_margin_m"]))
    target_to_semantic = nearest_distance_summary(target_points_floor, semantic_union_floor, support_voxel_size=0.05)
    semantic_to_target = nearest_distance_summary(semantic_union_floor, target_points_floor, support_voxel_size=0.03)
    target_centroid = target_points_floor.mean(axis=0).tolist() if len(target_points_floor) else None
    semantic_centroid = semantic_union_floor.mean(axis=0).tolist() if len(semantic_union_floor) else None
    target_distance = semantic_to_target["nearest_mean_m"]
    planner_ready = (
        outside_room_fraction is not None
        and outside_room_fraction <= float(cfg["max_outside_room_fraction"])
        and target_distance is not None
        and target_distance <= float(cfg["max_target_distance_m"])
    )
    geometry_status = "ok" if planner_ready else "invalid_geometry"
    if shape_status != "ok":
        geometry_status = "invalid_depth_shape"
    if str(depth_fit.get("status", "")).startswith("rejected") or depth_fit.get("status") == "ransac_failed":
        geometry_status = "invalid_depth_affine"

    out_dir = package_output_dir(package_dir, sidecar_root, package_root, bool(cfg["in_place"]))
    obs_path = out_dir / "GT_package" / "GT_observation_unprojected_point_cloud.ply"
    crop_path = out_dir / "crop.ply"
    should_write_clouds = bool(cfg["write_invalid_clouds"]) or geometry_status == "ok" or depth_fit.get("status") == "no_reference_depth_identity"
    if should_write_clouds:
        write_xyz_ply_atomic(obs_path, obs_review)
        write_xyz_ply_atomic(crop_path, crop_review)

    overlay_path = None
    if bool(cfg["write_overlays"]):
        overlay_path = write_overlay(package_dir, out_dir / "diagnostics" / "crop_dilation_overlay.png", crop_xyxy, dilation_px, (h, w))

    planner_frame_contract = None
    if bool(cfg["write_planner_frame_clouds"]):
        planner_frame_contract = write_planner_frame_sidecar(package_dir, out_dir, obs_floor=obs_clean, crop_floor=crop_clean)

    diagnostics = {
        "policy": "sidecar_conservative_gt_crop_dilation_with_geometry_gate",
        "planner_canonical_frame": "floor_frame",
        "source_package_ply_frame": "review_handoff_frame",
        "source_to_planner_frame_transform": "floor = [x, z, -y] from review-frame [x, y, z]",
        "source_package": str(package_dir),
        "sidecar_package": str(out_dir),
        "in_place": bool(cfg["in_place"]),
        "status": geometry_status,
        "planner_ready": bool(planner_ready),
        "depth_path": str(depth_path),
        "reference_depth_path": str(ref_path) if ref_path else None,
        "reference_depth_status": ref_status,
        "depth_shape_status": shape_status,
        "depth_affine": depth_fit,
        "crop_xyxy": crop_xyxy,
        "dilation_px": dilation_px,
        "crop_extra_px": crop_extra_px,
        "image_size_hw": [h, w],
        "original_crop_pixels": int(crop_mask.sum()),
        "dilated_unobserved_pixels": int(dilated.sum()),
        "crop_output_pixels": int(crop_out_mask.sum()),
        "gt_object_region_point_count_before_dilation": int(len(crop_before_floor)),
        "gt_object_region_point_count_after_dilation": int(len(crop_floor)),
        "gt_observation_stats": obs_stats,
        "crop_stats": crop_stats,
        "room_bounds_margin_m": float(cfg["room_bounds_margin_m"]),
        "gt_observation_outside_room_fraction": outside_room_fraction,
        "target_point_count": int(len(target_points_floor)),
        "semantic_sample_point_count": int(len(semantic_union_floor)),
        "cleaned_gt_target_centroid_floor_xyz": target_centroid,
        "semantic_sample_centroid_floor_xyz": semantic_centroid,
        "target_to_semantic_distance": target_to_semantic,
        "semantic_to_target_distance": semantic_to_target,
        "max_outside_room_fraction": float(cfg["max_outside_room_fraction"]),
        "max_target_distance_m": float(cfg["max_target_distance_m"]),
        "overlay_path": overlay_path,
        "planner_frame_contract": planner_frame_contract,
        "wrote_clouds": bool(should_write_clouds),
        "outputs": {
            "gt_observation_point_cloud": str(obs_path) if should_write_clouds else None,
            "crop_point_cloud": str(crop_path) if should_write_clouds else None,
            "planner_frame_root": str(out_dir / "planner_frame") if planner_frame_contract else None,
            "diagnostics": str(out_dir / "metadata" / "gt_observation_cleanup_diagnostics.json"),
        },
    }
    save_json(out_dir / "metadata" / "gt_observation_cleanup_diagnostics.json", diagnostics)

    flat = {
        "package": package_dir.name,
        "status": geometry_status,
        "planner_ready": bool(planner_ready),
        "sidecar_package": str(out_dir),
        "depth_path": str(depth_path),
        "reference_depth_path": str(ref_path) if ref_path else "",
        "reference_depth_status": ref_status,
        "depth_shape_status": shape_status,
        "depth_affine_status": depth_fit.get("status"),
        "affine_scale": depth_fit.get("scale"),
        "affine_offset_m": depth_fit.get("offset_m"),
        "affine_n_inliers": depth_fit.get("n_inliers"),
        "affine_residual_median_m": depth_fit.get("residual_median_m"),
        "dilation_px": dilation_px,
        "crop_extra_px": crop_extra_px,
        "gt_object_region_point_count_before_dilation": int(len(crop_before_floor)),
        "gt_object_region_point_count_after_dilation": int(len(crop_floor)),
        "gt_observation_outside_room_fraction": outside_room_fraction,
        "target_point_count": int(len(target_points_floor)),
        "semantic_sample_point_count": int(len(semantic_union_floor)),
        "semantic_to_target_nearest_mean_m": semantic_to_target["nearest_mean_m"],
        "semantic_to_target_nearest_p95_m": semantic_to_target["nearest_p95_m"],
        "semantic_points_within_1m_of_target_fraction": semantic_to_target["fraction_within_1m"],
        "wrote_planner_frame_clouds": bool(planner_frame_contract),
        "wrote_clouds": bool(should_write_clouds),
        "diagnostics_path": str(out_dir / "metadata" / "gt_observation_cleanup_diagnostics.json"),
    }
    return [flat]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path("shared/packages/with_GT"))
    parser.add_argument("--intermediate-root", type=Path, default=Path("outputs/full_benchmark_intermediates"))
    parser.add_argument("--reference-depth-root", type=Path, default=Path("benchmark/data/gt_package"))
    parser.add_argument("--sidecar-root", type=Path, default=Path("shared/gt_observation_cleanup_sidecars"))
    parser.add_argument("--dilation-px", type=int, default=64)
    parser.add_argument("--crop-extra-px", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-packages", type=int, default=None, help="Process only the first N sorted packages after filtering.")
    parser.add_argument("--package-name", action="append", default=None, help="Process one exact package directory name. May be passed more than once.")
    parser.add_argument("--manifest", type=Path, default=Path("shared/gt_observation_cleanup_sidecars/manifest.csv"))
    parser.add_argument("--write-overlays", action="store_true")
    parser.add_argument("--write-invalid-clouds", action="store_true")
    parser.add_argument("--write-planner-frame-clouds", action="store_true", help="Write a planner_frame/ sidecar tree with all core/sample clouds converted to floor_frame.")
    parser.add_argument("--in-place", action="store_true", help="Compatibility mode: write clouds back into the package directory.")
    parser.add_argument("--scale-min", type=float, default=0.5)
    parser.add_argument("--scale-max", type=float, default=1.5)
    parser.add_argument("--offset-abs-max", type=float, default=2.0)
    parser.add_argument("--ransac-iter", type=int, default=2000)
    parser.add_argument("--ransac-inlier-thresh-m", type=float, default=0.20)
    parser.add_argument("--room-bounds-margin-m", type=float, default=0.50)
    parser.add_argument("--max-outside-room-fraction", type=float, default=0.05)
    parser.add_argument("--max-target-distance-m", type=float, default=1.0)
    parser.add_argument("--max-room-points", type=int, default=300000)
    args = parser.parse_args()

    packages = sorted(p for p in args.package_root.iterdir() if p.is_dir())
    if args.package_name:
        requested = set(args.package_name)
        packages = [p for p in packages if p.name in requested]
        missing = sorted(requested - {p.name for p in packages})
        if missing:
            parser.error(f"--package-name not found under {args.package_root}: {', '.join(missing)}")
    if args.limit_packages is not None:
        if args.limit_packages < 0:
            parser.error("--limit-packages must be non-negative")
        packages = packages[: args.limit_packages]
    cfg = {
        "package_root": str(args.package_root),
        "intermediate_root": str(args.intermediate_root),
        "reference_depth_root": str(args.reference_depth_root),
        "sidecar_root": str(args.sidecar_root),
        "dilation_px": args.dilation_px,
        "crop_extra_px": args.crop_extra_px,
        "write_overlays": args.write_overlays,
        "write_invalid_clouds": args.write_invalid_clouds,
        "write_planner_frame_clouds": args.write_planner_frame_clouds,
        "in_place": args.in_place,
        "scale_min": args.scale_min,
        "scale_max": args.scale_max,
        "offset_abs_max": args.offset_abs_max,
        "ransac_iter": args.ransac_iter,
        "ransac_inlier_thresh_m": args.ransac_inlier_thresh_m,
        "room_bounds_margin_m": args.room_bounds_margin_m,
        "max_outside_room_fraction": args.max_outside_room_fraction,
        "max_target_distance_m": args.max_target_distance_m,
        "max_room_points": args.max_room_points,
    }
    work = [(str(p), cfg) for p in packages]
    rows: list[dict[str, Any]] = []
    if args.workers <= 1:
        for item in work:
            rows.extend(process_package(item))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for fut in as_completed(pool.submit(process_package, item) for item in work):
                rows.extend(fut.result())

    fields = sorted({k for row in rows for k in row})
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "packages": len(packages),
                "rows": len(rows),
                "manifest": str(args.manifest),
                "failures": sum(1 for r in rows if r.get("status") != "ok"),
                "sidecar_root": str(args.sidecar_root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
