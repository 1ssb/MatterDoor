#!/usr/bin/env python3
"""End-to-end 3D pipeline: single task → compact package.

Takes an existing ablation task (with gen images, seg masks, depth maps)
and produces full 3D reconstruction:

  1. Load GT camera intrinsics + DepthPro depth for the GT RGB image
  2. For each detected sample:
     a. Load predicted depth (DepthPro)
     b. Use sample DepthPro depth directly, with the crop region removed
     c. Unproject expansion region → 3D points (camera frame)
     d. Unproject semantic mask → labeled 3D points
  3. Unproject GT RGB DepthPro crop → anchor point cloud
  4. Transform all points: camera → floor frame (Y=0 is floor)
  5. Compute search volume floor (axis-aligned bounding box of occupied voxels)
  6. Save compact package with ALL intermediates

Usage:
    python tools/e2e_3d_pipeline.py \\
        --task outputs/ablation_5task/mJXqzFtmKg4_bc13627aa65040738b1d971e11162023_i1_1__chair__left \\
        --output outputs/e2e_pipeline_test
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


# ── RANSAC affine depth correction ───────────────────────────────────


def ransac_affine_depth(d_gt, d_pred, n_iter=2000, inlier_thresh=0.15):
    """RANSAC: d_gt = s * d_pred + t  on valid overlapping pixels.

    Returns (s, t, inlier_mask, n_inliers, residual_median).

    Two-stage: 2000 hypotheses are scored on a fixed-size pixel subsample
    (~8k of the ~270k valid pixels), top-K are re-scored on full data, the
    winner gets a least-squares refit on all inliers. Pair selection uses
    one-shot draw-with-redraw rather than per-pair replace=False; for N >> 2
    this is statistically equivalent. The least-squares refit dominates the
    final (s, t), so screening yields ~99.97% inlier-mask agreement with the
    unvectorized reference implementation while running ~20-30x faster.
    """
    valid = (d_gt > 0) & (d_pred > 0) & np.isfinite(d_gt) & np.isfinite(d_pred)
    gt = d_gt[valid].astype(np.float32, copy=False)
    pr = d_pred[valid].astype(np.float32, copy=False)
    N = len(gt)

    if N < 10:
        return None, None, None, 0, float("inf")

    rng = np.random.RandomState(42)
    idx = rng.choice(N, size=(n_iter, 2), replace=True).astype(np.int64)
    same = idx[:, 0] == idx[:, 1]
    while same.any():
        idx[same, 1] = rng.choice(N, size=int(same.sum()), replace=True).astype(np.int64)
        same = idx[:, 0] == idx[:, 1]

    p_pairs = pr[idx]
    g_pairs = gt[idx]
    denom = p_pairs[:, 0] - p_pairs[:, 1]
    has_denom = np.abs(denom) >= 1e-8
    s_all = np.zeros(n_iter, dtype=np.float32)
    np.divide(g_pairs[:, 0] - g_pairs[:, 1], denom, out=s_all, where=has_denom)
    t_all = np.where(has_denom, g_pairs[:, 0] - s_all * p_pairs[:, 0], np.float32(0.0))
    valid_iter = has_denom & (s_all >= 0.1)

    best_s, best_t = 1.0, 0.0
    s_v = s_all[valid_iter]
    t_v = t_all[valid_iter]
    if len(s_v) > 0:
        # Stage 1: rank hypotheses by inlier count on an 8k-pixel subsample.
        screen_n = min(8000, N)
        screen_idx = rng.choice(N, size=screen_n, replace=False)
        gt_s = gt[screen_idx]
        pr_s = pr[screen_idx]
        thr = np.float32(inlier_thresh)
        pred_s = s_v[:, None] * pr_s[None, :] + t_v[:, None]
        n_in_screen = (np.abs(gt_s[None, :] - pred_s) < thr).sum(axis=1)

        # Stage 2: re-score top-K on full data; pick the true best.
        K = min(64, len(s_v))
        top = np.argpartition(-n_in_screen, K - 1)[:K]
        s_top = s_v[top]
        t_top = t_v[top]
        best_n = -1
        for st in range(0, K, 64):
            en = min(st + 64, K)
            pred_full = s_top[st:en, None] * pr[None, :] + t_top[st:en, None]
            n_in_full = (np.abs(gt[None, :] - pred_full) < thr).sum(axis=1)
            li = int(n_in_full.argmax())
            if int(n_in_full[li]) > best_n:
                best_n = int(n_in_full[li])
                best_s = float(s_top[st + li])
                best_t = float(t_top[st + li])

    # Refit on all inliers
    residuals = np.abs(gt - (best_s * pr + best_t))
    inlier_mask_flat = residuals < inlier_thresh
    if inlier_mask_flat.sum() >= 2:
        A = np.column_stack([pr[inlier_mask_flat], np.ones(inlier_mask_flat.sum())])
        result = np.linalg.lstsq(A, gt[inlier_mask_flat], rcond=None)
        best_s, best_t = result[0]

    # Final residuals
    final_res = np.abs(gt - (best_s * pr + best_t))
    inlier_final = final_res < inlier_thresh

    # Build full-size inlier mask
    full_inlier = np.zeros_like(d_gt, dtype=bool)
    full_inlier[valid] = inlier_final

    return (
        float(best_s),
        float(best_t),
        full_inlier,
        int(inlier_final.sum()),
        float(np.median(final_res[inlier_final])) if inlier_final.any() else float("inf"),
    )


# ── Unprojection ─────────────────────────────────────────────────────


def unproject(depth, fx, fy, cx, cy, mask=None):
    """Unproject depth map → (N, 3) point cloud in camera frame.

    Args:
        depth: (H, W) depth in metres
        fx, fy, cx, cy: intrinsic parameters
        mask: optional (H, W) bool — only unproject True pixels

    Returns:
        points (N, 3), pixel_coords (N, 2) as (row, col)
    """
    H, W = depth.shape
    valid = (depth > 0) & np.isfinite(depth)
    if mask is not None:
        valid &= mask

    rows, cols = np.where(valid)
    d = depth[rows, cols]

    x = (cols - cx) / fx * d
    y = (rows - cy) / fy * d
    z = d

    points = np.column_stack([x, y, z])
    pixel_coords = np.column_stack([rows, cols])
    return points, pixel_coords


def _origin_corrected_floor_transform(T_floor_from_camera, camera_height):
    """Keep floor orientation but put (0,0,0) on the floor below the camera."""
    T = np.array(T_floor_from_camera, dtype=np.float64).copy()
    T[:3, 3] = np.array([0.0, float(camera_height), 0.0], dtype=np.float64)
    return T


def _run_depthpro_rgb(image_path, K, output_dir, prefix):
    """Run DepthPro on an RGB image using Matterport focal metadata."""
    import torch

    from src.depth_pro.get_depth import DepthEstimator

    out_npy = output_dir / f"{prefix}_depthpro_depth.npy"
    out_png = output_dir / f"{prefix}_depthpro_depth.png"
    if out_npy.exists():
        return np.load(out_npy), {"source": "cached_depthpro", "path": str(out_npy)}

    image = Image.open(image_path).convert("RGB")
    focal = float((float(K[0, 0]) + float(K[1, 1])) / 2.0)
    estimator = DepthEstimator(device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), use_half=True)
    result = estimator.process_batch(
        [image],
        _DEPTH_INTERPOLATION_MODE="bilinear",
        FOCAL_LENGTH=focal,
        _NEAR_PLANE=0.1,
        _FAR_PLANE=50.0,
        use_custom_focal=True,
    )[0]
    depth = np.asarray(result["depth"], dtype=np.float32)
    np.save(out_npy, depth)
    d_min = float(np.nanmin(depth))
    d_max = float(np.nanmax(depth))
    d_vis = ((depth - d_min) / (d_max - d_min + 1e-8) * 255).astype(np.uint8)
    Image.fromarray(d_vis).save(out_png)
    return depth, {
        "source": "depthpro_full_rgb",
        "image": str(image_path),
        "depth_npy": str(out_npy),
        "depth_png": str(out_png),
        "focal_px": focal,
    }


# ── Voxelisation ─────────────────────────────────────────────────────


def voxelise(points, voxel_size=0.05):
    """Voxelise points → occupied voxel indices and grid bounds.

    Uses ``np.floor`` so each voxel spans ``[k*v, (k+1)*v)`` — correct
    for negative coordinates (unlike integer truncation toward zero).

    Returns:
        voxel_indices: (M, 3) integer indices
        origin: (3,) world coordinate of voxel (0,0,0)
        voxel_size: float
    """
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(3), voxel_size

    origin = points.min(axis=0)
    indices = np.floor((points - origin) / voxel_size).astype(np.int64)

    # Unique voxels
    unique_voxels = np.unique(indices, axis=0)
    return unique_voxels, origin, voxel_size


# ── Planner search volume (frustum-floor polygon) ───────────────────


def _build_planner_search_volume(
    *,
    support_points_floor,
    max_sample_y_m,
    support_voxel_size_m=0.05,
    angular_bin_deg=1.0,
):
    """Planner footprint optimized over the union of all cleaned sample support.

    We project the union of all occupancy support points onto the floor (XZ),
    voxel-deduplicate them, then build a star polygon from the camera-floor
    origin by taking the farthest supported radius in small angular bins.
    This stays affine along the floor, preserves ray support, and is much
    tighter than a single max-depth frustum wedge.
    """
    pts = np.asarray(support_points_floor, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)] if len(pts) else np.zeros((0, 3), dtype=np.float64)
    pts = pts[pts[:, 1] >= -1e-6] if len(pts) else pts

    polygon_xz: list[list[float]] = []
    polygon_area = 0.0
    if len(pts) > 0:
        xz = pts[:, [0, 2]]
        voxel = float(max(1e-3, support_voxel_size_m))
        keys = np.floor(xz / voxel).astype(np.int32)
        unique_keys = np.unique(keys, axis=0)
        xz = (unique_keys.astype(np.float64) + 0.5) * voxel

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
                x = polygon[:, 0]
                z = polygon[:, 1]
                polygon_area = abs(0.5 * float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)))

    ceiling_m = min(3.0, max(1.35, float(max_sample_y_m) + 0.20))

    if polygon_xz:
        poly = np.array(polygon_xz, dtype=np.float64)
        x_min, z_min = float(poly[:, 0].min()), float(poly[:, 1].min())
        x_max, z_max = float(poly[:, 0].max()), float(poly[:, 1].max())
        aabb_min = [x_min, 0.0, z_min]
        aabb_max = [x_max, ceiling_m, z_max]
    else:
        aabb_min = [0.0, 0.0, 0.0]
        aabb_max = [0.0, 0.0, 0.0]

    aabb_extent = [aabb_max[i] - aabb_min[i] for i in range(3)]
    aabb_center = [(aabb_max[i] + aabb_min[i]) * 0.5 for i in range(3)]
    volume_m3 = float(polygon_area * (aabb_max[1] - aabb_min[1]))

    return {
        "ceiling_m": float(ceiling_m),
        "polygon_xz": polygon_xz,
        "polygon_area_m2": polygon_area,
        "aabb_min": aabb_min,
        "aabb_max": aabb_max,
        "aabb_extent": aabb_extent,
        "aabb_center": aabb_center,
        "volume_m3": volume_m3,
        "construction": {
            "camera_origin_floor_xz": [0.0, 0.0],
            "policy": "union_of_all_sample_support_points_projected_to_xz_then_star_polygon_reduction",
            "support_voxel_size_m": float(max(1e-3, support_voxel_size_m)),
            "angular_bin_deg": float(angular_bin_deg),
            "n_support_points": int(len(pts)),
            "max_sample_y_m": float(max_sample_y_m),
        },
    }


# ── PLY loading ──────────────────────────────────────────────────────


def _load_ply_points(path):
    """Load vertex positions from a binary/ASCII PLY file → (N, 3) float64."""
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
            text = line.decode("ascii", errors="replace").strip()
            header_lines.append(text)
            if text == "end_header":
                break

        n_vertices = 0
        is_binary_le = False
        for h in header_lines:
            if h.startswith("element vertex"):
                n_vertices = int(h.split()[-1])
            if "binary_little_endian" in h:
                is_binary_le = True

        if n_vertices == 0:
            return np.empty((0, 3), dtype=np.float64)

        if is_binary_le:
            # Parse property types and names to determine stride and xyz offset
            props = []  # list of (type_str, name_str)
            in_vertex = False
            for h in header_lines:
                if h.startswith("element vertex"):
                    in_vertex = True
                    continue
                if in_vertex and h.startswith("property"):
                    parts = h.split()
                    props.append((parts[1], parts[2]))
                elif in_vertex and (h.startswith("element") or h == "end_header"):
                    break
            _SIZES = {
                "float": 4,
                "float32": 4,
                "double": 8,
                "float64": 8,
                "uchar": 1,
                "uint8": 1,
                "char": 1,
                "int8": 1,
                "short": 2,
                "int16": 2,
                "ushort": 2,
                "uint16": 2,
                "int": 4,
                "int32": 4,
                "uint": 4,
                "uint32": 4,
            }
            stride = sum(_SIZES.get(t, 4) for t, _ in props)

            # Validate first 3 properties are x, y, z
            prop_names = [name for _, name in props]
            if prop_names[:3] != ["x", "y", "z"]:
                raise ValueError(f"PLY first 3 properties must be x, y, z — got {prop_names[:3]} in {path}")
            xyz_type = props[0][0]
            if xyz_type not in ("float", "float32"):
                raise ValueError(f"PLY xyz must be float/float32 — got {xyz_type} in {path}")

            raw = f.read(stride * n_vertices)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_vertices, stride)
            xyz = np.frombuffer(arr[:, :12].tobytes(), dtype="<f4").reshape(n_vertices, 3)
            return xyz.astype(np.float64)
        else:
            # ASCII
            data = f.read().decode("ascii", errors="replace").strip().split("\n")
            pts = np.empty((n_vertices, 3), dtype=np.float64)
            for i, line in enumerate(data[:n_vertices]):
                vals = line.strip().split()
                pts[i] = float(vals[0]), float(vals[1]), float(vals[2])
            return pts


# ── Geometry metrics integration ─────────────────────────────────────


def _compute_geometry_metrics(
    gt_object_ply,
    T_floor_from_camera,
    sem_floor,
    sem_seeds,
    search_min,
    search_max,
    voxel_size,
):
    """Load GT object, clip to AABB, split per-sample, run all 4 metrics."""
    sys.path.insert(0, str(ROOT))
    from metrics.geometry import evaluate_all

    # 1. Load GT object cloud (camera frame) and transform to floor frame
    gt_obj_cam = _load_ply_points(gt_object_ply)
    if len(gt_obj_cam) == 0:
        print("  WARNING: GT object PLY is empty")
        return {}
    gt_obj_h = np.column_stack([gt_obj_cam, np.ones(len(gt_obj_cam))])
    gt_obj_floor = (T_floor_from_camera @ gt_obj_h.T).T[:, :3]
    print(f"  GT object: {len(gt_obj_floor)} points (floor frame)")

    # 2. Clip to union AABB of GT object + predicted search volume + margin
    #    Using only predicted bounds would clip GT points outside the
    #    prediction region, artificially inflating recall.
    margin = 0.10
    aabb_min = np.minimum(search_min, gt_obj_floor.min(axis=0)) - margin
    aabb_max = np.maximum(search_max, gt_obj_floor.max(axis=0)) + margin

    def _clip(pts):
        mask = np.all((pts >= aabb_min) & (pts <= aabb_max), axis=1)
        return pts[mask]

    gt_clipped = _clip(gt_obj_floor)
    print(f"  GT clipped to AABB: {len(gt_clipped)}/{len(gt_obj_floor)} points")

    if len(gt_clipped) == 0:
        print("  WARNING: No GT points inside search volume — metrics skipped")
        return {}

    # 3. Split per-sample semantic clouds (already target-only)
    unique_seeds = np.unique(sem_seeds) if len(sem_seeds) > 0 else np.array([])
    sample_clouds = []
    for seed_val in unique_seeds:
        pts = sem_floor[sem_seeds == seed_val]
        clipped = _clip(pts)
        if len(clipped) > 0:
            sample_clouds.append(clipped)

    n_samples = len(sample_clouds)
    print(f"  Per-sample clouds: {n_samples} (from {len(unique_seeds)} detected seeds)")

    if n_samples == 0:
        print("  WARNING: No sample clouds after clipping — metrics skipped")
        return {}

    # 4. Run all four metrics
    print(f"  Computing metrics ({n_samples} samples, {len(gt_clipped)} GT pts, voxel={voxel_size * 100:.0f}cm)...")

    result = evaluate_all(sample_clouds, gt_clipped, voxel_size)

    # Add GT metadata
    result["gt_info"] = {
        "gt_object_points": len(gt_obj_floor),
        "gt_object_clipped": len(gt_clipped),
        "gt_object_file": str(gt_object_ply.relative_to(ROOT)),
        "n_sample_clouds": n_samples,
        "search_volume_m3": float(np.prod(search_max - search_min)),
        "aabb_margin_m": margin,
    }

    # Print summary
    cd = result["chamfer"]["per_sample_chamfer"]
    vox = result["voxel_occupancy"]
    es = result["volumetric_energy_score"]
    cov = result["coverage"]
    print("\n  ── Metric Summary ──")
    print(f"  Chamfer CD-L1:    mean={cd['mean']:.4f}m  median={cd['median']:.4f}m  p90={cd['p90']:.4f}m")
    print(f"  Voxel F1 (per-sample): mean={vox['per_sample']['f1']['mean']:.3f}")
    print(
        f"  Voxel F1 (ensemble):   {vox['ensemble_union']['f1']:.3f}  "
        f"(P={vox['ensemble_union']['precision']:.3f}, R={vox['ensemble_union']['recall']:.3f})"
    )
    print(
        f"  Energy Score:     {es['es_value']:.1f} voxels  "
        f"(fidelity={es['fidelity_term']:.1f}, sharpness={es['sharpness_term']:.1f})"
    )
    print(
        f"  Coverage:         final={cov['final_coverage']:.3f}  "
        f"AUC={cov['auc_normalized']:.3f}  @50%={cov['samples_to_50pct']}"
    )

    return result


# ── Main pipeline ────────────────────────────────────────────────────


def run_pipeline(task_dir, output_dir):
    task_dir = Path(task_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print("=" * 72)
    print("E2E 3D PIPELINE — Single Task")
    print("=" * 72)

    # ── Step 0: Load metadata ────────────────────────────────────────
    print("\n[Step 0] Loading metadata...")
    with open(task_dir / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    image_id = manifest["image_id"]
    hypernym = manifest["hypernym"]
    task_id = manifest["task_id"]
    side = manifest["side"]
    seeds = manifest["seeds"]
    nsamples = manifest["nsamples"]
    print(f"  Task: {task_id}")
    print(f"  Hypernym: {hypernym}, Side: {side}")
    print(f"  Seeds: {nsamples} ({seeds[0]}..{seeds[-1]})")

    # GT camera
    gt_dir = ROOT / "benchmark" / "data" / "gt_package" / image_id
    with open(gt_dir / "camera.json", encoding="utf-8") as f:
        cam = json.load(f)
    K_orig = np.array(cam["K"])
    K_crop = np.array(cam["K_crop"])
    crop_xyxy = cam["crop_xyxy"]
    crop_size = cam["crop_size"]  # [W, H]
    W_crop, H_crop = crop_size
    x0, y0 = crop_xyxy[0], crop_xyxy[1]

    fx = K_crop[0, 0]
    fy = K_crop[1, 1]
    cx_crop = K_crop[0, 2]
    cy_crop = K_crop[1, 2]

    print(f"  GT package: {gt_dir}")
    print(f"  Crop: {W_crop}×{H_crop}, origin=({x0},{y0})")
    print(f"  K_crop: fx={fx:.2f}, fy={fy:.2f}, cx={cx_crop:.2f}, cy={cy_crop:.2f}")

    # Canvas geometry. Benchmark smoke/eval outputs are native symmetric
    # expansions; task side is kept as metadata, not as the only expanded side.
    expand = manifest.get("expand", {}) if isinstance(manifest.get("expand"), dict) else {}
    el = int(expand.get("left", 512))
    er = int(expand.get("right", 512))
    et = int(expand.get("top", 0))
    eb = int(expand.get("bottom", 0))
    native_w = ((W_crop + el + er + 15) // 16) * 16
    native_h = ((H_crop + et + eb + 15) // 16) * 16

    cx_canvas = cx_crop + el
    cy_canvas = cy_crop + et

    print(f"  Canvas: {native_w}×{native_h}")
    print(f"  K_canvas: fx={fx:.2f}, fy={fy:.2f}, cx={cx_canvas:.2f}, cy={cy_canvas:.2f}")
    print(f"  Crop in canvas: x=[{el},{el + W_crop}), y=[{et},{et + H_crop})")
    sample_depth_focal_metadata = manifest.get("depth_focal_metadata", {})
    sample_depth_focal = sample_depth_focal_metadata.get("focal_px")
    if sample_depth_focal is not None:
        print(f"  Sample DepthPro focal: {float(sample_depth_focal):.2f}px")
        if abs(float(sample_depth_focal) - float((fx + fy) / 2.0)) > 1.0:
            print("  WARNING: sample DepthPro focal differs from K_canvas focal by >1px")

    # Floor transform. The original package transform may carry the global
    # Matterport translation; for benchmark handoff the floor-frame origin is
    # defined as the point directly below the camera.
    T_floor_from_camera_original = np.array(cam["T_floor_from_camera"])
    camera_height = cam["camera_height_above_floor_m"]
    T_floor_from_camera = _origin_corrected_floor_transform(T_floor_from_camera_original, camera_height)
    print(f"  Camera height above floor: {camera_height:.3f} m")
    print(f"  Corrected floor-frame camera position: {T_floor_from_camera[:3, 3].tolist()}")

    # ── Step 1: Build GT RGB DepthPro anchor cloud ───────────────────
    print("\n[Step 1] GT RGB DepthPro anchor point cloud...")
    gt_rgb_path = gt_dir / "image_rgb.png"
    if gt_rgb_path.exists():
        d_gt_full, gt_depth_source = _run_depthpro_rgb(gt_rgb_path, K_orig, output_dir, "gt_rgb")
        d_gt = d_gt_full[y0 : crop_xyxy[3], x0 : crop_xyxy[2]]
    else:
        print(f"  WARNING: {gt_rgb_path} not found; falling back to existing crop_depth.npy")
        d_gt = np.load(gt_dir / "crop_depth.npy")
        gt_depth_source = {"source": "fallback_existing_crop_depth", "path": str(gt_dir / "crop_depth.npy")}
    assert d_gt.shape == (H_crop, W_crop), f"GT depth shape {d_gt.shape} != ({H_crop},{W_crop})"
    n_gt_valid = (d_gt > 0).sum()
    print(f"  GT RGB DepthPro crop: {d_gt.shape}, valid: {n_gt_valid}/{d_gt.size} ({n_gt_valid / d_gt.size * 100:.1f}%)")
    print(f"  GT depth range: [{d_gt[d_gt > 0].min():.2f}, {d_gt[d_gt > 0].max():.2f}] m")

    gt_points_cam, gt_pixels = unproject(d_gt, fx, fy, cx_crop, cy_crop)
    print(f"  GT anchor cloud: {len(gt_points_cam)} points")

    # Transform GT to floor frame
    gt_points_h = np.column_stack([gt_points_cam, np.ones(len(gt_points_cam))])
    gt_points_floor = (T_floor_from_camera @ gt_points_h.T).T[:, :3]
    print(f"  GT in floor frame: Y range [{gt_points_floor[:, 1].min():.3f}, {gt_points_floor[:, 1].max():.3f}] m")

    # Save GT cloud
    np.savez_compressed(
        output_dir / "gt_anchor_cloud.npz",
        points_camera=gt_points_cam,
        points_floor=gt_points_floor,
        pixel_coords=gt_pixels,
        depth=d_gt,
    )
    print("  Saved: gt_anchor_cloud.npz")

    # ── Step 2: Load detections ──────────────────────────────────────
    print("\n[Step 2] Loading detections...")
    det_file = task_dir / "seg" / "detections_corrected.json"
    if not det_file.exists():
        det_file = task_dir / "seg" / "detections.json"
    with open(det_file, encoding="utf-8") as f:
        detections = json.load(f)
    n_detected = sum(1 for v in detections.values() if v.get("detected"))
    print(f"  Detections: {n_detected}/{len(detections)} seeds detected")

    # ── Step 3: Process each detected sample ─────────────────────────
    print("\n[Step 3] Processing detected samples...")

    # Regions in canvas:
    # Left expansion:  cols [0, el)
    # Crop overlap:    cols [el, el+W_crop), rows [et, et+H_crop)
    # Right expansion: cols [el+W_crop, native_w)
    # Top/bottom padding from 16-alignment

    all_expansion_points_cam = []
    all_expansion_points_floor = []
    all_expansion_semantic_labels = []
    all_expansion_seeds = []
    discovered_target_classes = set()
    frustum_depth_min = float("inf")
    frustum_depth_max = 0.0

    sample_records = []
    n_processed = 0
    n_failed = 0

    # Geometry support mask for sample occupancy. Keep the crop region; the only
    # sample surgery is semantic floor-pixel removal after floor-plane rooting.
    sample_geom_mask = np.ones((native_h, native_w), dtype=bool)
    right_pad_start = el + W_crop + er
    if right_pad_start < native_w:
        sample_geom_mask[:, right_pad_start:] = False
    bottom_pad_start = et + H_crop + eb
    if bottom_pad_start < native_h:
        sample_geom_mask[bottom_pad_start:, :] = False
    geom_rows, geom_cols = np.where(sample_geom_mask)
    if len(geom_rows) > 0:
        frustum_u_min = int(geom_cols.min())
        frustum_u_max = int(geom_cols.max())
        frustum_v_min = int(geom_rows.min())
        frustum_v_max = int(geom_rows.max())
    else:
        frustum_u_min = frustum_u_max = frustum_v_min = frustum_v_max = 0

    for seed_val in seeds:
        seed_key = f"s{seed_val:04d}"
        det = detections.get(seed_key, {})
        detected = bool(det.get("detected", False))

        # Load predicted depth
        depth_path = task_dir / "depth" / f"{seed_key}_depth.npy"
        if not depth_path.exists():
            n_failed += 1
            continue
        d_pred_full = np.load(depth_path)

        # Verify dimensions match canvas
        if d_pred_full.shape != (native_h, native_w):
            print(f"  WARNING: {seed_key} depth {d_pred_full.shape} != canvas ({native_h},{native_w}), skipping")
            n_failed += 1
            continue

        # Align each sample's monocular DepthPro scale to the GT RGB DepthPro
        # crop. This uses the same focal/intrinsics path as unprojection and
        # avoids the noisy Matterport GT RGB-D depth.
        d_pred_crop = d_pred_full[et : et + H_crop, el : el + W_crop]
        s, t, _inlier_mask, n_inliers, residual_med = ransac_affine_depth(
            d_gt,
            d_pred_crop,
            n_iter=2000,
            inlier_thresh=0.20,
        )
        if s is None or n_inliers < 50:
            n_failed += 1
            sample_records.append(
                {
                    "seed": seed_val,
                    "status": "depthpro_affine_failed",
                    "n_overlap_valid": int(((d_gt > 0) & (d_pred_crop > 0)).sum()),
                    "n_inliers": n_inliers if n_inliers else 0,
                }
            )
            continue
        d_corrected = s * d_pred_full + t

        # Build sample support mask over the full valid canvas, including the
        # crop region. Floor pixels stay through unprojection first so they can
        # define a per-sample floor-to-canonical-plane alignment, then are
        # removed from saved occupancy/semantic evidence.
        expansion_mask = sample_geom_mask.copy()
        # Require positive corrected depth
        expansion_mask &= (d_corrected > 0.1) & (d_corrected < 50.0)
        floor_mask_path = task_dir / "seg" / f"{seed_key}_floor.png"
        floor_mask = np.zeros_like(expansion_mask, dtype=bool)
        floor_pixels_removed = 0
        if floor_mask_path.exists():
            loaded_floor_mask = np.array(Image.open(floor_mask_path)) > 127
            if loaded_floor_mask.shape == expansion_mask.shape:
                floor_mask = loaded_floor_mask
                floor_pixels_removed = int((expansion_mask & floor_mask).sum())
            else:
                print(f"  WARNING: {seed_key} floor mask {loaded_floor_mask.shape} != canvas {expansion_mask.shape}, ignoring")
        if expansion_mask.any():
            zvals = d_corrected[expansion_mask]
            frustum_depth_min = min(frustum_depth_min, float(zvals.min()))
            frustum_depth_max = max(frustum_depth_max, float(zvals.max()))

        # Unproject expansion, align the sample's segmented floor to y=0, then
        # remove floor pixels from saved sample evidence.
        exp_points_cam_all, exp_pixels_all = unproject(d_corrected, fx, fy, cx_canvas, cy_canvas, mask=expansion_mask)
        exp_points_h_all = np.column_stack([exp_points_cam_all, np.ones(len(exp_points_cam_all))])
        exp_points_floor_all = (T_floor_from_camera @ exp_points_h_all.T).T[:, :3]
        floor_at_exp = floor_mask[exp_pixels_all[:, 0], exp_pixels_all[:, 1]] if len(exp_pixels_all) else np.zeros(0, dtype=bool)
        floor_y_offset = float(np.median(exp_points_floor_all[floor_at_exp, 1])) if floor_at_exp.any() else 0.0
        exp_points_floor_all[:, 1] -= floor_y_offset
        nonfloor_at_exp = ~floor_at_exp
        exp_points_cam = exp_points_cam_all[nonfloor_at_exp]
        exp_points_floor = exp_points_floor_all[nonfloor_at_exp]
        exp_pixels = exp_pixels_all[nonfloor_at_exp]

        # Load semantic mask for this seed
        seg_labels = np.zeros(len(exp_points_cam), dtype="U32")
        best_class = det.get("best_class")
        seg_dir = task_dir / "seg"

        # Backward-compatible fallback for older detection format:
        # infer best class from available per-seed mask files.
        if not best_class:
            best_mask_area = 0
            for cand in sorted(seg_dir.glob(f"{seed_key}_*.png")):
                m = re.match(rf"^{re.escape(seed_key)}_(.+)\.png$", cand.name)
                if not m:
                    continue
                cls = m.group(1)
                try:
                    area = int((np.array(Image.open(cand)) > 127).sum())
                except Exception:
                    continue
                if area > best_mask_area:
                    best_mask_area = area
                    best_class = cls

        if best_class:
            seg_mask_path = seg_dir / f"{seed_key}_{best_class}.png"
            if seg_mask_path.exists():
                seg_mask = np.array(Image.open(seg_mask_path))
                # seg_mask is 0/255 at canvas resolution
                seg_at_exp = seg_mask[exp_pixels[:, 0], exp_pixels[:, 1]]
                seg_labels[seg_at_exp > 127] = best_class
                seg_labels[seg_at_exp <= 127] = "background"
                discovered_target_classes.add(best_class)
            else:
                seg_labels[:] = "unknown"
        else:
            seg_labels[:] = "unknown"

        all_expansion_points_cam.append(exp_points_cam)
        all_expansion_points_floor.append(exp_points_floor)
        all_expansion_semantic_labels.append(seg_labels)
        all_expansion_seeds.append(np.full(len(exp_points_cam), seed_val, dtype=np.int32))

        n_target = int((seg_labels == best_class).sum()) if best_class else 0
        n_bg = (seg_labels == "background").sum()

        sample_records.append(
            {
                "seed": seed_val,
                "status": "ok",
                "detected": detected,
                "affine_s": round(s, 6),
                "affine_t": round(t, 6),
                "n_inliers": n_inliers,
                "residual_median_m": round(residual_med, 4),
                "depth_policy": "sample_depthpro_affine_to_gt_rgb_depthpro_crop",
                "sample_floor_removal_policy": "segformer_floor_pixels_removed_after_depth_alignment",
                "floor_pixels_removed": floor_pixels_removed,
                "floor_alignment_policy": "median_segformer_floor_y_shift_to_zero",
                "floor_y_offset_m": round(floor_y_offset, 6),
                "n_expansion_points": len(exp_points_cam),
                "n_full_canvas_nonfloor_points": len(exp_points_cam),
                "n_target_points": int(n_target),
                "n_background_points": int(n_bg),
                "best_class": best_class,
                "area_fraction": det.get("area_fraction", 0),
            }
        )

        n_processed += 1
        if n_processed % 10 == 0 or n_processed <= 3:
            print(
                f"  [{n_processed:3d}] s{seed_val}: DepthPro affine "
                f"s={s:.4f} t={t:.4f} inliers={n_inliers} "
                f"floor_y_shift={floor_y_offset:.3f} floor_px_removed={floor_pixels_removed} exp_pts={len(exp_points_cam)} "
                f"target={n_target} resid={residual_med:.4f}m"
            )

    print(f"\n  Processed: {n_processed} OK, {n_failed} failed")

    # ── Step 4: Aggregate clouds ─────────────────────────────────────
    print("\n[Step 4] Aggregating point clouds...")

    if all_expansion_points_cam:
        exp_cam = np.concatenate(all_expansion_points_cam)
        exp_floor = np.concatenate(all_expansion_points_floor)
        exp_labels = np.concatenate(all_expansion_semantic_labels)
        exp_seeds = np.concatenate(all_expansion_seeds)
    else:
        exp_cam = np.zeros((0, 3))
        exp_floor = np.zeros((0, 3))
        exp_labels = np.array([], dtype="U20")
        exp_seeds = np.array([], dtype=np.int32)

    print(f"  Total expansion points: {len(exp_cam)}")
    print(f"  GT anchor points: {len(gt_points_cam)}")
    print(f"  Target-labeled expansion: {(exp_labels == detections.get('s0041', {}).get('best_class', '')).sum()}")

    # Separate target (semantic) vs all (occupancy) clouds
    # Occupancy = ALL expansion points + GT anchor
    occ_cam = np.concatenate([gt_points_cam, exp_cam])
    occ_floor = np.concatenate([gt_points_floor, exp_floor])
    occ_source = np.concatenate(
        [
            np.full(len(gt_points_cam), -1, dtype=np.int32),  # -1 = GT
            exp_seeds,
        ]
    )

    # Semantic = only target-labeled expansion points
    # Get all possible target classes from all detections
    target_classes = set(discovered_target_classes)
    if not target_classes:
        for det in detections.values():
            if det.get("detected"):
                bc = det.get("best_class")
                if bc:
                    target_classes.add(bc)
    target_classes.discard("")
    print(f"  Target classes detected: {target_classes}")

    is_target = np.isin(exp_labels, list(target_classes))
    sem_cam = exp_cam[is_target]
    sem_floor = exp_floor[is_target]
    sem_labels_target = exp_labels[is_target]
    sem_seeds = exp_seeds[is_target]

    print(f"  Semantic (target) cloud: {len(sem_cam)} points")
    print(f"  Occupancy cloud: {len(occ_cam)} points")

    # Save clouds
    np.savez_compressed(
        output_dir / "occupancy_cloud.npz",
        points_camera=occ_cam.astype(np.float32),
        points_floor=occ_floor.astype(np.float32),
        source_seed=occ_source,
    )
    np.savez_compressed(
        output_dir / "semantic_cloud.npz",
        points_camera=sem_cam.astype(np.float32),
        points_floor=sem_floor.astype(np.float32),
        labels=sem_labels_target,
        source_seed=sem_seeds,
    )
    print("  Saved: occupancy_cloud.npz, semantic_cloud.npz")

    # ── Step 5: Voxelise & search volume ─────────────────────────────
    print("\n[Step 5] Voxelisation & search volume...")
    VOXEL_SIZE = 0.05  # 5cm voxels

    # Occupancy voxels (floor frame)
    occ_voxels, occ_origin, _ = voxelise(occ_floor, VOXEL_SIZE)
    print(f"  Occupancy voxels: {len(occ_voxels)} ({VOXEL_SIZE * 100:.0f}cm resolution)")

    # Semantic voxels (floor frame)
    sem_voxels, sem_origin, _ = voxelise(sem_floor, VOXEL_SIZE)
    print(f"  Semantic voxels: {len(sem_voxels)}")

    # Semantic AABB (target points only) — kept as audit + used by the Step 5b
    # metric clip path (which independently unions GT + 0.10 m margin).
    if len(sem_floor) > 0:
        sem_aabb_min = sem_floor.min(axis=0)
        sem_aabb_max = sem_floor.max(axis=0)
    else:
        sem_aabb_min = np.zeros(3)
        sem_aabb_max = np.zeros(3)

    # Audit-only frustum AABB at canvas pixel bounds × [near, far].
    frustum_floor = {}
    if np.isfinite(frustum_depth_min) and frustum_depth_max > frustum_depth_min and len(geom_rows) > 0:

        def _cam_point(u, v, z):
            x = (u - cx_canvas) / fx * z
            y = (v - cy_canvas) / fy * z
            return np.array([x, y, z], dtype=np.float64)

        corners = []
        for z in (frustum_depth_min, frustum_depth_max):
            for u, v in (
                (frustum_u_min, frustum_v_min),
                (frustum_u_max, frustum_v_min),
                (frustum_u_max, frustum_v_max),
                (frustum_u_min, frustum_v_max),
            ):
                p_cam = _cam_point(u, v, z)
                p_h = np.append(p_cam, 1.0)
                p_floor = (T_floor_from_camera @ p_h)[:3]
                corners.append(p_floor)
        corners = np.array(corners, dtype=np.float64)
        fr_min = corners.min(axis=0)
        fr_max = corners.max(axis=0)
        fr_center = (fr_min + fr_max) / 2.0
        fr_extent = fr_max - fr_min
        frustum_floor = {
            "pixel_bounds_uv": [frustum_u_min, frustum_v_min, frustum_u_max, frustum_v_max],
            "depth_range_m": [frustum_depth_min, frustum_depth_max],
            "min_xyz": fr_min.tolist(),
            "max_xyz": fr_max.tolist(),
            "center_xyz": fr_center.tolist(),
            "extent_xyz": fr_extent.tolist(),
            "volume_m3": float(np.prod(fr_extent)) if np.all(fr_extent > 0) else 0.0,
        }

    # Planner search volume: optimize over the union of all cleaned sample
    # support. Project every sample occupancy point onto XZ, reduce the union
    # into a star polygon rooted at the camera-floor origin, then lift it with
    # a single ceiling Y∈[0, ceiling]. This preserves support rays while
    # avoiding a single global max-depth frustum wedge.
    far_m = float(frustum_depth_max) if np.isfinite(frustum_depth_max) and frustum_depth_max > 0 else 0.0
    max_sample_y = float(occ_floor[:, 1].max()) if len(occ_floor) > 0 else 0.0
    planner_search = _build_planner_search_volume(
        support_points_floor=occ_floor,
        max_sample_y_m=max_sample_y,
    )

    print("  Planner search volume (floor frame):")
    print(f"    support_far_plane: {far_m:.3f} m   ceiling: {planner_search['ceiling_m']:.3f} m")
    print(f"    polygon vertices: {len(planner_search['polygon_xz'])}   area: {planner_search['polygon_area_m2']:.3f} m²")
    print(
        "    AABB: "
        f"X[{planner_search['aabb_min'][0]:.2f},{planner_search['aabb_max'][0]:.2f}] "
        f"Y[{planner_search['aabb_min'][1]:.2f},{planner_search['aabb_max'][1]:.2f}] "
        f"Z[{planner_search['aabb_min'][2]:.2f},{planner_search['aabb_max'][2]:.2f}]"
    )
    print(f"    Volume: {planner_search['volume_m3']:.3f} m³")

    # Also compute per-sample voxel counts for saturation analysis
    unique_seeds = np.unique(exp_seeds)
    voxel_saturation = []
    # Use structured array view for fast set operations
    seen_voxels = np.empty((0, 3), dtype=np.int64)
    for seed_val in sorted(unique_seeds):
        mask_seed = exp_seeds == seed_val
        pts = exp_floor[mask_seed]
        if len(pts) == 0:
            continue
        indices = np.floor((pts - occ_origin) / VOXEL_SIZE).astype(np.int64)
        indices = np.unique(indices, axis=0)
        # Stack with seen, dedup
        combined = np.vstack([seen_voxels, indices]) if len(seen_voxels) > 0 else indices
        combined = np.unique(combined, axis=0)
        new_count = len(combined) - len(seen_voxels)
        seen_voxels = combined
        voxel_saturation.append(
            {
                "seed": int(seed_val),
                "new_voxels": new_count,
                "cumulative_voxels": len(seen_voxels),
            }
        )

    print(f"  Voxel saturation: {len(voxel_saturation)} samples, final {len(seen_voxels)} unique voxels")

    # Save voxels
    np.savez_compressed(
        output_dir / "voxels.npz",
        occupancy_voxels=occ_voxels,
        occupancy_origin=occ_origin,
        semantic_voxels=sem_voxels,
        semantic_origin=sem_origin,
        voxel_size=np.array([VOXEL_SIZE]),
    )

    # ── Step 5b: 3D geometric metrics against GT object ──────────────
    geo_metrics = {}
    gt_object_ply = gt_dir / "tasks" / f"{task_id}_object.ply"
    if gt_object_ply.exists() and len(sem_floor) > 0:
        print("\n[Step 5b] 3D geometric evaluation metrics...")
        geo_metrics = _compute_geometry_metrics(
            gt_object_ply,
            T_floor_from_camera,
            sem_floor,
            sem_seeds,
            sem_aabb_min,
            sem_aabb_max,
            VOXEL_SIZE,
        )
    elif not gt_object_ply.exists():
        print(f"\n[Step 5b] Skipped — GT object PLY not found: {gt_object_ply}")
    else:
        print("\n[Step 5b] Skipped — no semantic points for evaluation")

    # ── Step 6: Save compact package ─────────────────────────────────
    print("\n[Step 6] Saving compact package...")

    elapsed = time.perf_counter() - t_start

    package = {
        "pipeline": "e2e_3d_pipeline_v1",
        "task_id": task_id,
        "image_id": image_id,
        "hypernym": hypernym,
        "side": side,
        "nsamples": nsamples,
        "n_detected": n_detected,
        "n_processed": n_processed,
        "n_failed": n_failed,
        "intrinsics": {
            "K_orig": K_orig.tolist(),
            "K_crop": K_crop.tolist(),
            "K_canvas": [[fx, 0, cx_canvas], [0, fy, cy_canvas], [0, 0, 1]],
            "crop_xyxy": crop_xyxy,
            "crop_size": crop_size,
            "canvas_size": [native_w, native_h],
            "expand_left": el,
            "expand_right": er,
            "expand_top": et,
            "expand_bottom": eb,
        },
        "transforms": {
            "T_floor_from_camera": T_floor_from_camera.tolist(),
            "T_floor_from_camera_original": T_floor_from_camera_original.tolist(),
            "floor_origin_policy": "origin_is_camera_projection_on_floor",
            "camera_floor_frame_xyz": T_floor_from_camera[:3, 3].tolist(),
            "T_camera_to_world": np.array(cam["T_camera_to_world"]).tolist(),
            "camera_height_above_floor_m": camera_height,
            "floor_plane_world": cam["floor_plane_world"],
            "coordinate_frame": cam["coordinate_frame"],
            "conventions": cam["conventions"],
        },
        "depth_correction": {
            "description": "GT observation uses DepthPro on GT RGB. Sample DepthPro depths are affine scale-corrected to the GT RGB DepthPro crop, then unprojected over the full valid canvas.",
            "gt_observation_depth": gt_depth_source,
            "sample_policy": "ransac_affine_to_gt_rgb_depthpro_crop_then_full_valid_canvas_unprojection",
            "sample_depth_focal_metadata": sample_depth_focal_metadata,
            "unprojection_intrinsics": {
                "K_canvas_fx_px": float(fx),
                "K_canvas_fy_px": float(fy),
                "K_canvas_focal_mean_px": float((fx + fy) / 2.0),
            },
            "crop_region_policy": "kept_in_sample_occupancy_clouds",
            "sample_support_policy": "full_valid_canvas_including_crop_region",
            "sample_floor_alignment_policy": "shift each sample in floor-frame Y so the median SegFormer floor pixels lie on canonical y=0",
            "sample_floor_removal_policy": "remove SegFormer floor-class pixels from sample point clouds after floor-plane alignment; keep the canonical floor plane as GT_package/common_floor_for_samples_and_GT.ply",
            "n_iter": 2000,
            "inlier_thresh_m": 0.20,
        },
        "clouds": {
            "gt_anchor_points": len(gt_points_cam),
            "total_expansion_points": len(exp_cam),
            "total_sample_nonfloor_points": len(exp_cam),
            "total_semantic_points": len(sem_cam),
            "total_occupancy_points": len(occ_cam),
            "target_classes": sorted(target_classes),
        },
        "voxels": {
            "voxel_size_m": VOXEL_SIZE,
            "n_occupancy_voxels": len(occ_voxels),
            "n_semantic_voxels": len(sem_voxels),
        },
        "search_volume_floor_frame": {
            "definition": (
                "union-optimized floor polygon from all cleaned sample support rays, lifted by Y∈[0, ceiling_m]; "
                "affine along floor; origin (0,0,0) is the camera projection on the floor"
            ),
            "far_plane_m": far_m,
            "ceiling_m": planner_search["ceiling_m"],
            "polygon_xz": planner_search["polygon_xz"],
            "polygon_area_m2": planner_search["polygon_area_m2"],
            "min_xyz": planner_search["aabb_min"],
            "max_xyz": planner_search["aabb_max"],
            "center_xyz": planner_search["aabb_center"],
            "extent_xyz": planner_search["aabb_extent"],
            "volume_m3": planner_search["volume_m3"],
            "construction": planner_search["construction"],
            "audit_only": {
                "raw_frustum_aabb": frustum_floor,
                "semantic_aabb": {
                    "min_xyz": sem_aabb_min.tolist(),
                    "max_xyz": sem_aabb_max.tolist(),
                },
            },
        },
        "voxel_saturation": voxel_saturation,
        "per_sample": sample_records,
        "timing_s": round(elapsed, 2),
    }
    if geo_metrics:
        package["metrics"] = geo_metrics

    with open(output_dir / "package.json", "w") as f:
        json.dump(package, f, indent=2)
    print("  Saved: package.json")

    # ── Step 7: Diagnostic plots ─────────────────────────────────────
    print("\n[Step 7] Diagnostic plots...")
    _make_diagnostic_plots(
        output_dir,
        package,
        gt_points_floor,
        sem_floor,
        exp_floor,
        occ_origin,
        VOXEL_SIZE,
        voxel_saturation,
        sample_records,
        d_gt,
        d_pred_crop if n_processed > 0 else None,
    )

    print(f"\n{'=' * 72}")
    print(f"DONE in {elapsed:.1f}s")
    print(f"Output: {output_dir}")
    print("  package.json         — full metadata + per-sample records")
    print(f"  gt_anchor_cloud.npz  — GT point cloud ({len(gt_points_cam)} pts)")
    print(f"  occupancy_cloud.npz  — all points ({len(occ_cam)} pts)")
    print(f"  semantic_cloud.npz   — target-only points ({len(sem_cam)} pts)")
    print(f"  voxels.npz           — voxel grids ({len(occ_voxels)} occ, {len(sem_voxels)} sem)")
    print("  figures/             — diagnostic plots")
    print(f"{'=' * 72}")


# ── Diagnostic plots ─────────────────────────────────────────────────


def _make_diagnostic_plots(
    output_dir,
    package,
    gt_floor,
    sem_floor,
    exp_floor,
    occ_origin,
    voxel_size,
    voxel_sat,
    sample_records,
    d_gt,
    d_pred_crop,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    # --- 1. Affine correction statistics ---
    ok_records = [r for r in sample_records if r.get("status") == "ok"]
    if ok_records:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # a. s and t distributions
        ss = [r["affine_s"] for r in ok_records]
        ts = [r["affine_t"] for r in ok_records]
        axes[0, 0].hist(ss, bins=30, color="steelblue", alpha=0.8, edgecolor="black")
        axes[0, 0].axvline(np.mean(ss), color="red", linestyle="--", label=f"mean={np.mean(ss):.3f}")
        axes[0, 0].set_xlabel("Scale (s)")
        axes[0, 0].set_title("Affine scale distribution")
        axes[0, 0].legend()

        axes[0, 1].hist(ts, bins=30, color="coral", alpha=0.8, edgecolor="black")
        axes[0, 1].axvline(np.mean(ts), color="red", linestyle="--", label=f"mean={np.mean(ts):.3f}")
        axes[0, 1].set_xlabel("Offset (t) [m]")
        axes[0, 1].set_title("Affine offset distribution")
        axes[0, 1].legend()

        # b. Residual distribution
        resids = [r["residual_median_m"] for r in ok_records]
        axes[1, 0].hist(resids, bins=30, color="green", alpha=0.8, edgecolor="black")
        axes[1, 0].axvline(np.mean(resids), color="red", linestyle="--", label=f"mean={np.mean(resids):.3f}m")
        axes[1, 0].set_xlabel("Median residual [m]")
        axes[1, 0].set_title("RANSAC residual distribution")
        axes[1, 0].legend()

        # c. n_expansion_points per sample
        npts = [r["n_expansion_points"] for r in ok_records]
        axes[1, 1].hist(npts, bins=30, color="purple", alpha=0.8, edgecolor="black")
        axes[1, 1].set_xlabel("Expansion points")
        axes[1, 1].set_title(f"Points per sample (mean={np.mean(npts):.0f})")

        fig.suptitle(f"Depth Correction Statistics — {package['task_id']}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "01_depth_correction_stats.png", dpi=150)
        plt.close(fig)
        print("  [1/5] Depth correction stats")

    # --- 2. Voxel saturation curve ---
    if voxel_sat:
        fig, ax = plt.subplots(figsize=(10, 6))
        ns = list(range(1, len(voxel_sat) + 1))
        cumvox = [v["cumulative_voxels"] for v in voxel_sat]
        ax.plot(ns, cumvox, "o-", color="steelblue", markersize=3, linewidth=1.5)
        ax.set_xlabel("Number of samples processed")
        ax.set_ylabel("Cumulative unique voxels")
        ax.set_title(f"Voxel Saturation Curve — {package['task_id']}\n(5cm voxels, final={cumvox[-1]} voxels)")
        ax.grid(True, alpha=0.3)

        # Mark 90% and 95% saturation
        final = cumvox[-1]
        for pct, color in [(0.90, "orange"), (0.95, "red")]:
            thresh = final * pct
            for i, c in enumerate(cumvox):
                if c >= thresh:
                    ax.axvline(i + 1, color=color, linestyle="--", alpha=0.7, label=f"{pct * 100:.0f}% at N={i + 1}")
                    break
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "02_voxel_saturation.png", dpi=150)
        plt.close(fig)
        print("  [2/5] Voxel saturation curve")

    # --- 3. Point cloud top-down view (X-Z in floor frame) ---
    if len(gt_floor) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # a. GT anchor
        ax = axes[0]
        subsample = max(1, len(gt_floor) // 10000)
        gf = gt_floor[::subsample]
        ax.scatter(gf[:, 0], gf[:, 2], s=0.5, c=gf[:, 1], cmap="viridis", alpha=0.3)
        ax.set_xlabel("X (floor frame)")
        ax.set_ylabel("Z (floor frame)")
        ax.set_title(f"GT Anchor ({len(gt_floor)} pts)")
        ax.set_aspect("equal")

        # b. All expansion
        ax = axes[1]
        if len(exp_floor) > 0:
            subsample = max(1, len(exp_floor) // 20000)
            ef = exp_floor[::subsample]
            ax.scatter(ef[:, 0], ef[:, 2], s=0.2, c=ef[:, 1], cmap="viridis", alpha=0.1)
        ax.set_xlabel("X (floor frame)")
        ax.set_ylabel("Z (floor frame)")
        ax.set_title(f"Expansion ({len(exp_floor)} pts)")
        ax.set_aspect("equal")

        # c. Semantic only
        ax = axes[2]
        if len(sem_floor) > 0:
            subsample = max(1, len(sem_floor) // 10000)
            sf = sem_floor[::subsample]
            ax.scatter(sf[:, 0], sf[:, 2], s=0.5, c="red", alpha=0.3, label="target")
        # Overlay GT
        if len(gt_floor) > 0:
            gf2 = gt_floor[:: max(1, len(gt_floor) // 5000)]
            ax.scatter(gf2[:, 0], gf2[:, 2], s=0.3, c="gray", alpha=0.2, label="GT")
        ax.set_xlabel("X (floor frame)")
        ax.set_ylabel("Z (floor frame)")
        ax.set_title(f"Semantic ({len(sem_floor)} pts)")
        ax.set_aspect("equal")
        ax.legend(markerscale=10)

        fig.suptitle(f"Top-Down View (X-Z, floor frame) — {package['task_id']}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "03_topdown_view.png", dpi=150)
        plt.close(fig)
        print("  [3/5] Top-down view")

    # --- 4. Side view (X-Y in floor frame, Y=height) ---
    if len(gt_floor) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        ax = axes[0]
        subsample = max(1, len(gt_floor) // 5000)
        gf = gt_floor[::subsample]
        ax.scatter(gf[:, 0], gf[:, 1], s=0.5, c="gray", alpha=0.3, label="GT")
        if len(sem_floor) > 0:
            sf = sem_floor[:: max(1, len(sem_floor) // 5000)]
            ax.scatter(sf[:, 0], sf[:, 1], s=0.5, c="red", alpha=0.3, label="target")
        ax.axhline(0, color="brown", linewidth=2, label="floor plane")
        ax.set_xlabel("X (floor frame)")
        ax.set_ylabel("Y = height above floor [m]")
        ax.set_title("Side View (X-Y)")
        ax.legend(markerscale=10)
        ax.set_aspect("equal")

        ax = axes[1]
        subsample = max(1, len(gt_floor) // 5000)
        gf = gt_floor[::subsample]
        ax.scatter(gf[:, 2], gf[:, 1], s=0.5, c="gray", alpha=0.3, label="GT")
        if len(sem_floor) > 0:
            sf = sem_floor[:: max(1, len(sem_floor) // 5000)]
            ax.scatter(sf[:, 2], sf[:, 1], s=0.5, c="red", alpha=0.3, label="target")
        ax.axhline(0, color="brown", linewidth=2, label="floor plane")
        ax.set_xlabel("Z (floor frame)")
        ax.set_ylabel("Y = height above floor [m]")
        ax.set_title("Side View (Z-Y)")
        ax.legend(markerscale=10)
        ax.set_aspect("equal")

        fig.suptitle(f"Side Views (height vs position) — {package['task_id']}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "04_side_view.png", dpi=150)
        plt.close(fig)
        print("  [4/5] Side view")

    # --- 5. Depth correction scatter (one sample) ---
    if d_pred_crop is not None and d_gt is not None:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        valid = (d_gt > 0) & (d_pred_crop > 0)
        if valid.sum() > 100:
            gt_v = d_gt[valid]
            pr_v = d_pred_crop[valid]
            subsample = max(1, len(gt_v) // 5000)

            # a. Raw scatter
            ax = axes[0]
            ax.scatter(pr_v[::subsample], gt_v[::subsample], s=1, alpha=0.3, c="steelblue")
            ax.set_xlabel("Predicted depth [m]")
            ax.set_ylabel("GT depth [m]")
            ax.set_title("Raw: GT vs Predicted (last sample)")
            ax.plot([0, max(pr_v.max(), gt_v.max())], [0, max(pr_v.max(), gt_v.max())], "k--", alpha=0.3, label="y=x")
            ax.legend()

            # b. After correction
            # Use last sample's s, t
            last_ok = [r for r in sample_records if r.get("status") == "ok"]
            if last_ok:
                s_last = last_ok[-1]["affine_s"]
                t_last = last_ok[-1]["affine_t"]
                corrected = s_last * pr_v + t_last

                ax = axes[1]
                ax.scatter(corrected[::subsample], gt_v[::subsample], s=1, alpha=0.3, c="green")
                ax.set_xlabel("Corrected depth [m]")
                ax.set_ylabel("GT depth [m]")
                ax.set_title(f"After correction: s={s_last:.4f}, t={t_last:.4f}")
                lim = max(corrected.max(), gt_v.max()) * 1.05
                ax.plot([0, lim], [0, lim], "k--", alpha=0.3, label="y=x")
                ax.legend()

                # c. Residual histogram
                ax = axes[2]
                residuals = gt_v - corrected
                ax.hist(residuals, bins=50, color="green", alpha=0.7, edgecolor="black")
                ax.axvline(0, color="black", linewidth=1)
                ax.set_xlabel("Residual (GT - corrected) [m]")
                ax.set_ylabel("Count")
                ax.set_title(f"Residuals: median={np.median(np.abs(residuals)):.3f}m")

        fig.suptitle(f"Depth Correction Quality — {package['task_id']}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "05_depth_correction_scatter.png", dpi=150)
        plt.close(fig)
        print("  [5/5] Depth correction scatter")


# ── CLI ──────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="E2E 3D pipeline for a single task")
    parser.add_argument("--task", type=str, required=True, help="Path to ablation task directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory for compact package")
    args = parser.parse_args()
    run_pipeline(args.task, args.output)


if __name__ == "__main__":
    main()
