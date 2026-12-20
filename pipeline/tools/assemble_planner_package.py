#!/usr/bin/env python3
"""Assemble a planner-ready task package from pipeline outputs.

Takes an ablation task directory (with gen/, seg/, depth/, manifest.json) and
runs the e2e 3D pipeline, then collects ALL artefacts into a single portable
directory that a robotics planner can consume.

The output package has four top-level sections:

  model_space/    — 3D world representation (floor frame)
      gt/             GT scene, crop, and target-object point clouds
      samples/        Per-seed 3D point clouds (camera + floor frame)
      voxels.npz      Occupancy + semantic voxel grids
      search_volume.json   Axis-aligned bounding box in floor frame

  observations/   — 2D observations per seed
      gen/            FLUX-generated outpainted images
      seg/            SegFormer masks + detections
      depth/          DepthPro depth maps + stats

  metadata/       — Task-level metadata
      task.json       Benchmark task definition (from robotics_tasks.jsonl)
      camera.json     Full camera intrinsics + extrinsics + floor transform
      manifest.json   Pipeline run metadata (prompts, timings, seeds, detections)
      vlm_prompt.json VLM prompt + target ADE20K class
      room_manifest.json  Room-level object inventory

  metrics/        — Evaluation results (if GT available)
      package.json    Full e2e 3D pipeline output with per-sample records
      figures/        Diagnostic plots

Usage:
    python tools/assemble_planner_package.py \\
        --task outputs/ablation_5task/17DRP5sb8fy_...i1_4__bed__right \\
        --output outputs/planner_packages/bed_right_17DRP5sb8fy

    # Skip e2e 3D recomputation if package.json already exists:
    python tools/assemble_planner_package.py \\
        --task outputs/ablation_5task/17DRP5sb8fy_...i1_4__bed__right \\
        --e2e outputs/e2e_pipeline_test \\
        --output outputs/planner_packages/bed_right_17DRP5sb8fy
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _copy(src: Path, dst: Path) -> bool:
    """Copy a file, creating parent dirs. Returns True on success."""
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _symlink_or_copy(src: Path, dst: Path) -> bool:
    """Create a relative symlink, falling back to copy."""
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)
    return True


def _load_task_entry(task_id: str) -> dict:
    """Load a single task from robotics_tasks.jsonl."""
    tasks_file = ROOT / "benchmark" / "data" / "tasks" / "robotics_tasks.jsonl"
    with open(tasks_file) as f:
        for line in f:
            entry = json.loads(line)
            if entry.get("task_id") == task_id:
                return entry
    return {}


def _load_vlm_prompt(task_id: str) -> dict:
    """Load VLM prompt for a task."""
    prompts_file = ROOT / "benchmark" / "data" / "vlm_prompts.json"
    if not prompts_file.exists():
        return {}
    with open(prompts_file, encoding="utf-8") as f:
        data = json.load(f)
    task_prompts = data.get("task_prompts", {})
    return task_prompts.get(task_id, {})


# ---------------------------------------------------------------------------
# Per-seed 3D point cloud extraction
# ---------------------------------------------------------------------------


def _extract_per_seed_clouds(e2e_dir: Path, out_samples_dir: Path):
    """Split the aggregate clouds back into per-seed .npz files.

    The e2e pipeline stores source_seed in occupancy_cloud.npz and
    semantic_cloud.npz.  We split these so each seed gets its own file
    the planner can load independently.
    """
    out_samples_dir.mkdir(parents=True, exist_ok=True)

    occ_path = e2e_dir / "occupancy_cloud.npz"
    sem_path = e2e_dir / "semantic_cloud.npz"

    if not occ_path.exists():
        return 0

    occ = np.load(occ_path)
    occ_cam = occ["points_camera"]
    occ_floor = occ["points_floor"]
    occ_seeds = occ["source_seed"]

    sem_cam, sem_floor, sem_seeds, sem_labels = None, None, None, None
    if sem_path.exists():
        sem = np.load(sem_path, allow_pickle=True)
        sem_cam = sem["points_camera"]
        sem_floor = sem["points_floor"]
        sem_seeds = sem["source_seed"]
        sem_labels = sem["labels"]

    unique_seeds = np.unique(occ_seeds)
    # Filter out GT anchor (seed = -1)
    unique_seeds = unique_seeds[unique_seeds >= 0]

    for seed in sorted(unique_seeds):
        seed_int = int(seed)
        occ_mask = occ_seeds == seed
        data = {
            "seed": seed_int,
            "occupancy_camera": occ_cam[occ_mask].astype(np.float32),
            "occupancy_floor": occ_floor[occ_mask].astype(np.float32),
        }
        if sem_seeds is not None:
            sem_mask = sem_seeds == seed
            data["semantic_camera"] = sem_cam[sem_mask].astype(np.float32)
            data["semantic_floor"] = sem_floor[sem_mask].astype(np.float32)
            data["semantic_labels"] = sem_labels[sem_mask]

        np.savez_compressed(
            out_samples_dir / f"s{seed_int:04d}.npz",
            **data,
        )

    return len(unique_seeds)


# ---------------------------------------------------------------------------
# Search volume export
# ---------------------------------------------------------------------------


def _export_search_volume(e2e_package: dict, out_path: Path):
    """Write a standalone search_volume.json from the e2e package."""
    sv = e2e_package.get("search_volume_floor_frame", {})
    transforms = e2e_package.get("transforms", {})
    intrinsics = e2e_package.get("intrinsics", {})

    doc = {
        "description": (
            "Union-optimized planner volume in floor frame. "
            "Floor frame: X = world horizontal, Y = height above floor (Y=0 is floor plane), "
            "Z = world depth. Origin = camera projection onto floor."
        ),
        "frame": "floor",
        "conventions": transforms.get("conventions", {}),
        "definition": sv.get("definition"),
        "polygon_xz": sv.get("polygon_xz", []),
        "polygon_area_m2": sv.get("polygon_area_m2", 0.0),
        "aabb": {
            "min_xyz": sv.get("min_xyz", [0, 0, 0]),
            "max_xyz": sv.get("max_xyz", [0, 0, 0]),
            "center_xyz": sv.get("center_xyz", [0, 0, 0]),
            "extent_xyz": sv.get("extent_xyz", [0, 0, 0]),
            "volume_m3": sv.get("volume_m3", 0.0),
        },
        "far_plane_m": sv.get("far_plane_m", 0.0),
        "ceiling_m": sv.get("ceiling_m", 0.0),
        "audit_only": sv.get("audit_only", {}),
        "camera_height_above_floor_m": transforms.get("camera_height_above_floor_m", 0.0),
        "T_floor_from_camera": transforms.get("T_floor_from_camera"),
        "T_camera_to_world": transforms.get("T_camera_to_world"),
        "K_crop": intrinsics.get("K_crop"),
        "K_canvas": intrinsics.get("K_canvas"),
        "crop_xyxy": intrinsics.get("crop_xyxy"),
        "canvas_size": intrinsics.get("canvas_size"),
        "voxel_size_m": e2e_package.get("voxels", {}).get("voxel_size_m", 0.05),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)


def _unproject_depth_to_camera_points(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Unproject metric depth map using camera intrinsics into camera-frame XYZ."""
    if depth.ndim != 2 or K.shape != (3, 3):
        return np.empty((0, 3), dtype=np.float32)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    if fx <= 0 or fy <= 0:
        return np.empty((0, 3), dtype=np.float32)

    H, W = depth.shape
    rows, cols = np.indices((H, W), dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return np.empty((0, 3), dtype=np.float32)

    z = depth[valid].astype(np.float32)
    u = cols[valid]
    v = rows[valid]
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _write_expanded_intrinsics(e2e_package: dict, out_path: Path) -> bool:
    """Persist expanded-image intrinsics used for outpainting geometry."""
    intr = e2e_package.get("intrinsics", {})
    K_canvas = intr.get("K_canvas")
    canvas_size = intr.get("canvas_size")
    if K_canvas is None or canvas_size is None:
        return False
    doc = {
        "description": "Expanded canvas intrinsics for outpainted image geometry.",
        "source": "e2e_3d_pipeline package intrinsics",
        "K_expanded": K_canvas,
        "canvas_size_wh": canvas_size,
        "expand_left": intr.get("expand_left"),
        "expand_right": intr.get("expand_right"),
        "expand_top": intr.get("expand_top"),
        "expand_bottom": intr.get("expand_bottom"),
        "crop_size_wh": intr.get("crop_size"),
        "crop_xyxy": intr.get("crop_xyxy"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    return True


# ---------------------------------------------------------------------------
# Main assembly
# ---------------------------------------------------------------------------


def assemble(task_dir: str, output_dir: str, e2e_dir: str | None = None):
    task_dir = Path(task_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PLANNER PACKAGE ASSEMBLY")
    print("=" * 72)

    # ── Load manifest ────────────────────────────────────────────────
    manifest_path = task_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: No manifest.json in {task_dir}", file=sys.stderr)
        sys.exit(1)

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    task_id = manifest["task_id"]
    image_id = manifest["image_id"]
    hypernym = manifest["hypernym"]

    print(f"\nTask:     {task_id}")
    print(f"Image:    {image_id}")
    print(f"Hypernym: {hypernym}")
    print(f"Samples:  {manifest['nsamples']}")

    gt_dir = ROOT / "benchmark" / "data" / "gt_package" / image_id

    # ── Step 1: Run e2e 3D pipeline if needed ────────────────────────
    if e2e_dir is None:
        e2e_dir = Path(tempfile.mkdtemp(prefix="e2e_"))
    else:
        e2e_dir = Path(e2e_dir)
        e2e_dir.mkdir(parents=True, exist_ok=True)

    if not (e2e_dir / "package.json").exists():
        # Check for gen/seg/depth
        has_gen = (task_dir / "gen").is_dir() and any((task_dir / "gen").iterdir())
        has_seg = (task_dir / "seg").is_dir()
        has_depth = (task_dir / "depth").is_dir()

        if not (has_gen and has_seg and has_depth):
            print("ERROR: Task dir missing gen/, seg/, or depth/. Got:")
            print(f"  gen/: {has_gen}, seg/: {has_seg}, depth/: {has_depth}")
            sys.exit(1)

        print(f"\n[Step 1] Running e2e 3D pipeline → {e2e_dir}")

        # Import and run. _run_depthpro_rgb caches gt_rgb_depthpro_depth.npy
        # in this directory, so pre-populating it on a GPU node lets a later
        # CPU-only run skip DepthPro entirely.
        sys.path.insert(0, str(ROOT))
        from tools.e2e_3d_pipeline import run_pipeline

        run_pipeline(str(task_dir), str(e2e_dir))

    e2e_package_path = e2e_dir / "package.json"
    if not e2e_package_path.exists():
        print(f"ERROR: No package.json in {e2e_dir}", file=sys.stderr)
        sys.exit(1)
    with open(e2e_package_path, encoding="utf-8") as f:
        e2e_package = json.load(f)
    print(f"\n[Step 1] e2e 3D pipeline: ✓ ({e2e_package.get('timing_s', '?')}s)")

    # ── Step 2: model_space/ ─────────────────────────────────────────
    print("\n[Step 2] Assembling model_space/...")
    ms = output_dir / "model_space"

    # 2a. GT clouds
    gt_out = ms / "gt"
    gt_out.mkdir(parents=True, exist_ok=True)

    # Scene cloud (floor frame) — the full visible scene
    _copy(gt_dir / "floor_frame" / "scene_floor.ply", gt_out / "scene_floor.ply")
    # Crop cloud — the camera-aligned region we expanded from
    _copy(gt_dir / "cloud_crop_camera.ply", gt_out / "crop_camera.ply")
    # Full-image cloud — unprojection of ORIGINAL input image depth
    _copy(gt_dir / "cloud_image_camera.ply", gt_out / "image_camera.ply")
    # Target object cloud (camera frame)
    gt_obj_ply = gt_dir / "tasks" / f"{task_id}_object.ply"
    _copy(gt_obj_ply, gt_out / "target_object_camera.ply")
    _copy(gt_dir / "image_depth.npy", gt_out / "image_depth.npy")
    _copy(gt_dir / "crop_depth.npy", gt_out / "crop_depth.npy")
    # GT anchor cloud from e2e pipeline (camera + floor frame, includes depth)
    _copy(e2e_dir / "gt_anchor_cloud.npz", gt_out / "anchor_cloud.npz")
    _copy(e2e_dir / "gt_rgb_depthpro_depth.npy", gt_out / "gt_rgb_depthpro_depth.npy")
    _copy(e2e_dir / "gt_rgb_depthpro_depth.png", gt_out / "gt_rgb_depthpro_depth.png")
    # All GT objects in floor frame
    ff_objects = gt_dir / "floor_frame" / "objects"
    if ff_objects.is_dir():
        gt_objects_out = gt_out / "objects_floor"
        gt_objects_out.mkdir(parents=True, exist_ok=True)
        for ply in sorted(ff_objects.glob("*.ply")):
            _copy(ply, gt_objects_out / ply.name)
    # Floor plane
    _copy(gt_dir / "floor_plane.ply", gt_out / "floor_plane.ply")

    # Always export explicit full-image depth unprojection (camera frame).
    cam_json = gt_dir / "camera.json"
    depth_npy = gt_dir / "image_depth.npy"
    if cam_json.exists() and depth_npy.exists():
        try:
            with open(cam_json) as f:
                cam_data = json.load(f)
            K = np.array(cam_data.get("K", []), dtype=np.float32)
            depth = np.load(depth_npy).astype(np.float32)
            pts = _unproject_depth_to_camera_points(depth, K)
            np.savez_compressed(
                gt_out / "image_depth_unprojected_camera.npz",
                points_camera=pts,
                image_size=cam_data.get("image_size"),
                K=K,
            )
            print(f"  image_depth_unprojected_camera.npz: ✓ ({len(pts)} points)")
        except Exception as exc:
            print(f"  image_depth_unprojected_camera.npz: FAILED ({exc})")

    gt_count = len(list(gt_out.rglob("*")))
    print(f"  gt/: {gt_count} files")

    # 2b. Per-seed sample clouds
    samples_out = ms / "samples"
    n_seeds = _extract_per_seed_clouds(e2e_dir, samples_out)
    print(f"  samples/: {n_seeds} per-seed .npz files")

    # 2c. Aggregate clouds
    _copy(e2e_dir / "occupancy_cloud.npz", ms / "occupancy_cloud.npz")
    _copy(e2e_dir / "semantic_cloud.npz", ms / "semantic_cloud.npz")

    # 2d. Voxels
    _copy(e2e_dir / "voxels.npz", ms / "voxels.npz")

    # 2e. Search volume
    _export_search_volume(e2e_package, ms / "search_volume.json")
    print("  search_volume.json: ✓")

    # ── Step 3: observations/ ────────────────────────────────────────
    print("\n[Step 3] Assembling observations/...")
    obs = output_dir / "observations"

    # 3a. Generated images
    gen_src = task_dir / "gen"
    gen_out = obs / "gen"
    gen_out.mkdir(parents=True, exist_ok=True)
    gen_count = 0
    if gen_src.is_dir():
        for img in sorted(gen_src.glob("s*.png")):
            _symlink_or_copy(img, gen_out / img.name)
            gen_count += 1
    print(f"  gen/: {gen_count} images")

    # 3b. Segmentation
    seg_src = task_dir / "seg"
    seg_out = obs / "seg"
    seg_out.mkdir(parents=True, exist_ok=True)
    seg_count = 0
    if seg_src.is_dir():
        for f in sorted(seg_src.iterdir()):
            _symlink_or_copy(f, seg_out / f.name)
            seg_count += 1
    print(f"  seg/: {seg_count} files")

    # 3c. Depth
    depth_src = task_dir / "depth"
    depth_out = obs / "depth"
    depth_out.mkdir(parents=True, exist_ok=True)
    depth_count = 0
    if depth_src.is_dir():
        for f in sorted(depth_src.iterdir()):
            _symlink_or_copy(f, depth_out / f.name)
            depth_count += 1
    print(f"  depth/: {depth_count} files")

    # 3d. Crop image
    crop_src = task_dir / "crop.png"
    if crop_src.exists() or crop_src.is_symlink():
        # Resolve if symlink
        real = crop_src.resolve()
        _copy(real, obs / "crop.png")
    else:
        # Try GT
        _copy(gt_dir / "crop_rgb.png", obs / "crop.png")
    print("  crop.png: ✓")

    # ── Step 4: metadata/ ────────────────────────────────────────────
    print("\n[Step 4] Assembling metadata/...")
    meta = output_dir / "metadata"
    meta.mkdir(parents=True, exist_ok=True)

    # 4a. Task definition from benchmark
    task_entry = _load_task_entry(task_id)
    if task_entry:
        with open(meta / "task.json", "w") as f:
            json.dump(task_entry, f, indent=2)
        print("  task.json: ✓ (benchmark definition)")
    else:
        print("  task.json: MISSING (not found in robotics_tasks.jsonl)")

    # 4b. Camera
    _copy(gt_dir / "camera.json", meta / "camera.json")
    print("  camera.json: ✓")
    if _write_expanded_intrinsics(e2e_package, meta / "camera_expanded.json"):
        print("  camera_expanded.json: ✓")
    else:
        print("  camera_expanded.json: MISSING (no K_canvas in e2e package)")

    # 4c. Pipeline manifest
    _copy(manifest_path, meta / "manifest.json")
    print("  manifest.json: ✓")

    # 4d. VLM prompt
    vlm = _load_vlm_prompt(task_id)
    if vlm:
        with open(meta / "vlm_prompt.json", "w") as f:
            json.dump(vlm, f, indent=2)
        print(f"  vlm_prompt.json: ✓ (FLUX prompt: {len(vlm.get('prompt', ''))} chars)")
    else:
        print("  vlm_prompt.json: MISSING")

    # 4e. Room manifest (object inventory)
    _copy(gt_dir / "room_manifest.json", meta / "room_manifest.json")
    print("  room_manifest.json: ✓")

    # ── Step 5: metrics/ ─────────────────────────────────────────────
    print("\n[Step 5] Assembling metrics/...")
    met = output_dir / "metrics"
    met.mkdir(parents=True, exist_ok=True)

    _copy(e2e_package_path, met / "package.json")
    print("  package.json: ✓ (full e2e 3D pipeline results)")

    # Copy diagnostic figures
    fig_src = e2e_dir / "figures"
    if fig_src.is_dir():
        fig_out = met / "figures"
        fig_out.mkdir(parents=True, exist_ok=True)
        fig_count = 0
        for fig in sorted(fig_src.glob("*.png")):
            _copy(fig, fig_out / fig.name)
            fig_count += 1
        print(f"  figures/: {fig_count} diagnostic plots")

    # ── Step 6: Write index ──────────────────────────────────────────
    print("\n[Step 6] Writing package index...")

    # Count totals
    total_files = sum(1 for _ in output_dir.rglob("*") if _.is_file())
    total_size = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())

    index = {
        "schema_version": "1.0",
        "task_id": task_id,
        "image_id": image_id,
        "hypernym": hypernym,
        "side": manifest.get("side", ""),
        "building_id": manifest.get("building_id", ""),
        "room_type": manifest.get("room_type", ""),
        "nsamples": manifest["nsamples"],
        "prompt": manifest.get("prompt", ""),
        "target_ade20k": manifest.get("target_ade20k", ""),
        "structure": {
            "model_space": {
                "gt": "GT scene, crop, target-object point clouds (camera + floor frame)",
                "samples": f"{n_seeds} per-seed 3D point clouds (.npz)",
                "occupancy_cloud.npz": "All full-canvas non-floor sample points + GT anchor points (camera + floor)",
                "semantic_cloud.npz": "Target-class-only points (camera + floor)",
                "voxels.npz": "Occupancy + semantic voxel grids (5cm resolution)",
                "search_volume.json": "Frustum-floor planner polygon + affine height envelope in floor frame",
            },
            "observations": {
                "gen": f"{gen_count} FLUX-generated outpainted images",
                "seg": "SegFormer masks + detections (per-seed)",
                "depth": "DepthPro depth maps + statistics (per-seed)",
                "crop.png": "Original camera crop image",
            },
            "metadata": {
                "task.json": "Benchmark task definition (object, geometry, room)",
                "camera.json": "Intrinsics, extrinsics, floor transform",
                "manifest.json": "Pipeline run params (prompts, timings, seeds)",
                "vlm_prompt.json": "VLM scene description → FLUX generation prompt",
                "room_manifest.json": "Room object inventory with 3D positions",
            },
            "metrics": {
                "package.json": "Full e2e 3D evaluation (Chamfer, Voxel F1, ES, Coverage)",
                "figures": "Diagnostic plots",
            },
        },
        "search_volume": e2e_package.get("search_volume_floor_frame", {}),
        "cloud_stats": e2e_package.get("clouds", {}),
        "voxel_stats": e2e_package.get("voxels", {}),
        "total_files": total_files,
        "total_size_mb": round(total_size / 1024 / 1024, 1),
    }

    with open(output_dir / "index.json", "w") as f:
        json.dump(index, f, indent=2)

    print(f"\n{'=' * 72}")
    print(f"PACKAGE ASSEMBLED: {output_dir}")
    print(f"  {total_files} files, {total_size / 1024 / 1024:.1f} MB")
    print("  index.json — package manifest")
    print(f"{'=' * 72}")

    return index


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Assemble planner-ready task package",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--task", required=True, help="Path to ablation task directory (with gen/, seg/, depth/)")
    parser.add_argument("--output", required=True, help="Output directory for the assembled package")
    parser.add_argument("--e2e", default=None, help="Pre-computed e2e 3D pipeline output (skips recomputation)")
    args = parser.parse_args()
    assemble(args.task, args.output, args.e2e)


if __name__ == "__main__":
    main()
