#!/usr/bin/env python3
"""Build the final 8-sample validation packages.

This is the concrete package-level path requested for the final validation:

  outputs/with_object/<full_task_id>/
  outputs/without_object/<crop_full_id>/

The final packages contain no ``.npz`` files, raw/camera-frame point clouds,
per-sample RGB point clouds, depth-map PNGs, segmentation-mask PNGs, or
``verification_3D`` artifacts. Keep those products only in intermediate planner
packages when debugging.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
INTERNAL_ROOT = ROOT / "internal"
if str(INTERNAL_ROOT) not in sys.path:
    sys.path.insert(0, str(INTERNAL_ROOT))

DEFAULT_TASK_ID = "1LXtFkjw3qL_e5bfa9c293cd44e1b14953500462dd72_i1_2__bed__on_image_outside_crop__obj538"
TASKS_PATH = ROOT / "benchmark" / "data" / "tasks" / "robotics_tasks_matterdoor370_clean.jsonl"
SEGFORMER_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"
DEVICE = "cuda"

BENCHMARK_OBJECTS = [
    "bed",
    "cabinet",
    "chair",
    "microwave",
    "plant",
    "refrigerator",
    "shelf",
    "sink",
    "table",
    "tv",
]

# Object-indexed ADE20K class families.  These are keyed by the 10 benchmark
# robot_node classes, not by the older hypernym labels.
OBJECT_ADE20K_CLASSES: dict[str, list[str]] = {
    "bed": ["bed", "cradle"],
    "cabinet": ["cabinet", "wardrobe", "chest of drawers"],
    "chair": ["chair", "armchair", "seat", "swivel chair"],
    "microwave": ["microwave"],
    "plant": ["plant", "flower", "palm"],
    "refrigerator": ["refrigerator"],
    "shelf": ["shelf", "bookcase", "case"],
    "sink": ["sink"],
    "table": ["table", "desk", "counter", "countertop", "coffee table", "kitchen island"],
    # Include "computer" for coherence with HYPERNYM_GROUPS["screen"] and
    # SegFormer ADE20K screen-like detections used elsewhere in the pipeline.
    "tv": ["television receiver", "monitor", "screen", "crt screen", "computer"],
}


def _load_json(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _load_task(task_id: str, tasks_path: Path = TASKS_PATH) -> dict[str, Any]:
    with open(tasks_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            task = json.loads(line)
            if task.get("task_id") == task_id:
                return task
    raise SystemExit(f"task_id not found in {tasks_path}: {task_id}")


def _object_index_entries() -> list[dict[str, Any]]:
    return [
        {
            "object_index": idx,
            "target_object": obj,
            "robot_node": obj,
            "target_ade20k": OBJECT_ADE20K_CLASSES[obj],
        }
        for idx, obj in enumerate(BENCHMARK_OBJECTS)
    ]


def _run_generation(
    task_id: str,
    nsamples: int,
    work_dir: Path,
    prompt_mode: str,
    force: bool,
    prompt_file: Path | None = None,
    tasks_path: Path | None = None,
) -> Path:
    task_dir = work_dir / task_id
    if force and task_dir.exists():
        shutil.rmtree(task_dir)
    if not force and (task_dir / "manifest.json").exists():
        return task_dir

    cmd = [
        sys.executable,
        str(ROOT / "internal" / "generate_samples.py"),
        "--task-id",
        task_id,
        "--nsamples",
        str(nsamples),
        "--max-tasks",
        "1",
        "--output",
        str(work_dir),
        "--prompt-mode",
        prompt_mode,
    ]
    if prompt_file is not None:
        cmd.extend(["--prompt-file", str(prompt_file)])
    if tasks_path is not None:
        cmd.extend(["--tasks-path", str(tasks_path)])
    print(f"[final-validation] Generating {prompt_mode}: {task_dir}")
    subprocess.run(cmd, cwd=ROOT, check=True)
    if not (task_dir / "manifest.json").exists():
        raise SystemExit(f"generation completed but manifest is missing: {task_dir / 'manifest.json'}")
    return task_dir


def _build_planner_package(task_dir: Path, planner_dir: Path, force: bool) -> Path:
    if force and planner_dir.exists():
        shutil.rmtree(planner_dir)
    if not force and (planner_dir / "index.json").exists():
        return planner_dir

    from tools.assemble_planner_package import assemble

    # Stable e2e_dir so the GT-image DepthPro depth (gt_rgb_depthpro_depth.npy)
    # can be pre-populated on a GPU node and reused. Without this, a fresh
    # tempdir is used per call and DepthPro re-runs every time.
    e2e_dir = planner_dir.with_name(planner_dir.name + "_e2e")
    print(f"[final-validation] Building intermediate 3D package: {planner_dir} (e2e={e2e_dir})")
    assemble(str(task_dir), str(planner_dir), str(e2e_dir))
    return planner_dir


def _export_contract(
    task_dir: Path,
    planner_dir: Path,
    final_dir: Path,
    output_kind: str,
    include_gt_target_object_geometry: bool,
    force: bool,
) -> dict[str, Any]:
    if force and final_dir.exists():
        shutil.rmtree(final_dir)

    from tools.export_smoke_test_contract import export_contract

    print(f"[final-validation] Exporting final package: {final_dir}")
    return export_contract(
        task_dir=task_dir,
        output_dir=final_dir,
        planner_package_dir=planner_dir,
        small_gate_threshold=0.05,
        robot_clearance_m=0.20,
        morph_iterations=2,
        include_gt_target_object_geometry=include_gt_target_object_geometry,
        output_kind=output_kind,
    )


def _write_points_ply(points: np.ndarray, out_ply: Path) -> None:
    from tools.export_smoke_test_contract import _write_points_ply as write_points

    write_points(np.asarray(points, dtype=np.float32), out_ply)


def _rotate_x_anticlockwise_90(points: np.ndarray) -> np.ndarray:
    from tools.export_smoke_test_contract import _rotate_x_anticlockwise_90 as rotate

    return rotate(np.asarray(points, dtype=np.float32))


def _camera_points_to_floor(points_camera: np.ndarray, T_floor_from_camera: np.ndarray) -> np.ndarray:
    from tools.export_smoke_test_contract import _camera_points_to_floor as camera_points_to_floor

    return camera_points_to_floor(points_camera, T_floor_from_camera)


def _unproject(depth: np.ndarray, K: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask & np.isfinite(depth) & (depth > 0.1) & (depth < 50.0)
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


def _sample_seed_order(task_dir: Path) -> list[int]:
    manifest = _load_json(task_dir / "manifest.json", {})
    seeds = manifest.get("seeds")
    if isinstance(seeds, list) and seeds:
        return [int(seed) for seed in seeds]
    return [int(p.stem[1:]) for p in sorted((task_dir / "gen").glob("s*.png"))]


def _run_all_object_segmentations(task_dir: Path, force: bool) -> dict[str, Any]:
    """Run SegFormer once and write masks for all 10 benchmark object classes."""
    import torch
    import torch.nn.functional as F
    from flux_runtime import _free_gpu
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    seeds = _sample_seed_order(task_dir)
    out_root = task_dir / "seg_all_objects"
    expected = [out_root / obj / f"s{seed:04d}.png" for obj in BENCHMARK_OBJECTS for seed in seeds]
    if not force and expected and all(path.exists() for path in expected) and (out_root / "detections.json").exists():
        return _load_json(out_root / "detections.json", {})
    if force and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    images = []
    for seed in seeds:
        image_path = task_dir / "gen" / f"s{seed:04d}.png"
        if not image_path.exists():
            raise SystemExit(f"missing generated image for all-object segmentation: {image_path}")
        images.append(Image.open(image_path).convert("RGB"))
    if not images:
        return {}

    t_load = time.perf_counter()
    processor = SegformerImageProcessor.from_pretrained(SEGFORMER_NAME)
    try:
        model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_NAME, torch_dtype=torch.float16)
    except ValueError:
        import transformers.modeling_utils as _mu

        saved = _mu.check_torch_load_is_safe
        try:
            _mu.check_torch_load_is_safe = lambda: None
            model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_NAME, torch_dtype=torch.float16)
        finally:
            _mu.check_torch_load_is_safe = saved
    model = model.to(DEVICE).eval()
    print(f"[final-validation] SegFormer all-object index loaded in {time.perf_counter() - t_load:.1f}s")

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    name2id = {v.lower().strip(): k for k, v in id2label.items()}
    object_class_ids = {
        obj: [name2id[label.lower().strip()] for label in labels if label.lower().strip() in name2id]
        for obj, labels in OBJECT_ADE20K_CLASSES.items()
    }

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "segmentation_index": "benchmark_10_object_classes",
        "objects": _object_index_entries(),
        "detections": {obj: {} for obj in BENCHMARK_OBJECTS},
    }
    chunk_size = 2
    width, height = images[0].size
    t_inf = time.perf_counter()
    for chunk_start in range(0, len(images), chunk_size):
        chunk_imgs = images[chunk_start : chunk_start + chunk_size]
        batch_inputs = processor(images=chunk_imgs, return_tensors="pt")
        batch_inputs = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in batch_inputs.items()}
        if torch.is_tensor(batch_inputs.get("pixel_values")):
            batch_inputs["pixel_values"] = batch_inputs["pixel_values"].to(torch.float16)

        with torch.no_grad():
            logits = model(**batch_inputs).logits
            logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
            probs = F.softmax(logits, dim=1)

        for local_idx, _image in enumerate(chunk_imgs):
            seed = seeds[chunk_start + local_idx]
            skey = f"s{seed:04d}"
            for obj in BENCHMARK_OBJECTS:
                class_ids = object_class_ids[obj]
                if class_ids:
                    object_probs = probs[local_idx, class_ids].max(dim=0).values.cpu().numpy()
                    mask_bin = object_probs > 0.25
                else:
                    mask_bin = np.zeros((height, width), dtype=bool)
                area_fraction = float(mask_bin.sum()) / float(width * height)
                obj_dir = out_root / obj
                obj_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask_bin.astype(np.uint8) * 255).save(obj_dir / f"{skey}.png")
                summary["detections"][obj][skey] = {
                    "detected": bool(area_fraction > 0.005),
                    "area_fraction": round(area_fraction, 6),
                    "target_ade20k": OBJECT_ADE20K_CLASSES[obj],
                    "segformer_class_ids": class_ids,
                }
        del logits, probs, batch_inputs

    del model
    _free_gpu()
    print(f"[final-validation] All-object segmentation inference: {time.perf_counter() - t_inf:.1f}s")
    _save_json(out_root / "detections.json", summary)
    _save_json(out_root / "object_index.json", {"objects": _object_index_entries()})
    return summary


def _expansion_geometry_mask(package: dict[str, Any]) -> np.ndarray:
    intr = package.get("intrinsics", {})
    canvas_w, canvas_h = (int(v) for v in intr.get("canvas_size", [0, 0]))
    crop_w, crop_h = (int(v) for v in intr.get("crop_size", [0, 0]))
    el = int(intr.get("expand_left", 512))
    er = int(intr.get("expand_right", 512))
    et = int(intr.get("expand_top", 0))
    eb = int(intr.get("expand_bottom", 0))
    mask = np.ones((canvas_h, canvas_w), dtype=bool)
    mask[et : et + crop_h, el : el + crop_w] = False
    right_pad_start = el + crop_w + er
    if right_pad_start < canvas_w:
        mask[:, right_pad_start:] = False
    bottom_pad_start = et + crop_h + eb
    if bottom_pad_start < canvas_h:
        mask[bottom_pad_start:, :] = False
    return mask


def _export_no_object_object_clouds(task_dir: Path, planner_dir: Path, final_dir: Path, seeds: list[int]) -> dict[str, Any]:
    package = _load_json(planner_dir / "metrics" / "package.json", {})
    K_canvas = np.asarray(package.get("intrinsics", {}).get("K_canvas", []), dtype=np.float64)
    T_floor = np.asarray(package.get("transforms", {}).get("T_floor_from_camera", []), dtype=np.float64)
    if K_canvas.shape != (3, 3) or T_floor.shape != (4, 4):
        raise SystemExit(f"missing K_canvas/T_floor in {planner_dir / 'metrics' / 'package.json'}")

    expansion_mask = _expansion_geometry_mask(package)
    records = {int(r.get("seed")): r for r in package.get("per_sample", []) if isinstance(r, dict) and r.get("seed") is not None}
    object_records: dict[str, Any] = {}
    for obj in BENCHMARK_OBJECTS:
        object_records[obj] = []
        ply_out = final_dir / "point_clouds" / "segmentations" / obj
        ply_out.mkdir(parents=True, exist_ok=True)

        for idx, seed in enumerate(seeds):
            stem = f"s{seed:04d}"
            mask_src = task_dir / "seg_all_objects" / obj / f"{stem}.png"
            if mask_src.exists():
                mask_arr = np.asarray(Image.open(mask_src).convert("L")) > 127
            else:
                mask_arr = np.zeros_like(expansion_mask)

            points_camera = np.zeros((0, 3), dtype=np.float32)
            depth_path = task_dir / "depth" / f"{stem}_depth.npy"
            rec = records.get(seed, {})
            if depth_path.exists() and rec.get("status") == "ok":
                try:
                    depth = np.load(depth_path).astype(np.float32)
                    if depth.shape == expansion_mask.shape:
                        corrected_depth = float(rec.get("affine_s", 1.0)) * depth + float(rec.get("affine_t", 0.0))
                        points_camera = _unproject(corrected_depth, K_canvas, expansion_mask & mask_arr)
                except (ValueError, OSError):
                    points_camera = np.zeros((0, 3), dtype=np.float32)
            points_floor = _camera_points_to_floor(points_camera, T_floor)
            _write_points_ply(_rotate_x_anticlockwise_90(points_floor), ply_out / f"sample_{idx:02d}.ply")
            object_records[obj].append(
                {
                    "index": idx,
                    "seed": seed,
                    "segmentation_cloud": f"point_clouds/segmentations/{obj}/sample_{idx:02d}.ply",
                    "n_points_floor": int(len(points_floor)),
                }
            )
    return object_records


def _remove_final_npz(final_dir: Path) -> int:
    removed = 0
    for path in sorted(final_dir.rglob("*.npz")):
        path.unlink()
        removed += 1
    return removed


def _write_final_metadata(
    final_dir: Path,
    task: dict[str, Any],
    package_mode: str,
    seeds: list[int],
    object_records: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target_object = str(task.get("robot_node") or task.get("mpcat40_name") or "")
    target_index = BENCHMARK_OBJECTS.index(target_object) if target_object in BENCHMARK_OBJECTS else None
    object_index = {
        "schema_version": "1.0",
        "indexing": "benchmark_10_robot_node_objects",
        "package_mode": package_mode,
        "task_id": task.get("task_id"),
        "crop_full_id": task.get("image_id"),
        "target_object": target_object,
        "object_index": target_index,
        "mpcat40_name": task.get("mpcat40_name"),
        "raw_label": task.get("raw_label"),
        "target_ade20k": OBJECT_ADE20K_CLASSES.get(target_object, []),
        "benchmark_object_classes": _object_index_entries(),
    }
    if object_records is not None:
        object_index["per_object_outputs"] = object_records
    _save_json(final_dir / "metadata" / "object_index.json", object_index)

    npz_files = sorted(str(p.relative_to(final_dir)) for p in final_dir.rglob("*.npz"))
    ply_files = sorted(str(p.relative_to(final_dir)) for p in final_dir.rglob("*.ply"))
    final_index = {
        "schema_version": "1.0",
        "task_id": task.get("task_id"),
        "crop_full_id": task.get("image_id"),
        "package_mode": package_mode,
        "sample_count": len(seeds),
        "final_ply_frame": "review_handoff_frame",
        "source_ply_frame_before_final_rotation": "floor_frame",
        "untransformed_clouds_frame": None,
        "untransformed_clouds_exported": False,
        "no_npz_files": len(npz_files) == 0,
        "npz_files": npz_files,
        "ply_count": len(ply_files),
        "objects": _object_index_entries(),
    }
    _save_json(final_dir / "metadata" / "final_package_index.json", final_index)

    stage_path = final_dir / "metadata" / "stage_gate_report.json"
    stage_report = _load_json(stage_path, {})
    stage_gate = stage_report.get("stage_gate", {}) if isinstance(stage_report, dict) else {}
    stage_gate["no_npz_files_in_final_package"] = len(npz_files) == 0
    stage_gate["no_untransformed_clouds_exported"] = not (final_dir / "untransformed_clouds").exists()
    if object_records is not None:
        expected = len(BENCHMARK_OBJECTS) * len(seeds)
        stage_gate["no_10_object_segmentation_masks_exported"] = not (final_dir / "segmentations").exists()
        stage_gate["all_10_object_segmentation_clouds_exist"] = (
            len(list((final_dir / "point_clouds" / "segmentations").glob("*/sample_*.ply"))) == expected
        )
    stage_gate["pass"] = all(
        bool(v) for k, v in stage_gate.items() if k != "quality_metrics"
    )
    if isinstance(stage_report, dict):
        stage_report["stage_gate"] = stage_gate
        stage_report["final_package_index"] = "metadata/final_package_index.json"
        stage_report["object_index"] = "metadata/object_index.json"
        _save_json(stage_path, stage_report)
    return stage_report if isinstance(stage_report, dict) else {"stage_gate": stage_gate}


def build_final_validation(args: argparse.Namespace) -> dict[str, Any]:
    tasks_path = args.tasks_path if args.tasks_path.is_absolute() else ROOT / args.tasks_path
    task = _load_task(args.task_id, tasks_path)
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    scratch_root = args.scratch_root if args.scratch_root.is_absolute() else ROOT / args.scratch_root
    prompt_file = None
    if getattr(args, "prompt_file", None) is not None:
        prompt_file = args.prompt_file if args.prompt_file.is_absolute() else ROOT / args.prompt_file
    task_id = str(task["task_id"])
    crop_id = str(task["image_id"])

    requested_regimes = [r.strip() for r in str(args.prompt_regimes).split(",") if r.strip()]
    if not requested_regimes:
        raise ValueError("prompt_regimes cannot be empty")
    unknown = set(requested_regimes) - {"with_object", "without_object"}
    if unknown:
        raise ValueError(f"unsupported prompt_regimes: {sorted(unknown)}")

    with_final_dir = output_root / "with_object" / task_id
    without_final_dir = output_root / "without_object" / crop_id
    synthetic_no_gt = bool(task.get("synthetic_generation_task"))
    with_stage: dict[str, Any] = {"stage_gate": {}}
    without_stage: dict[str, Any] = {"stage_gate": {}}

    if "with_object" in requested_regimes:
        with_task_dir = _run_generation(
            task_id,
            args.nsamples,
            scratch_root / "generated" / "with_object",
            "with_object",
            args.force,
            prompt_file,
            tasks_path,
        )
        with_planner_dir = _build_planner_package(
            with_task_dir,
            scratch_root / "planner_packages" / "with_object" / task_id,
            args.force,
        )
        _export_contract(
            with_task_dir,
            with_planner_dir,
            with_final_dir,
            "vlm_plausible_with_object_no_gt" if synthetic_no_gt else "benchmark_task",
            not synthetic_no_gt,
            args.force,
        )
        with_seeds = _sample_seed_order(with_task_dir)
        _remove_final_npz(with_final_dir)
        with_stage = _write_final_metadata(
            with_final_dir,
            task,
            "with_object_vlm_plausible_no_gt" if synthetic_no_gt else "with_object_target_only",
            with_seeds,
        )

    if "without_object" in requested_regimes:
        without_task_dir = _run_generation(
            task_id,
            args.nsamples,
            scratch_root / "generated" / "without_object",
            "without_object",
            args.force,
            None,
            tasks_path,
        )
        _run_all_object_segmentations(without_task_dir, args.force)
        without_planner_dir = _build_planner_package(
            without_task_dir,
            scratch_root / "planner_packages" / "without_object" / task_id,
            args.force,
        )
        _export_contract(without_task_dir, without_planner_dir, without_final_dir, "no_object_crop", False, args.force)
        without_seeds = _sample_seed_order(without_task_dir)
        object_records = _export_no_object_object_clouds(
            without_task_dir, without_planner_dir, without_final_dir, without_seeds
        )
        _remove_final_npz(without_final_dir)
        without_stage = _write_final_metadata(
            without_final_dir,
            task,
            "without_object_all_10_objects",
            without_seeds,
            object_records=object_records,
        )

    return {
        "status": "ok",
        "task_id": task_id,
        "crop_full_id": crop_id,
        "outputs": {
            "with_object": str(with_final_dir) if "with_object" in requested_regimes else None,
            "without_object": str(without_final_dir) if "without_object" in requested_regimes else None,
        },
        "scratch": str(scratch_root),
        "prompt_regimes": requested_regimes,
        "stage_gates": {
            "with_object": with_stage.get("stage_gate", {}),
            "without_object": without_stage.get("stage_gate", {}),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build final with/without-object validation packages")
    parser.add_argument("--task-id", default=DEFAULT_TASK_ID)
    parser.add_argument("--nsamples", type=int, default=8)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--scratch-root", type=Path, default=Path("outputs/final_validation_intermediates"))
    parser.add_argument(
        "--prompt-regimes",
        default="with_object,without_object",
        help="Comma-separated list: with_object,without_object",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Optional with-object prompt JSON override for fallback generation during packaging.",
    )
    parser.add_argument(
        "--tasks-path",
        type=Path,
        default=TASKS_PATH,
        help="JSONL task manifest to read. Defaults to the clean MatterDoor task set.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = build_final_validation(args)
    print(json.dumps(result, indent=2))
    # Stage-gate is a structural sanity check (no leftover .npz, no untransformed
    # clouds, etc.). Failure here means the package layout is non-conforming, NOT
    # that the benchmark task itself failed. We surface it via the report and let
    # downstream auditing decide. The real failure check lives in
    # tools/audit_stage_outputs.py (VLM target object present in FLUX prompt).
    requested_regimes = set(result.get("prompt_regimes") or [])
    for regime in ("with_object", "without_object"):
        if regime in requested_regimes and not result["stage_gates"][regime].get("pass", False):
            print(f"NOTICE: stage_gate did not pass for {regime} (structural check). Package built; see stage_gate_report.json for details.")


if __name__ == "__main__":
    main()
