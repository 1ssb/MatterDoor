#!/usr/bin/env python3
"""Write shared final_set dataset and manifest summaries."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_ply_vertex_count(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("element vertex "):
                return int(stripped.split()[-1])
            if stripped == "end_header":
                break
    return None


def read_sor_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_id = row.get("task_id", "")
            parsed: dict[str, Any] = {}
            for key, value in row.items():
                if value is None:
                    parsed[key] = value
                    continue
                if key in {"n_input", "n_output", "n_removed", "neighbors"}:
                    parsed[key] = int(float(value))
                elif key in {
                    "removed_fraction",
                    "std_ratio",
                    "max_keep_quantile",
                    "min_keep_fraction",
                    "threshold_m",
                    "median_knn_mean_m",
                    "mean_knn_mean_m",
                    "std_knn_mean_m",
                    "mad_knn_mean_m",
                    "robust_sigma_m",
                }:
                    parsed[key] = float(value)
                elif key == "min_keep_floor_applied":
                    parsed[key] = value.lower() == "true"
                else:
                    parsed[key] = value
            rows[task_id] = parsed
    return rows


def parse_task_id(task_id: str) -> dict[str, str]:
    parts = task_id.split("__")
    scene_crop_id = parts[0] if parts else task_id
    object_category = parts[1] if len(parts) > 1 else ""
    task_type = parts[2] if len(parts) > 2 else ""
    object_id = parts[3] if len(parts) > 3 else ""
    building_id = scene_crop_id.split("_", 1)[0]
    return {
        "building_id": building_id,
        "scene_crop_id": scene_crop_id,
        "object_category": object_category,
        "task_type": task_type,
        "object_id": object_id,
    }


def summarize_numbers(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
    }


def task_rows(final_root: Path, sor_rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_dir in sorted(path for path in final_root.iterdir() if path.is_dir()):
        task_id = task_dir.name
        manifest_path = task_dir / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        parsed = parse_task_id(task_id)
        counts = manifest.get("counts", {})
        gt_region = manifest.get("gt_region", {})
        gt_observed_manifest = manifest.get("GT_observed", {})
        sor = sor_rows.get(task_id, {})
        occupancy_count = len(list((task_dir / "samples" / "occupancy").glob("*.ply")))
        segmentation_count = len(list((task_dir / "samples" / "segmentations").glob("*.ply")))

        rows.append({
            "task_id": task_id,
            **parsed,
            "gt_region_id": gt_region.get("target_region_id", ""),
            "gt_mesh_source": manifest.get("gt_mesh_source", gt_region.get("source_region_mesh", "")),
            "coordinate_frame": manifest.get("coordinate_frame", ""),
            "manifest_gt_observed_status": gt_observed_manifest.get("status", ""),
            "manifest_gt_observed_vertices_pre_sor": gt_observed_manifest.get("vertices", ""),
            "current_gt_observed_vertices": read_ply_vertex_count(task_dir / "GT_observed.ply"),
            "gt_mesh_vertices": read_ply_vertex_count(task_dir / "GT_mesh.ply"),
            "gt_target_bbox_vertices": read_ply_vertex_count(task_dir / "GT_target_bbox.ply"),
            "occupancy_samples": occupancy_count,
            "segmentation_samples": segmentation_count,
            "manifest_occupancy_samples": counts.get("occupancy_samples", ""),
            "manifest_segmentation_samples": counts.get("segmentation_samples", ""),
            "sor_status": sor.get("status", ""),
            "sor_device": sor.get("device", ""),
            "sor_neighbors": sor.get("neighbors", ""),
            "sor_std_ratio": sor.get("std_ratio", ""),
            "sor_max_keep_quantile": sor.get("max_keep_quantile", ""),
            "sor_min_keep_fraction": sor.get("min_keep_fraction", ""),
            "sor_n_input": sor.get("n_input", ""),
            "sor_n_output": sor.get("n_output", ""),
            "sor_n_removed": sor.get("n_removed", ""),
            "sor_removed_fraction": sor.get("removed_fraction", ""),
            "task_manifest_path": str(manifest_path),
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-root", type=Path, default=Path("shared"))
    parser.add_argument("--final-set-name", default="final_set")
    args = parser.parse_args()

    final_root = args.shared_root / args.final_set_name
    if not final_root.is_dir():
        raise SystemExit(f"missing shared final_set: {final_root}")

    root_manifest_path = final_root / "final_set_manifest.json"
    sor_manifest_path = final_root / "gt_observed_strict_sor_manifest.csv"
    root_manifest = read_json(root_manifest_path)
    sor_rows = read_sor_manifest(sor_manifest_path)
    rows = task_rows(final_root, sor_rows)

    object_counts = Counter(row["object_category"] for row in rows)
    task_type_counts = Counter(row["task_type"] for row in rows)
    building_counts = Counter(row["building_id"] for row in rows)
    scene_crop_counts = Counter(row["scene_crop_id"] for row in rows)
    gt_room_counts = Counter(f'{row["building_id"]}:region{row["gt_region_id"]}' for row in rows)

    n_input = [float(row["sor_n_input"]) for row in rows if row["sor_n_input"] != ""]
    n_output = [float(row["sor_n_output"]) for row in rows if row["sor_n_output"] != ""]
    removed_fraction = [float(row["sor_removed_fraction"]) for row in rows if row["sor_removed_fraction"] != ""]
    current_vertices = [float(row["current_gt_observed_vertices"]) for row in rows if row["current_gt_observed_vertices"] is not None]

    counts = {
        "tasks": len(rows),
        "task_manifests": sum(1 for row in rows if Path(row["task_manifest_path"]).exists()),
        "GT_mesh": sum(1 for row in rows if (final_root / row["task_id"] / "GT_mesh.ply").exists()),
        "GT_target_bbox": sum(1 for row in rows if (final_root / row["task_id"] / "GT_target_bbox.ply").exists()),
        "GT_observed": sum(1 for row in rows if (final_root / row["task_id"] / "GT_observed.ply").exists()),
        "occupancy_samples": sum(int(row["occupancy_samples"]) for row in rows),
        "segmentation_samples": sum(int(row["segmentation_samples"]) for row in rows),
        "sor_manifest_rows": len(sor_rows),
    }

    summary = {
        "dataset_path": str(final_root),
        "root_manifest": str(root_manifest_path),
        "strict_sor_manifest": str(sor_manifest_path),
        "distribution_one_liner": root_manifest.get("distribution_one_liner", ""),
        "counts": counts,
        "distributions": {
            "building_scene_counts": dict(sorted(building_counts.items())),
            "scene_crop_count": len(scene_crop_counts),
            "gt_room_count": len(gt_room_counts),
            "object_category_counts": dict(sorted(object_counts.items())),
            "task_type_counts": dict(sorted(task_type_counts.items())),
        },
        "gt_observed_strict_sor": {
            "status": "complete" if counts["sor_manifest_rows"] == counts["tasks"] else "incomplete",
            "policy": "GT_observed.ply was rewritten in place after strict statistical outlier removal; per-task manifest GT_observed entries retain pre-SOR provenance, while this summary and the SOR CSV record the post-clean point counts.",
            "parameters": {
                "neighbors": sorted({row["sor_neighbors"] for row in rows if row["sor_neighbors"] != ""}),
                "std_ratio": sorted({row["sor_std_ratio"] for row in rows if row["sor_std_ratio"] != ""}),
                "max_keep_quantile": sorted({row["sor_max_keep_quantile"] for row in rows if row["sor_max_keep_quantile"] != ""}),
                "min_keep_fraction": sorted({row["sor_min_keep_fraction"] for row in rows if row["sor_min_keep_fraction"] != ""}),
                "device": sorted({row["sor_device"] for row in rows if row["sor_device"] != ""}),
            },
            "points_before_sor": summarize_numbers(n_input),
            "points_after_sor": summarize_numbers(n_output),
            "current_gt_observed_vertices": summarize_numbers(current_vertices),
            "removed_fraction": summarize_numbers(removed_fraction),
            "total_points_before_sor": int(sum(n_input)),
            "total_points_after_sor": int(sum(n_output)),
            "total_points_removed": int(sum(n_input) - sum(n_output)),
        },
        "manifest_consistency": {
            "all_task_dirs_have_manifest": counts["task_manifests"] == counts["tasks"],
            "all_tasks_have_required_gt_files": all(counts[name] == counts["tasks"] for name in ["GT_mesh", "GT_target_bbox", "GT_observed"]),
            "all_tasks_have_100_occupancy_samples": all(int(row["occupancy_samples"]) == 100 for row in rows),
            "all_tasks_have_100_segmentation_samples": all(int(row["segmentation_samples"]) == 100 for row in rows),
            "strict_sor_rows_match_tasks": counts["sor_manifest_rows"] == counts["tasks"],
        },
    }

    summary_path = args.shared_root / "final_set_summary.json"
    task_csv_path = args.shared_root / "final_set_task_manifest_summary.csv"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(task_csv_path, rows)
    print(json.dumps({"summary": str(summary_path), "task_csv": str(task_csv_path), "counts": counts}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
