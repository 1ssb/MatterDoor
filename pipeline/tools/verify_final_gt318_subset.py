#!/usr/bin/env python3
"""Verify the final GT-nonempty benchmark subset.

This verifier is intentionally lightweight: it does not load full point clouds
or build KD-trees. It checks package contract files, sample counts, stage-gate
status, the non-empty GT target-object invariant, optional shared symlinks, and
optional metric-table row coherence after the Slurm metric job finishes.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_METADATA = [
    "transformation_point_clouds.json",
    "VLM_outputs.json",
    "point_cloud2floor_adjustments.json",
    "coordinate_system_transformations.json",
    "GT_camera.json",
    "GT_task_benchmark_details.json",
    "point_clouds.json",
    "sample_point_clouds.json",
    "object_index.json",
    "final_package_index.json",
    "stage_gate_report.json",
]

REQUIRED_ROOT = [
    "crop.png",
    "crop.ply",
    "search_volume.json",
    "search_volume_belief_prism.ply",
    "search_volume_belief_prism.json",
]

REQUIRED_GT = [
    "mesh_oriented.ply",
    "GT_observation.png",
    "GT_observation_unprojected_point_cloud.ply",
    "GT_target_object_point_cloud.ply",
    "GT_target_object_bbox.ply",
    "GT_target_object_points_and_bbox.ply",
    "GT_target_object_metadata.json",
    "common_floor_for_samples_and_GT.ply",
]

REQUIRED_METRIC_COLUMNS = {
    "prompt_regime",
    "task_id",
    "image_id",
    "object",
    "scene_type",
    "observation",
    "uod_applicable",
    "n_samples",
    "gt_points",
    "n_detected",
    "detection_rate",
    "chamfer_mean_m",
    "chamfer_median_m",
    "chamfer_p90_m",
    "energy_score_m",
    "search_volume_m3",
    "gt_search_containment_fraction",
    "search_volume_gt_voxel_precision",
    "search_volume_gt_voxel_recall",
    "search_volume_gt_voxel_f1",
}


def _load_json(path: Path, fallback: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _file_nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _ply_vertex_count(path: Path) -> int | None:
    try:
        with open(path, "rb") as f:
            for raw in f:
                line = raw.decode("ascii", errors="replace").strip()
                if line.startswith("element vertex "):
                    return int(line.split()[2])
                if line == "end_header":
                    return None
    except (OSError, ValueError):
        return None
    return None


def _object_name(task: dict[str, Any]) -> str:
    return str(task.get("robot_node") or task.get("mpcat40_name") or task.get("raw_label") or "unknown")


def _room_name(task: dict[str, Any]) -> str:
    return str(task.get("target_room_type") or task.get("target_room_type_raw") or "unknown")


def _status_for_task(task: dict[str, Any], with_object_root: Path, shared_packages: Path | None, nsamples: int) -> dict[str, Any]:
    task_id = str(task["task_id"])
    task_dir = with_object_root / task_id
    failures: list[str] = []
    warnings: list[str] = []
    info: dict[str, Any] = {}

    if not task_dir.is_dir():
        failures.append("package_dir_missing")
        return {
            "task_id": task_id,
            "object": _object_name(task),
            "room": _room_name(task),
            "status": "fail",
            "failures": failures,
            "warnings": warnings,
            "info": info,
        }

    if shared_packages is not None:
        shared_package = shared_packages / task_id
        if not shared_package.exists():
            failures.append("shared_package_missing")
        elif shared_package.is_symlink() and shared_package.resolve() != task_dir.resolve():
            failures.append("shared_symlink_wrong_target")

    for name in REQUIRED_ROOT:
        if not _file_nonempty(task_dir / name):
            failures.append(f"missing_or_empty:{name}")
    for name in REQUIRED_GT:
        if not _file_nonempty(task_dir / "GT_package" / name):
            failures.append(f"missing_or_empty:GT_package/{name}")
    for name in REQUIRED_METADATA:
        if not _file_nonempty(task_dir / "metadata" / name):
            failures.append(f"missing_or_empty:metadata/{name}")

    gt_vertices = _ply_vertex_count(task_dir / "GT_package" / "GT_target_object_point_cloud.ply")
    info["gt_target_vertices"] = gt_vertices
    if not isinstance(gt_vertices, int) or gt_vertices <= 0:
        failures.append("gt_target_object_point_cloud_not_nonempty")

    stage = _load_json(task_dir / "metadata" / "stage_gate_report.json", {}) or {}
    gate = stage.get("stage_gate") if isinstance(stage, dict) else None
    if not isinstance(gate, dict):
        failures.append("stage_gate_missing_or_malformed")
    elif gate.get("pass") is not True:
        failures.append("stage_gate_not_pass_true")

    pc = _load_json(task_dir / "metadata" / "point_clouds.json", {}) or {}
    samples = pc.get("samples") if isinstance(pc, dict) else None
    if not isinstance(samples, list):
        failures.append("point_clouds_samples_missing")
    else:
        info["n_samples_metadata"] = len(samples)
        info["n_detected"] = sum(
            1
            for sample in samples
            if isinstance(sample, dict) and int(sample.get("n_segmentation_points_floor") or 0) > 0
        )
        if len(samples) < nsamples:
            failures.append(f"point_clouds_samples_short:{len(samples)}/{nsamples}")

    file_counts = {
        "sample_pngs": len(list((task_dir / "samples").glob("sample_*.png"))),
        "occupancy_plys": len(list((task_dir / "point_clouds" / "occupancy").glob("sample_*.ply"))),
        "segmentation_plys": len(list((task_dir / "point_clouds" / "segmentations").glob("sample_*.ply"))),
    }
    info.update(file_counts)
    for key, value in file_counts.items():
        if value < nsamples:
            failures.append(f"{key}_short:{value}/{nsamples}")

    return {
        "task_id": task_id,
        "object": _object_name(task),
        "room": _room_name(task),
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "warnings": warnings,
        "info": info,
    }


def _read_metric_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _verify_metrics(metric_dir: Path | None, task_ids: set[str], nsamples: int) -> dict[str, Any]:
    if metric_dir is None:
        return {"checked": False, "failures": [], "warnings": [], "info": {}}

    failures: list[str] = []
    warnings: list[str] = []
    info: dict[str, Any] = {}

    summary = _load_json(metric_dir / "summary.json", {}) or {}
    if not summary:
        failures.append("metric_summary_missing_or_unreadable")
    else:
        info["summary"] = summary
        if int(summary.get("n_task_rows", -1)) != len(task_ids):
            failures.append("metric_summary_task_count_mismatch")
        if int(summary.get("n_empty_task_rows", -1)) != 0:
            failures.append("metric_summary_has_empty_task_rows")

    rows = _read_metric_rows(metric_dir / "task_metrics.csv")
    info["task_metric_rows"] = len(rows)
    if len(rows) != len(task_ids):
        failures.append("task_metrics_row_count_mismatch")
    if rows:
        missing_cols = sorted(REQUIRED_METRIC_COLUMNS - set(rows[0].keys()))
        if missing_cols:
            failures.append("task_metrics_missing_columns:" + ",".join(missing_cols))
        row_ids = [row.get("task_id", "") for row in rows]
        extra = sorted(set(row_ids) - task_ids)
        missing = sorted(task_ids - set(row_ids))
        if extra:
            failures.append(f"task_metrics_extra_task_ids:{len(extra)}")
        if missing:
            failures.append(f"task_metrics_missing_task_ids:{len(missing)}")
        bad_gt = [row.get("task_id", "") for row in rows if int(float(row.get("gt_points") or 0)) <= 0]
        bad_samples = [row.get("task_id", "") for row in rows if int(float(row.get("n_samples") or 0)) < nsamples]
        if bad_gt:
            failures.append(f"task_metrics_nonpositive_gt_points:{len(bad_gt)}")
        if bad_samples:
            failures.append(f"task_metrics_short_sample_count:{len(bad_samples)}")
        regimes = sorted(set(row.get("prompt_regime", "") for row in rows))
        info["prompt_regimes"] = regimes
        if regimes != ["with_object"]:
            failures.append("task_metrics_prompt_regime_not_with_object_only")

    object_scene_rows = _read_metric_rows(metric_dir / "object_scene_metrics.csv")
    info["object_scene_metric_rows"] = len(object_scene_rows)
    if not object_scene_rows:
        failures.append("object_scene_metrics_missing_or_empty")
    if not (metric_dir / "metric_tables.md").exists():
        warnings.append("metric_tables_markdown_missing")

    return {"checked": True, "failures": failures, "warnings": warnings, "info": info}


def _write_md(path: Path, report: dict[str, Any], max_examples: int) -> None:
    summary = report["summary"]
    lines = [
        "# Final GT-Nonempty Subset Verification",
        "",
        f"- Verdict: **{summary['verdict']}**",
        f"- Manifest tasks: {summary['n_manifest_tasks']}",
        f"- Passing packages: {summary['n_pass']}",
        f"- Failing packages: {summary['n_fail']}",
        f"- Non-empty GT target clouds: {summary['n_nonempty_gt']}",
        "",
        "## Object Counts",
        "",
    ]
    for key, value in sorted(summary["object_counts"].items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Failure Counts", ""])
    if summary["failure_counts"]:
        for key, value in sorted(summary["failure_counts"].items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"- `{key}`: {value}")
    else:
        lines.append("- none")
    metric = report.get("metric_checks") or {}
    lines.extend(["", "## Metric Checks", ""])
    if metric.get("checked"):
        if metric.get("failures"):
            for item in metric["failures"]:
                lines.append(f"- FAIL: `{item}`")
        else:
            lines.append("- Metric tables match the final manifest.")
        for item in metric.get("warnings", []):
            lines.append(f"- WARN: `{item}`")
    else:
        lines.append("- not requested")
    failed = [row for row in report["rows"] if row["status"] != "pass"][:max_examples]
    lines.extend(["", "## Failed Task Examples", ""])
    if failed:
        for row in failed:
            lines.append(f"- `{row['task_id']}`: {', '.join(row['failures'])}")
    else:
        lines.append("- none")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify final GT-nonempty benchmark subset.")
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--with-object-root", type=Path, required=True)
    parser.add_argument("--shared-packages", type=Path)
    parser.add_argument("--metric-dir", type=Path)
    parser.add_argument("--nsamples", type=int, default=100)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--fail-on-errors", action="store_true")
    parser.add_argument("--max-examples", type=int, default=40)
    args = parser.parse_args()

    tasks = _load_jsonl(args.task_manifest)
    task_ids = [str(task["task_id"]) for task in tasks]
    rows = [
        _status_for_task(task, args.with_object_root, args.shared_packages, args.nsamples)
        for task in tasks
    ]
    failure_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    for row in rows:
        failure_counts.update(row["failures"])
        warning_counts.update(row["warnings"])

    duplicate_task_ids = sorted([key for key, value in Counter(task_ids).items() if value > 1])
    if duplicate_task_ids:
        failure_counts["manifest_duplicate_task_ids"] += len(duplicate_task_ids)

    metric_checks = _verify_metrics(args.metric_dir, set(task_ids), args.nsamples)
    failure_counts.update(metric_checks["failures"])
    warning_counts.update(metric_checks["warnings"])

    n_fail = sum(1 for row in rows if row["status"] != "pass")
    summary = {
        "verdict": "PASS" if not failure_counts and n_fail == 0 else "FAIL",
        "n_manifest_tasks": len(tasks),
        "n_pass": sum(1 for row in rows if row["status"] == "pass"),
        "n_fail": n_fail,
        "n_nonempty_gt": sum(1 for row in rows if int(row["info"].get("gt_target_vertices") or 0) > 0),
        "object_counts": dict(sorted(Counter(_object_name(task) for task in tasks).items())),
        "room_counts": dict(sorted(Counter(_room_name(task) for task in tasks).items())),
        "failure_counts": dict(failure_counts),
        "warning_counts": dict(warning_counts),
        "duplicate_task_ids": duplicate_task_ids[: args.max_examples],
    }
    report = {"summary": summary, "metric_checks": metric_checks, "rows": rows}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        _write_md(args.out_md, report, args.max_examples)
    print(json.dumps(summary, indent=2), flush=True)
    if args.fail_on_errors and summary["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
