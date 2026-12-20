#!/usr/bin/env python3
"""Verify the frozen workbook contract over full benchmark packages."""

from __future__ import annotations

import argparse
import json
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


def _load_json(path: Path, fallback: Any = None) -> Any:
    if not path.exists():
        return fallback
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return fallback


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _prompt_mentions_target(task_dir: Path, target: str) -> bool:
    vlm = _load_json(task_dir / "metadata" / "VLM_outputs.json", {}) or {}
    chunks: list[str] = []
    for key in ("hypernym",):
        chunks.append(str(vlm.get(key) or ""))
    prompt = vlm.get("vlm_prompt")
    if isinstance(prompt, dict):
        chunks.append(str(prompt.get("prompt") or ""))
        chunks.append(str(prompt.get("target_ade20k") or ""))
    attr = vlm.get("prompt_attribution")
    if isinstance(attr, dict):
        for key in ("current_artifact_raw_prompt", "current_artifact_reinforced_prompt", "current_sampling_reinforced_prompt_preview"):
            chunks.append(str(attr.get(key) or ""))
    scores = vlm.get("prompt_scores")
    if isinstance(scores, dict):
        chunks.append(str(scores.get("with_object_prompt_used_for_benchmark_sampling") or ""))
        chunks.append(str(scores.get("selected_by_gate_target_ade20k") or ""))
    return bool(target and target.casefold() in " ".join(chunks).casefold())


def _sample_count(task_dir: Path) -> tuple[int, int]:
    sample_pngs = sorted((task_dir / "samples").glob("sample_*.png"))
    occ = sorted((task_dir / "point_clouds" / "occupancy").glob("sample_*.ply"))
    seg = sorted((task_dir / "point_clouds" / "segmentations").glob("sample_*.ply"))
    return min(len(sample_pngs), len(occ), len(seg)), len(sample_pngs)


def _verify_task(task: dict[str, Any], root: Path, nsamples: int) -> dict[str, Any]:
    task_id = str(task["task_id"])
    target = str(task.get("robot_node") or task.get("mpcat40_name") or "")
    task_dir = root / task_id
    failures: list[str] = []
    warnings: list[str] = []
    if not task_dir.exists():
        return {"task_id": task_id, "status": "missing", "failures": ["package_dir_missing"], "warnings": []}

    for name in REQUIRED_METADATA:
        if not (task_dir / "metadata" / name).exists():
            failures.append(f"metadata/{name}_missing")
    for name in REQUIRED_ROOT:
        if not (task_dir / name).exists():
            failures.append(f"{name}_missing")
    for name in REQUIRED_GT:
        if not (task_dir / "GT_package" / name).exists():
            failures.append(f"GT_package/{name}_missing")

    n_complete, n_sample_pngs = _sample_count(task_dir)
    if n_complete < nsamples:
        failures.append(f"sample_cloud_set_incomplete:{n_complete}/{nsamples}")
    if n_sample_pngs < nsamples:
        failures.append(f"sample_pngs_incomplete:{n_sample_pngs}/{nsamples}")

    forbidden = []
    forbidden.extend(task_dir.rglob("*.npz"))
    forbidden.extend((task_dir / "point_clouds" / "rgb").glob("*") if (task_dir / "point_clouds" / "rgb").exists() else [])
    forbidden.extend((task_dir / "segmentations").glob("*") if (task_dir / "segmentations").exists() else [])
    forbidden.extend((task_dir / "depth").glob("*") if (task_dir / "depth").exists() else [])
    if (task_dir / "untransformed_clouds").exists():
        forbidden.append(task_dir / "untransformed_clouds")
    if (task_dir / "verification_3D").exists():
        forbidden.append(task_dir / "verification_3D")
    if forbidden:
        failures.append(f"forbidden_final_artifacts:{len(forbidden)}")

    stage = _load_json(task_dir / "metadata" / "stage_gate_report.json", {}) or {}
    if not isinstance(stage.get("stage_gate"), dict):
        failures.append("stage_gate_missing_or_malformed")
    elif not stage["stage_gate"].get("pass", False):
        warnings.append("stage_gate_structural_warning")

    pc = _load_json(task_dir / "metadata" / "point_clouds.json", {}) or {}
    samples = pc.get("samples") or []
    n_detected = sum(1 for s in samples if int(s.get("n_segmentation_points_floor") or 0) > 0)
    if samples and n_detected == 0:
        warnings.append("zero_detected_samples")

    if not _prompt_mentions_target(task_dir, target):
        failures.append("vlm_flux_prompt_missing_target")

    return {
        "task_id": task_id,
        "status": "pass" if not failures else "fail",
        "n_samples_complete": n_complete,
        "n_detected": n_detected,
        "failures": failures,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify full benchmark package contract.")
    parser.add_argument("--task-manifest", type=Path, default=Path("benchmark/data/tasks/robotics_tasks_matterdoor370_clean.jsonl"))
    parser.add_argument("--with-object-root", type=Path, default=Path("outputs/full_benchmark/with_object"))
    parser.add_argument("--nsamples", type=int, default=100)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--fail-on-errors", action="store_true")
    args = parser.parse_args()

    tasks = _load_jsonl(args.task_manifest)
    rows = [_verify_task(task, args.with_object_root, args.nsamples) for task in tasks]
    summary = {
        "n_manifest_tasks": len(tasks),
        "n_pass": sum(1 for r in rows if r["status"] == "pass"),
        "n_fail": sum(1 for r in rows if r["status"] == "fail"),
        "n_missing": sum(1 for r in rows if "package_dir_missing" in r["failures"]),
        "n_with_warnings": sum(1 for r in rows if r["warnings"]),
    }
    report = {"summary": summary, "rows": rows}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if args.fail_on_errors and summary["n_fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
