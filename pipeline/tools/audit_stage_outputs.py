#!/usr/bin/env python3
"""Audit generated stage outputs for anomalies and completeness.

This scanner is manifest-driven and reports:
- Missing task outputs by regime
- Stage gate failures
- Detection-rate tails at task/object/room levels
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_json(path: Path, fallback: Any = None) -> Any:
    if not path.exists():
        return fallback
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return fallback


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _stage_gate_pass(task_dir: Path) -> bool:
    report = _load_json(task_dir / "metadata" / "stage_gate_report.json", {}) or {}
    return bool((report.get("stage_gate") or {}).get("pass", False))


def _vlm_prompt_for_flux(task_dir: Path) -> tuple[str, str]:
    """Return (prompt_text, target_token) for the FLUX-bound prompt of this task.

    The 'target_token' is the canonical class name we expect the VLM to have
    asked FLUX for. Returns ("", "") if VLM_outputs.json is missing or malformed.
    """
    vlm = _load_json(task_dir / "metadata" / "VLM_outputs.json", {}) or {}
    if not isinstance(vlm, dict):
        return "", ""
    target = str(vlm.get("hypernym") or "").strip().lower()
    attribution = vlm.get("prompt_attribution") or {}
    prompt = (
        attribution.get("current_artifact_reinforced_prompt")
        or attribution.get("current_artifact_raw_prompt")
        or (vlm.get("vlm_prompt") or {}).get("prompt")
        or ""
    )
    return str(prompt), target


def _vlm_target_in_prompt(task_dir: Path) -> dict[str, Any]:
    """Real failure check: did the FLUX-bound VLM prompt mention the target class?"""
    prompt, target = _vlm_prompt_for_flux(task_dir)
    if not prompt or not target:
        return {"checked": False, "reason": "missing_vlm_outputs", "target": target, "prompt_preview": prompt[:160]}
    contains = target in prompt.lower()
    return {
        "checked": True,
        "target": target,
        "target_in_prompt": contains,
        "prompt_preview": prompt[:160],
    }


def _with_object_detection(task_dir: Path) -> tuple[int, int]:
    point_clouds = _load_json(task_dir / "metadata" / "point_clouds.json", {}) or {}
    samples = point_clouds.get("samples") or []
    n_samples = len(samples)
    n_detected = sum(int(s.get("n_segmentation_points_floor") or 0) > 0 for s in samples)
    return n_samples, n_detected


def _without_object_detection(task_dir: Path, target_object: str) -> tuple[int, int]:
    object_index = _load_json(task_dir / "metadata" / "object_index.json", {}) or {}
    per_object = object_index.get("per_object_outputs")
    if isinstance(per_object, dict):
        records = per_object.get(target_object)
        if isinstance(records, list):
            n_samples = len(records)
            n_detected = sum(int(r.get("n_points_floor") or 0) > 0 for r in records if isinstance(r, dict))
            return n_samples, n_detected
    return 0, 0


def _rate(n_samples: int, n_detected: int) -> float | None:
    if n_samples <= 0:
        return None
    return float(n_detected) / float(n_samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit stage outputs for anomalies.")
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--with-object-root", type=Path, required=True)
    parser.add_argument("--without-object-root", type=Path, required=True)
    parser.add_argument("--prompt-regimes", default="with_object", help="Comma-separated list")
    parser.add_argument("--min-detection-rate", type=float, default=0.1)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    regimes = [r.strip() for r in str(args.prompt_regimes).split(",") if r.strip()]
    unknown = set(regimes) - {"with_object", "without_object"}
    if unknown:
        raise SystemExit(f"Unsupported prompt regimes: {sorted(unknown)}")
    if not regimes:
        raise SystemExit("At least one prompt regime is required")

    tasks = _load_jsonl(args.task_manifest)
    by_object: dict[str, dict[str, int]] = defaultdict(lambda: {"n_tasks": 0, "n_samples": 0, "n_detected": 0})
    by_room: dict[str, dict[str, int]] = defaultdict(lambda: {"n_tasks": 0, "n_samples": 0, "n_detected": 0})

    task_rows: list[dict[str, Any]] = []
    # The ONLY real-failure category: VLM didn't tell FLUX to produce the target.
    # Everything else (missing output, low/zero detection, stage-gate structural
    # check) is informational and recorded in `info_categories`, not flagged as
    # an anomaly.
    anomalies: dict[str, list[dict[str, Any]]] = {"vlm_prompt_missing_target": []}
    info_categories: dict[str, list[dict[str, Any]]] = {
        "missing_outputs": [],
        "stage_gate_structural_failures": [],
        "zero_detection_tasks": [],
    }

    for task in tasks:
        task_id = str(task["task_id"])
        image_id = str(task["image_id"])
        obj = str(task.get("robot_node") or "unknown")
        room = str(task.get("target_room_type") or "unknown")

        for regime in regimes:
            if regime == "with_object":
                task_dir = args.with_object_root / task_id
                n_samples, n_detected = _with_object_detection(task_dir) if task_dir.exists() else (0, 0)
            else:
                task_dir = args.without_object_root / image_id
                n_samples, n_detected = _without_object_detection(task_dir, obj) if task_dir.exists() else (0, 0)

            exists = task_dir.exists()
            stage_pass = _stage_gate_pass(task_dir) if exists else False
            det_rate = _rate(n_samples, n_detected)
            vlm_check = _vlm_target_in_prompt(task_dir) if exists else {"checked": False, "reason": "task_dir_missing"}

            row = {
                "prompt_regime": regime,
                "task_id": task_id,
                "image_id": image_id,
                "object": obj,
                "scene_type": room,
                "task_dir": str(task_dir),
                "exists": exists,
                "stage_gate_pass": stage_pass,
                "n_samples": n_samples,
                "n_detected": n_detected,
                "detection_rate": det_rate,
                "vlm_prompt_check": vlm_check,
            }
            task_rows.append(row)

            # Real anomaly: the VLM-bound prompt sent to FLUX did not name the
            # target object class. Per user policy, this is the only true failure.
            if vlm_check.get("checked") and not vlm_check.get("target_in_prompt"):
                anomalies["vlm_prompt_missing_target"].append(row)

            # Info-only: track the older categories for visibility but never
            # flag them as failures. Zero detections is reported separately
            # from low detections (which are now considered acceptable).
            if not exists:
                info_categories["missing_outputs"].append(row)
            elif not stage_pass:
                info_categories["stage_gate_structural_failures"].append(row)
            if exists and n_samples > 0 and n_detected == 0:
                info_categories["zero_detection_tasks"].append(row)

            by_object[obj]["n_tasks"] += 1
            by_object[obj]["n_samples"] += n_samples
            by_object[obj]["n_detected"] += n_detected
            by_room[room]["n_tasks"] += 1
            by_room[room]["n_samples"] += n_samples
            by_room[room]["n_detected"] += n_detected

    def _aggregate_view(source: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for key, stats in sorted(source.items()):
            n_samples = int(stats["n_samples"])
            n_detected = int(stats["n_detected"])
            out.append(
                {
                    "key": key,
                    "n_tasks": int(stats["n_tasks"]),
                    "n_samples": n_samples,
                    "n_detected": n_detected,
                    "detection_rate": _rate(n_samples, n_detected),
                }
            )
        return out

    summary = {
        "task_manifest": str(args.task_manifest),
        "prompt_regimes": regimes,
        "n_manifest_tasks": len(tasks),
        "n_task_rows": len(task_rows),
        "real_failure_policy": "VLM-bound FLUX prompt must mention the target object class.",
        "counts": {
            "vlm_prompt_missing_target": len(anomalies["vlm_prompt_missing_target"]),
            "info_missing_outputs": len(info_categories["missing_outputs"]),
            "info_stage_gate_structural_failures": len(info_categories["stage_gate_structural_failures"]),
            "info_zero_detection_tasks": len(info_categories["zero_detection_tasks"]),
        },
    }

    report = {
        "summary": summary,
        "aggregates": {
            "by_object": _aggregate_view(by_object),
            "by_room": _aggregate_view(by_room),
        },
        "anomalies": anomalies,
        "info_categories": info_categories,
        "task_rows": task_rows,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
