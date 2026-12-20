#!/usr/bin/env python3
"""Build structured VLM-stage prompt and gating metrics over benchmark tasks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def token_len(text: str) -> int:
    return len([t for t in text.strip().split() if t])


def prompt_mentions_target(prompt: str, target: str) -> bool:
    p = prompt.lower()
    t = target.lower()
    return t in p


def load_json(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback
    with open(path) as f:
        return json.load(f)


def load_tasks(tasks_jsonl: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(tasks_jsonl) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_metrics(
    tasks: list[dict[str, Any]],
    prompts_data: dict[str, Any],
    gating_data: dict[str, Any],
    exclusions_data: dict[str, Any],
) -> dict[str, Any]:
    prompt_map = prompts_data.get("task_prompts") or prompts_data.get("prompts") or {}
    gating_map = gating_data.get("task_decisions", {})
    excluded_ids = set(exclusions_data.get("excluded_task_ids", []))

    per_task: list[dict[str, Any]] = []
    prompt_source_counts = Counter()
    mention_counts = Counter()
    gate_counts = Counter()
    hypernym_counts = Counter()

    for task in tasks:
        tid = task["task_id"]
        mpcat = task.get("mpcat40_name", "")
        hypernym = task.get("hypernym", "unknown")
        room = task.get("target_room_type", "")
        prompt_entry = prompt_map.get(tid, {})
        prompt_text = ""
        source = "fallback"
        if isinstance(prompt_entry, dict):
            prompt_text = str(prompt_entry.get("prompt") or "")
            if prompt_text:
                source = "precomputed"
        elif isinstance(prompt_entry, str):
            prompt_text = prompt_entry
            if prompt_text:
                source = "precomputed"

        if not prompt_text:
            prompt_text = (
                f"Complete the adjoining room to plausibly include a {mpcat}, "
                "with coherent furniture placement, realistic materials, and natural lighting."
            )

        gate_entry = gating_map.get(tid, {})
        plausible = None
        score = None
        if isinstance(gate_entry, dict):
            plausible = gate_entry.get("plausible")
            score = gate_entry.get("score")
        gate_label = (
            "plausible"
            if plausible is True
            else "implausible"
            if plausible is False
            else "unknown"
        )

        mention_target = prompt_mentions_target(prompt_text, mpcat)
        task_record = {
            "task_id": tid,
            "image_id": task.get("image_id"),
            "target": mpcat,
            "hypernym": hypernym,
            "target_room_type": room,
            "prompt_source": source,
            "prompt_length_tokens": token_len(prompt_text),
            "prompt_mentions_target": mention_target,
            "gating_plausible": plausible,
            "gating_score": score,
            "excluded_for_final_runs": tid in excluded_ids,
        }
        per_task.append(task_record)

        prompt_source_counts[source] += 1
        mention_counts["mentions_target" if mention_target else "missing_target"] += 1
        gate_counts[gate_label] += 1
        hypernym_counts[hypernym] += 1

    return {
        "n_tasks": len(tasks),
        "prompt_source_counts": dict(prompt_source_counts),
        "prompt_target_mention_counts": dict(mention_counts),
        "gating_counts": dict(gate_counts),
        "hypernym_counts": dict(hypernym_counts),
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VLM-stage benchmark metrics JSON")
    parser.add_argument(
        "--tasks-jsonl",
        type=Path,
        default=Path("benchmark/data/tasks/robotics_tasks.jsonl"),
    )
    parser.add_argument(
        "--prompts-json",
        type=Path,
        default=Path("benchmark/data/vlm_prompts.json"),
    )
    parser.add_argument(
        "--gating-json",
        type=Path,
        default=Path("benchmark/data/vlm_gating_decisions.json"),
    )
    parser.add_argument(
        "--exclusions-json",
        type=Path,
        default=Path("pipeline/config/benchmark_exclusions.json"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/pipeline_vlm_stage/vlm_stage_metrics.json"),
    )
    args = parser.parse_args()

    tasks = load_tasks(args.tasks_jsonl)
    prompts_data = load_json(args.prompts_json, {})
    gating_data = load_json(args.gating_json, {})
    exclusions_data = load_json(args.exclusions_json, {})

    report = build_metrics(tasks, prompts_data, gating_data, exclusions_data)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"VLM-stage metrics written to {args.out_json}")
    print(f"Tasks: {report['n_tasks']}")


if __name__ == "__main__":
    main()

