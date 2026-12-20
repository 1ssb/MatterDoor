from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExclusionDecision:
    excluded: bool
    reason: str | None = None


def load_exclusions(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "excluded_task_ids": [],
            "room_object_forbidden_pairs": {},
        }
    with open(path) as f:
        data = json.load(f)
    return {
        "excluded_task_ids": data.get("excluded_task_ids", []),
        "room_object_forbidden_pairs": data.get("room_object_forbidden_pairs", {}),
    }


def should_exclude_task(task: dict[str, Any], exclusions: dict[str, Any]) -> ExclusionDecision:
    task_id = str(task.get("task_id", ""))
    if task_id in set(exclusions.get("excluded_task_ids", [])):
        return ExclusionDecision(True, "manual_excluded_task_id")

    room = str(task.get("target_room_type", "")).strip().lower()
    room_raw = str(task.get("target_room_type_raw", "")).strip().lower()
    obj = str(task.get("mpcat40_name", "")).strip().lower()
    forbidden_map = exclusions.get("room_object_forbidden_pairs", {})

    forbidden = set(forbidden_map.get(room, [])) | set(forbidden_map.get(room_raw, []))
    if obj in forbidden:
        return ExclusionDecision(
            True,
            f"egregious_room_object_mismatch:{obj}_in_{room or room_raw}",
        )
    return ExclusionDecision(False, None)

