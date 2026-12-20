# Release portability adaptation; see SOURCE_MANIFEST.json.
"""Assemble a normalized two-source benchmark from new and existing assets."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(os.environ.get("MATTERDOOR_PROJECT_ROOT", str(Path(__file__).resolve().parents[3])))
MATTERPORT_MANIFEST = PROJECT_ROOT / "pipeline" / "shared" / "final_set_manifest.json"
PIPELINE_ROOT = PROJECT_ROOT / "pipeline"
LEAF_TO_GROUP = {
    "chair": "seating",
    "cabinet": "cabinetry",
    "sink": "sink",
    "table": "table",
    "shelf": "shelving",
    "bed": "bed",
    "plant": "plant",
    "tv": "screen",
    "refrigerator": "kitchen_appliance",
    "microwave": "kitchen_appliance",
}


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("assembly requires a Slurm allocation")


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _structured_records(structured_roots: list[Path], output_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    output_tasks = output_root / "tasks"
    for structured_root in structured_roots:
        root_records = _read_jsonl(structured_root / "manifest.jsonl")
        for record in root_records:
            task_id = record["task_id"]
            source_task = structured_root / "tasks" / task_id
            target_task = output_tasks / task_id
            target_task.mkdir(parents=True, exist_ok=False)
            for source_file in source_task.iterdir():
                if source_file.is_file() and source_file.name != "task.json":
                    _link_or_copy(source_file, target_task / source_file.name)
            record["dataset"] = "Structured3D"
            record["evidence_tier"] = "room_verified"
            record["doorway_id"] = (
                f"Structured3D:{record['scene_id']}:{record['source_room_id']}:"
                f"{record['target_room_id']}:{record['frame_id']}:{record['crop_box_px'][0]}"
            )
            record["package_files"] = {
                key: f"tasks/{task_id}/{Path(value).name}" for key, value in record["package_files"].items()
            }
            (target_task / "task.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            records.append(record)
    return records


def _normalized_matterdoor_records(source_root: Path, output_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    output_tasks = output_root / "tasks"
    for source_record in _read_jsonl(source_root / "manifest.jsonl"):
        record = dict(source_record)
        if record.get("dataset") != "Matterport3D":
            raise ValueError(f"unexpected dataset in recovered MatterDoor manifest: {record.get('dataset')}")
        task_id = record["task_id"]
        source_task = source_root / "tasks" / task_id
        target_task = output_tasks / task_id
        if not source_task.is_dir():
            raise FileNotFoundError(f"missing recovered MatterDoor package: {source_task}")
        target_task.mkdir(parents=True, exist_ok=False)
        for source_file in source_task.iterdir():
            if source_file.is_file() and source_file.name != "task.json":
                _link_or_copy(source_file, target_task / source_file.name)
        record["package_files"] = {
            key: f"tasks/{task_id}/{Path(value).name}"
            for key, value in record["package_files"].items()
        }
        (target_task / "task.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        records.append(record)
    return records


def _matterport_records(output_root: Path) -> list[dict[str, Any]]:
    source = json.loads(MATTERPORT_MANIFEST.read_text())
    records: list[dict[str, Any]] = []
    for row in source["rows"]:
        if row.get("status") != "ok":
            continue
        original_id = row["task_id"]
        task_id = f"mp3d_{original_id}"
        source_package = PIPELINE_ROOT / row["source_package"]
        gt_package = source_package / "GT_package"
        metadata_root = source_package / "metadata"
        target_metadata_path = gt_package / "GT_target_object_metadata.json"
        camera_path = metadata_root / "GT_camera.json"
        crop_path = source_package / "crop.png"
        bbox_path = gt_package / "GT_target_object_bbox.ply"
        required = (target_metadata_path, camera_path, crop_path, bbox_path)
        if not all(path.is_file() for path in required):
            raise FileNotFoundError(f"Matterport task is incomplete: {original_id}")
        target_metadata = json.loads(target_metadata_path.read_text())
        camera = json.loads(camera_path.read_text())
        target = target_metadata["target_object"]
        center_camera = np.asarray(target["obb_center_camera"], dtype=np.float64)
        observation = row["observation"]
        visibility = "partially_visible" if observation == "partially_in_crop" else "unobserved"
        record = {
            "schema_version": 1,
            "task_id": task_id,
            "legacy_task_id": original_id,
            "dataset": "Matterport3D",
            "source_split": "released_matterdoor_selection",
            "evidence_tier": "room_verified",
            "scene_id": row["building_id"],
            "doorway_id": f"Matterport3D:{row['scene_crop_id']}",
            "source_room_id": None,
            "target_room_id": row["room"],
            "target_class": LEAF_TO_GROUP[row["object_name"]],
            "source_semantic_name": target["mpcat40_name"],
            "object_id": int(target["object_id"]),
            "object_centroid_camera_m": center_camera.tolist(),
            "object_distance_m": float(np.linalg.norm(center_camera)),
            "object_camera_depth_m": float(target["depth_from_camera_m"]),
            "object_bbox_px_full": target["bbox2d_obb"],
            "visibility": visibility,
            "camera_intrinsics": camera["K"],
            "camera_to_world": camera["T_camera_to_world"],
            "image_width": int(camera["image_size"][0]),
            "image_height": int(camera["image_size"][1]),
            "crop_box_px": camera["crop_xyxy"],
            "source_package": str(source_package),
            "package_files": {
                "input_rgb": f"tasks/{task_id}/input_rgb.png",
                "target_metadata": f"tasks/{task_id}/target_metadata.json",
                "target_obb": f"tasks/{task_id}/target_obb.ply",
                "camera": f"tasks/{task_id}/camera.json",
            },
            "evidence_contract": {
                "camera_outside_target_room": True,
                "target_has_released_3d_obb": True,
                "target_distance_from_calibrated_camera": True,
                "target_visibility_from_original_matterdoor_audit": True,
            },
        }
        task_root = output_root / "tasks" / task_id
        task_root.mkdir(parents=True, exist_ok=False)
        for source_path, name in (
            (crop_path, "input_rgb.png"),
            (target_metadata_path, "target_metadata.json"),
            (bbox_path, "target_obb.ply"),
            (camera_path, "camera.json"),
        ):
            _link_or_copy(source_path, task_root / name)
        (task_root / "task.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        records.append(record)
    return records


def _choose_balance(records: list[dict[str, Any]], minimum_core_tasks: int = 1000) -> tuple[list[str], int, dict]:
    cells: Counter[tuple[str, str]] = Counter(
        (record["target_class"], record["visibility"]) for record in records
    )
    classes = sorted({record["target_class"] for record in records})
    options: list[tuple[int, int, int, list[str]]] = []
    for quota in (250, 200, 150, 125, 100, 75, 50, 40, 30, 20):
        eligible = [
            class_name
            for class_name in classes
            if cells[(class_name, "partially_visible")] >= quota
            and cells[(class_name, "unobserved")] >= quota
        ]
        core_size = 2 * quota * len(eligible)
        if core_size >= minimum_core_tasks:
            options.append((len(eligible), core_size, quota, eligible))
    if options:
        _, _, quota, eligible = max(options, key=lambda item: (item[0], item[1], item[2]))
    else:
        fallbacks = []
        for quota in (250, 200, 150, 125, 100, 75, 50, 40, 30, 20, 10):
            eligible = [
                class_name
                for class_name in classes
                if cells[(class_name, "partially_visible")] >= quota
                and cells[(class_name, "unobserved")] >= quota
            ]
            fallbacks.append((2 * quota * len(eligible), len(eligible), quota, eligible))
        _, _, quota, eligible = max(fallbacks)
    report = {
        "raw_cell_counts": {
            f"{class_name}|{visibility}": cells[(class_name, visibility)]
            for class_name in classes
            for visibility in ("partially_visible", "unobserved")
        },
        "eligible_classes": eligible,
        "per_class_visibility_quota": quota,
        "planned_core_tasks": 2 * quota * len(eligible),
    }
    return eligible, quota, report


def _cell_order(records: list[dict[str, Any]], dataset_seed: int) -> list[dict[str, Any]]:
    ordered = sorted(
        records,
        key=lambda record: (
            -float(record.get("score", 0.0)),
            record["dataset"],
            record["doorway_id"],
            record["task_id"],
        ),
    )
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for record in ordered:
        by_dataset.setdefault(record["dataset"], []).append(record)
    seeded: list[dict[str, Any]] = []
    used: set[str] = set()
    for dataset in sorted(by_dataset):
        dataset_doorways: set[str] = set()
        for record in by_dataset[dataset]:
            if len(dataset_doorways) >= dataset_seed:
                break
            if record["doorway_id"] in dataset_doorways:
                continue
            seeded.append(record)
            used.add(record["task_id"])
            dataset_doorways.add(record["doorway_id"])
    seeded.extend(record for record in ordered if record["task_id"] not in used)
    return seeded


def _balanced_core(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict]:
    classes, quota, report = _choose_balance(records)
    cells = [
        (class_name, visibility)
        for class_name in classes
        for visibility in ("partially_visible", "unobserved")
    ]
    grouped = {
        cell: _cell_order(
            [record for record in records if (record["target_class"], record["visibility"]) == cell],
            dataset_seed=max(5, min(20, quota // 5)),
        )
        for cell in cells
    }
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    doorway_counts: Counter[str] = Counter()
    scene_counts: Counter[tuple[str, str]] = Counter()
    selected_cells: Counter[tuple[str, str]] = Counter()
    # Start with strong clustering caps; relax only to fill an otherwise valid
    # class/visibility cell.  The retained counts remain explicit in the report.
    for doorway_cap, scene_cap in ((2, 10), (3, 15), (5, 25), (10**9, 10**9)):
        progress = True
        while progress:
            progress = False
            for cell in cells:
                if selected_cells[cell] >= quota:
                    continue
                for record in grouped[cell]:
                    if record["task_id"] in selected_ids:
                        continue
                    scene_key = (record["dataset"], record["scene_id"])
                    if doorway_counts[record["doorway_id"]] >= doorway_cap or scene_counts[scene_key] >= scene_cap:
                        continue
                    selected.append(record)
                    selected_ids.add(record["task_id"])
                    selected_cells[cell] += 1
                    doorway_counts[record["doorway_id"]] += 1
                    scene_counts[scene_key] += 1
                    progress = True
                    break
        if all(selected_cells[cell] >= quota for cell in cells):
            break
    if not all(selected_cells[cell] == quota for cell in cells):
        raise RuntimeError(f"failed to fill balanced cells: {dict(selected_cells)} quota={quota}")
    report.update(
        {
            "selected_core_tasks": len(selected),
            "selected_core_doorways": len(doorway_counts),
            "selected_core_scenes": len(scene_counts),
            "selected_cell_counts": {
                f"{class_name}|{visibility}": selected_cells[(class_name, visibility)]
                for class_name, visibility in cells
            },
            "selected_dataset_counts": dict(sorted(Counter(record["dataset"] for record in selected).items())),
            "selected_max_tasks_per_doorway": max(doorway_counts.values(), default=0),
            "selected_max_tasks_per_scene": max(scene_counts.values(), default=0),
        }
    )
    return selected, report


def _diverse_take(records: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
    ordered = _cell_order(records, dataset_seed=0)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    doorway_counts: Counter[str] = Counter()
    scene_counts: Counter[tuple[str, str]] = Counter()
    for doorway_cap, scene_cap in ((1, 3), (2, 5), (3, 10), (10**9, 10**9)):
        for record in ordered:
            if len(selected) >= quota:
                return selected
            if record["task_id"] in selected_ids:
                continue
            scene_key = (record["dataset"], record["scene_id"])
            if doorway_counts[record["doorway_id"]] >= doorway_cap:
                continue
            if scene_counts[scene_key] >= scene_cap:
                continue
            selected.append(record)
            selected_ids.add(record["task_id"])
            doorway_counts[record["doorway_id"]] += 1
            scene_counts[scene_key] += 1
    if len(selected) != quota:
        raise RuntimeError(f"failed to select dataset-matched quota {quota}; got {len(selected)}")
    return selected


def _dataset_matched_core(
    records: list[dict[str, Any]], minimum_per_dataset_cell: int = 5
) -> tuple[list[dict[str, Any]], dict]:
    datasets = sorted({record["dataset"] for record in records})
    counts = Counter(
        (record["dataset"], record["target_class"], record["visibility"])
        for record in records
    )
    classes = sorted({record["target_class"] for record in records})
    eligible_classes = [
        class_name
        for class_name in classes
        if all(
            counts[(dataset, class_name, visibility)] >= minimum_per_dataset_cell
            for dataset in datasets
            for visibility in ("partially_visible", "unobserved")
        )
    ]
    selected: list[dict[str, Any]] = []
    cell_quotas: dict[str, int] = {}
    for class_name in eligible_classes:
        for visibility in ("partially_visible", "unobserved"):
            quota = min(counts[(dataset, class_name, visibility)] for dataset in datasets)
            cell_quotas[f"{class_name}|{visibility}"] = quota
            for dataset in datasets:
                candidates = [
                    record
                    for record in records
                    if record["dataset"] == dataset
                    and record["target_class"] == class_name
                    and record["visibility"] == visibility
                ]
                selected.extend(_diverse_take(candidates, quota))
    if not selected:
        raise RuntimeError("no dataset-matched class/visibility cells are available")
    selected_counts = Counter(record["dataset"] for record in selected)
    report = {
        "datasets": datasets,
        "eligible_classes": eligible_classes,
        "minimum_per_dataset_cell": minimum_per_dataset_cell,
        "per_dataset_cell_quotas": cell_quotas,
        "selected_task_count": len(selected),
        "selected_dataset_counts": dict(sorted(selected_counts.items())),
        "selected_unique_doorways": len({record["doorway_id"] for record in selected}),
        "selected_unique_scenes": len({(record["dataset"], record["scene_id"]) for record in selected}),
        "selected_cell_dataset_counts": {
            f"{dataset}|{class_name}|{visibility}": sum(
                record["dataset"] == dataset
                and record["target_class"] == class_name
                and record["visibility"] == visibility
                for record in selected
            )
            for dataset in datasets
            for class_name in eligible_classes
            for visibility in ("partially_visible", "unobserved")
        },
    }
    return selected, report


def assemble(
    structured_roots: list[Path],
    output_root: Path,
    minimum_dataset_cell: int = 5,
    matterdoor_root: Path | None = None,
) -> dict[str, Any]:
    _require_slurm()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "tasks").mkdir()
    structured = _structured_records(structured_roots, output_root)
    matterport = (
        _normalized_matterdoor_records(matterdoor_root, output_root)
        if matterdoor_root is not None
        else _matterport_records(output_root)
    )
    records = structured + matterport
    with (output_root / "manifest.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    core_records, balance_report = _balanced_core(records)
    with (output_root / "analysis_core.jsonl").open("w") as stream:
        for record in core_records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    (output_root / "analysis_task_ids.txt").write_text(
        "".join(f"{record['task_id']}\n" for record in core_records)
    )
    (output_root / "balance_report.json").write_text(
        json.dumps(balance_report, indent=2, sort_keys=True) + "\n"
    )
    matched_records, match_report = _dataset_matched_core(records, minimum_dataset_cell)
    with (output_root / "dataset_matched_core.jsonl").open("w") as stream:
        for record in matched_records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    (output_root / "dataset_matched_task_ids.txt").write_text(
        "".join(f"{record['task_id']}\n" for record in matched_records)
    )
    with (output_root / "primary_cross_domain.jsonl").open("w") as stream:
        for record in matched_records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    (output_root / "primary_cross_domain_task_ids.txt").write_text(
        "".join(f"{record['task_id']}\n" for record in matched_records)
    )
    (output_root / "dataset_match_report.json").write_text(
        json.dumps(match_report, indent=2, sort_keys=True) + "\n"
    )

    dataset_counts = Counter(record["dataset"] for record in records)
    class_counts = Counter(record["target_class"] for record in records)
    visibility_counts = Counter(record["visibility"] for record in records)
    doorway_counts = Counter(record["dataset"] for record in {record["doorway_id"]: record for record in records}.values())
    summary = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "task_count": len(records),
        "unique_doorway_count": len({record["doorway_id"] for record in records}),
        "unique_scene_count": len({(record["dataset"], record["scene_id"]) for record in records}),
        "dataset_task_counts": dict(sorted(dataset_counts.items())),
        "dataset_unique_doorway_counts": dict(sorted(doorway_counts.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "visibility_counts": dict(sorted(visibility_counts.items())),
        "balanced_core_task_count": len(core_records),
        "balanced_core_unique_doorway_count": len({record["doorway_id"] for record in core_records}),
        "balanced_core_classes": balance_report["eligible_classes"],
        "balanced_core_per_visibility_class_quota": balance_report["per_class_visibility_quota"],
        "dataset_matched_task_count": len(matched_records),
        "dataset_matched_unique_doorway_count": match_report["selected_unique_doorways"],
        "dataset_matched_classes": match_report["eligible_classes"],
        "primary_cross_domain_task_count": len(matched_records),
        "primary_cross_domain_unique_doorway_count": match_report["selected_unique_doorways"],
        "primary_cross_domain_dataset_counts": dict(
            sorted(Counter(record["dataset"] for record in matched_records).items())
        ),
        "source_roots": {
            "Structured3D": [str(path) for path in structured_roots],
            "Matterport3D": str(matterdoor_root or MATTERPORT_MANIFEST),
        },
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (output_root / "README.md").write_text(
        "# Cross-dataset MatterDoor-style benchmark\n\n"
        "This package normalizes room-verified tasks from Structured3D and the recovered Matterport3D MatterDoor set. "
        "Every task contains an input RGB crop, a calibrated camera, metric target geometry/distance, a visibility "
        "stratum, and source provenance. Structured3D tasks additionally include metric depth, semantic/instance maps, "
        "and a target witness view. Matterport3D tasks include the released target OBB and metadata.\n\n"
        "`manifest.jsonl` is the exhaustive pool. `primary_cross_domain.jsonl` and "
        "`primary_cross_domain_task_ids.txt` lock the primary equal-source comparison for every method and baseline. "
        "Matterport3D and Structured3D counts are identical inside every retained class-by-visibility stratum; the "
        "headline statistic macro-averages those strata so common classes cannot dominate. `analysis_core.jsonl` "
        "retains the exactly class-by-visibility-balanced auxiliary analysis. Counts are measured in `summary.json`; "
        "object-doorway tasks and unique doorway inputs are reported separately to avoid treating correlated objects "
        "as independent images.\n\n"
        f"This assembled release contains **{len(records):,} object-doorway tasks**, "
        f"**{summary['unique_doorway_count']:,} unique doorway inputs**, and "
        f"**{summary['unique_scene_count']:,} scenes**. Its auxiliary class-by-visibility-balanced core contains "
        f"**{len(core_records):,} tasks** over "
        f"**{summary['balanced_core_unique_doorway_count']:,} doorway inputs**, with exactly "
        f"**{balance_report['per_class_visibility_quota']:,} tasks per class-by-visibility cell** "
        f"for {', '.join(balance_report['eligible_classes'])}. The locked primary cross-domain panel contains "
        f"**{len(matched_records):,} tasks** with equal dataset counts inside every retained class-by-visibility cell. "
        "Every stochastic method uses exactly 16 samples per task; cumulative prefixes at 1, 4, 8, and 16 samples "
        "provide the sample-saturation analysis without additional generations.\n"
    )
    (output_root / "evaluation_protocol.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "primary_task_file": "primary_cross_domain.jsonl",
                "primary_task_ids": "primary_cross_domain_task_ids.txt",
                "primary_aggregation": (
                    "equal-weight macro-average over dataset, target_class, and visibility strata; "
                    "pooled micro-average is secondary"
                ),
                "secondary_task_file": "manifest.jsonl",
                "class_visibility_balanced_auxiliary_file": "analysis_core.jsonl",
                "dataset_matched_alias_file": "dataset_matched_core.jsonl",
                "stochastic_sample_budget": 16,
                "sample_budget_prefixes": [1, 4, 8, 16],
                "sample_prefix_policy": "reuse cumulative prefixes of the same 16 outputs; no extra generations",
                "same_task_ids_for_every_method": True,
                "missing_or_invalid_output_policy": "count_as_failure_and_report_coverage; never drop from denominator",
                "primary_strata": ["dataset", "target_class", "visibility"],
                "domain_is_eligibility_gate": False,
                "mandatory_domain_stratification": True,
                "uncertainty_unit": "cluster bootstrap by doorway_id, with scene_id sensitivity analysis",
                "selection_uses_method_outputs": False,
                "balance_report": "balance_report.json",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--structured-root", type=Path, action="append", required=True)
    parser.add_argument("--matterdoor-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-dataset-cell", type=int, default=5)
    args = parser.parse_args()
    print(
        json.dumps(
            assemble(
                args.structured_root,
                args.output,
                args.minimum_dataset_cell,
                args.matterdoor_root,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
