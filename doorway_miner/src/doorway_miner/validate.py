"""Fail-closed validator for mined and assembled doorway packages."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image


def validate(
    root: Path,
    minimum_tasks: int,
    minimum_doorways: int,
    minimum_core_tasks: int,
    require_datasets: set[str],
    minimum_core_doorways: int = 0,
    minimum_core_classes: int = 1,
    minimum_dataset_matched_tasks: int = 0,
    minimum_dataset_matched_doorways: int = 0,
) -> dict:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("validation requires Slurm")
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    with manifest.open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if len(records) < minimum_tasks:
        raise ValueError(f"task count {len(records)} is below required {minimum_tasks}")
    ids = [record["task_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task ids")
    doorways = {record["doorway_id"] for record in records}
    if len(doorways) < minimum_doorways:
        raise ValueError(f"doorway count {len(doorways)} is below required {minimum_doorways}")
    datasets = {record["dataset"] for record in records}
    if not require_datasets <= datasets:
        raise ValueError(f"missing datasets: {sorted(require_datasets - datasets)}")
    core_path = root / "analysis_core.jsonl"
    if not core_path.is_file():
        raise FileNotFoundError(core_path)
    with core_path.open() as stream:
        core_records = [json.loads(line) for line in stream if line.strip()]
    if len(core_records) < minimum_core_tasks:
        raise ValueError(f"balanced core count {len(core_records)} is below required {minimum_core_tasks}")
    manifest_ids = set(ids)
    if not {record["task_id"] for record in core_records} <= manifest_ids:
        raise ValueError("balanced core contains ids outside exhaustive manifest")
    core_cells = Counter((record["target_class"], record["visibility"]) for record in core_records)
    if len(set(core_cells.values())) != 1:
        raise ValueError(f"balanced core class/visibility cells are unequal: {dict(core_cells)}")
    core_classes = {record["target_class"] for record in core_records}
    if len(core_classes) < minimum_core_classes:
        raise ValueError(
            f"balanced core class count {len(core_classes)} is below required {minimum_core_classes}"
        )
    core_doorways = {record["doorway_id"] for record in core_records}
    if len(core_doorways) < minimum_core_doorways:
        raise ValueError(
            f"balanced core doorway count {len(core_doorways)} is below required {minimum_core_doorways}"
        )
    core_datasets = {record["dataset"] for record in core_records}
    if not require_datasets <= core_datasets:
        raise ValueError(f"balanced core is missing datasets: {sorted(require_datasets - core_datasets)}")

    matched_path = root / "dataset_matched_core.jsonl"
    if not matched_path.is_file():
        raise FileNotFoundError(matched_path)
    with matched_path.open() as stream:
        matched_records = [json.loads(line) for line in stream if line.strip()]
    if len(matched_records) < minimum_dataset_matched_tasks:
        raise ValueError(
            f"dataset-matched count {len(matched_records)} is below required "
            f"{minimum_dataset_matched_tasks}"
        )
    matched_ids = [record["task_id"] for record in matched_records]
    if len(matched_ids) != len(set(matched_ids)):
        raise ValueError("duplicate ids in dataset-matched core")
    if not set(matched_ids) <= manifest_ids:
        raise ValueError("dataset-matched core contains ids outside exhaustive manifest")
    matched_doorways = {record["doorway_id"] for record in matched_records}
    if len(matched_doorways) < minimum_dataset_matched_doorways:
        raise ValueError(
            f"dataset-matched doorway count {len(matched_doorways)} is below required "
            f"{minimum_dataset_matched_doorways}"
        )
    matched_datasets = {record["dataset"] for record in matched_records}
    if not require_datasets <= matched_datasets:
        raise ValueError(
            f"dataset-matched core is missing datasets: {sorted(require_datasets - matched_datasets)}"
        )
    matched_cells = Counter(
        (record["dataset"], record["target_class"], record["visibility"])
        for record in matched_records
    )
    matched_strata = {(record["target_class"], record["visibility"]) for record in matched_records}
    for class_name, visibility in matched_strata:
        stratum_counts = {
            matched_cells[(dataset, class_name, visibility)] for dataset in require_datasets
        }
        if len(stratum_counts) != 1 or next(iter(stratum_counts), 0) == 0:
            raise ValueError(
                f"dataset-matched stratum is unequal: {class_name}|{visibility} {stratum_counts}"
            )
    primary_path = root / "primary_cross_domain.jsonl"
    if not primary_path.is_file():
        raise FileNotFoundError(primary_path)
    with primary_path.open() as stream:
        primary_records = [json.loads(line) for line in stream if line.strip()]
    if [record["task_id"] for record in primary_records] != matched_ids:
        raise ValueError("primary cross-domain file must exactly match the dataset-matched locked set")
    errors: list[str] = []
    image_count = 0
    for record in records:
        if not 0.1 < float(record["object_distance_m"]) <= 20.0:
            errors.append(f"{record['task_id']}: invalid object distance")
        if record["visibility"] not in {"partially_visible", "unobserved"}:
            errors.append(f"{record['task_id']}: invalid visibility")
        if not all(record.get("evidence_contract", {}).values()):
            errors.append(f"{record['task_id']}: incomplete evidence contract")
        task_json = root / "tasks" / record["task_id"] / "task.json"
        if not task_json.is_file():
            errors.append(f"{record['task_id']}: missing task.json")
        for key, relative in record["package_files"].items():
            path = root / relative
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"{record['task_id']}: missing {key} ({relative})")
        input_path = root / record["package_files"]["input_rgb"]
        if input_path.is_file():
            try:
                with Image.open(input_path) as image:
                    image.verify()
                image_count += 1
            except Exception as exc:
                errors.append(f"{record['task_id']}: invalid input image: {exc}")
    if errors:
        raise ValueError("package validation failed:\n" + "\n".join(errors[:100]))
    result = {
        "status": "pass",
        "task_count": len(records),
        "unique_doorway_count": len(doorways),
        "unique_scene_count": len({(record["dataset"], record["scene_id"]) for record in records}),
        "dataset_counts": dict(sorted(Counter(record["dataset"] for record in records).items())),
        "visibility_counts": dict(sorted(Counter(record["visibility"] for record in records).items())),
        "verified_input_images": image_count,
        "balanced_core_task_count": len(core_records),
        "balanced_core_unique_doorway_count": len(core_doorways),
        "balanced_core_class_count": len(core_classes),
        "balanced_core_dataset_counts": dict(
            sorted(Counter(record["dataset"] for record in core_records).items())
        ),
        "balanced_core_cell_count": next(iter(core_cells.values()), 0),
        "dataset_matched_task_count": len(matched_records),
        "dataset_matched_unique_doorway_count": len(matched_doorways),
        "dataset_matched_dataset_counts": dict(
            sorted(Counter(record["dataset"] for record in matched_records).items())
        ),
        "primary_cross_domain_task_count": len(primary_records),
        "primary_cross_domain_unique_doorway_count": len(
            {record["doorway_id"] for record in primary_records}
        ),
    }
    (root / "validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--minimum-tasks", type=int, default=1000)
    parser.add_argument("--minimum-doorways", type=int, default=500)
    parser.add_argument("--minimum-core-tasks", type=int, default=1000)
    parser.add_argument("--minimum-core-doorways", type=int, default=500)
    parser.add_argument("--minimum-core-classes", type=int, default=3)
    parser.add_argument("--minimum-dataset-matched-tasks", type=int, default=200)
    parser.add_argument("--minimum-dataset-matched-doorways", type=int, default=100)
    parser.add_argument("--require-dataset", action="append", default=[])
    args = parser.parse_args()
    print(
        json.dumps(
            validate(
                args.root,
                args.minimum_tasks,
                args.minimum_doorways,
                args.minimum_core_tasks,
                set(args.require_dataset),
                args.minimum_core_doorways,
                args.minimum_core_classes,
                args.minimum_dataset_matched_tasks,
                args.minimum_dataset_matched_doorways,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
