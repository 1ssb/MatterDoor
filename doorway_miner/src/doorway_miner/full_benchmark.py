# Release portability adaptation; see SOURCE_MANIFEST.json.
"""Build the consolidated MatterDoor + Structured3D doorway benchmark.

This module consumes the exhaustive recovered Matterport pool and all raw
Structured3D doorway candidates.  It stores each doorway observation once,
creates one query per doorway/class, unions all eligible same-class instances
in the target room, and separates method-visible inputs from evaluator-private
metric truth.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .aperture_pilot import (
    _adjust_intrinsics,
    _render_overlay,
    _safe_interior_box,
    _structured_polygon,
    _structured_room_entry_evidence,
    _structured_target_side_mask,
    _structured_visual_evidence,
)
from .geometry import PerspectiveCamera, obb_corners
from .labels import MPCAT40_TO_MATTERDOOR


PROJECT_ROOT = Path(os.environ.get("MATTERDOOR_PROJECT_ROOT", str(Path(__file__).resolve().parents[3])))
PIPELINE_ROOT = PROJECT_ROOT / "pipeline"
MATTERDOOR_TASKS = PIPELINE_ROOT / "benchmark" / "data" / "tasks" / "benchmark_suite_validated.jsonl"
DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "outputs" / "cvml_doorway_mining" / "cross_dataset_v1_132388"
DEFAULT_MATTERPORT_ROOT = (
    PROJECT_ROOT / "outputs" / "cvml_doorway_mining" / "matterdoor_cv_recovered_132363"
)
DEFAULT_STRUCTURED_ROOTS = [
    PROJECT_ROOT / "outputs" / "cvml_doorway_mining" / f"structured3d_train_s0{index}_132304"
    for index in range(4)
]


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("full benchmark consolidation requires a Slurm allocation")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def _stable_id(prefix: str, value: str, length: int = 16) -> str:
    return f"{prefix}_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:length]}"


def _stable_order(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _copy_release_file(source: Path, target: Path) -> None:
    """Materialize a storage-independent release payload."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _s3d_doorway_id(record: dict[str, Any]) -> str:
    return (
        f"Structured3D:{record['scene_id']}:{record['source_room_id']}:"
        f"{record['target_room_id']}:{record['door_id']}:{record['frame_id']}"
    )


def _camera_to_world(camera: PerspectiveCamera) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.column_stack([camera.right, -camera.up, camera.forward])
    transform[:3, 3] = camera.eye_mm / 1000.0
    return transform


def _world_mm_to_camera_m(camera: PerspectiveCamera, points_mm: np.ndarray) -> np.ndarray:
    points = np.atleast_2d(np.asarray(points_mm, dtype=np.float64))
    relative = points - camera.eye_mm
    return np.column_stack(
        [relative @ camera.right, -(relative @ camera.up), relative @ camera.forward]
    ) / 1000.0


def _world_m_to_camera_m(transform: np.ndarray, points_m: np.ndarray) -> np.ndarray:
    points = np.atleast_2d(np.asarray(points_m, dtype=np.float64))
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    camera_xyz_up = (rotation.T @ (points - translation).T).T
    camera_xyz_up[:, 1] *= -1.0
    return camera_xyz_up


def _intersection_area(left: list[float], right: list[float]) -> float:
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _projected_bbox(camera: PerspectiveCamera, box: dict[str, Any]) -> list[float] | None:
    pixels, depths = camera.project(obb_corners(box))
    valid = depths > 100.0
    if int(valid.sum()) < 4:
        return None
    visible = pixels[valid]
    return [
        float(visible[:, 0].min()),
        float(visible[:, 1].min()),
        float(visible[:, 0].max()),
        float(visible[:, 1].max()),
    ]


def _s3d_catalog(raw_records: list[dict[str, Any]]) -> dict[tuple[str, int, str], list[dict[str, Any]]]:
    objects: dict[tuple[str, int, int], dict[str, Any]] = {}
    for record in raw_records:
        key = (record["scene_id"], int(record["target_room_id"]), int(record["object_id"]))
        relative = float(record.get("object_relative_visibility", 0.0))
        visible = int(record.get("object_visible_pixels_in_crop", 0))
        inferred_max = int(round(visible / relative)) if relative > 1e-8 else 0
        if key not in objects:
            objects[key] = {
                "scene_id": record["scene_id"],
                "room_id": int(record["target_room_id"]),
                "object_id": int(record["object_id"]),
                "target_class": record["target_class"],
                "source_semantic_name": record["source_semantic_name"],
                "box": record["object_bbox_3d"],
                "max_visible_pixels": inferred_max,
                "witness_frame_dir": record.get("witness_frame_dir"),
            }
        else:
            existing = objects[key]
            if existing["target_class"] != record["target_class"]:
                raise ValueError(f"conflicting Structured3D class for {key}")
            existing["max_visible_pixels"] = max(existing["max_visible_pixels"], inferred_max)
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for obj in objects.values():
        grouped[(obj["scene_id"], obj["room_id"], obj["target_class"])].append(obj)
    for values in grouped.values():
        values.sort(key=lambda item: item["object_id"])
    return grouped


def _s3d_target_truth(
    record: dict[str, Any],
    target_class: str,
    objects: list[dict[str, Any]],
    final_box: list[int],
    instance_full: np.ndarray,
    camera: PerspectiveCamera,
) -> tuple[str | None, list[dict[str, Any]], dict[str, int]]:
    crop = [float(value) for value in final_box]
    targets: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    for obj in objects:
        object_id = int(obj["object_id"])
        visible_pixels = int((instance_full[final_box[1] : final_box[3], final_box[0] : final_box[2]] == object_id).sum())
        bbox = _projected_bbox(camera, obj["box"])
        if bbox is None:
            overlap_fraction = 0.0
            visible_fraction = 0.0
        else:
            projected_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            intersection = _intersection_area(bbox, crop)
            overlap_fraction = intersection / projected_area
            visible_fraction = visible_pixels / max(1.0, intersection)
        max_pixels = max(int(obj.get("max_visible_pixels", 0)), visible_pixels)
        relative_visibility = visible_pixels / max(1, max_pixels)
        if visible_pixels <= 5:
            status = "unobserved"
        elif visible_pixels >= 30 and (
            visible_fraction <= 0.45 or overlap_fraction <= 0.85 or relative_visibility <= 0.70
        ):
            status = "partially_visible"
        elif 5 < visible_pixels < 30:
            status = "ambiguous"
        else:
            status = "fully_visible"
        statuses[status] += 1

        corners_world_mm = obb_corners(obj["box"])
        corners_camera_m = _world_mm_to_camera_m(camera, corners_world_mm)
        center_camera_m = _world_mm_to_camera_m(
            camera, np.asarray(obj["box"]["centroid"], dtype=np.float64)
        )[0]
        targets.append(
            {
                "object_id": object_id,
                "target_class": target_class,
                "source_semantic_name": obj["source_semantic_name"],
                "center_camera_m": center_camera_m.tolist(),
                "corners_camera_m": corners_camera_m.tolist(),
                "obb_world_mm": obj["box"],
                "visible_pixels_in_final": visible_pixels,
                "visibility_status": status,
                "projected_bbox_full_px": bbox,
                "projected_overlap_fraction": overlap_fraction,
                "relative_visibility": relative_visibility,
            }
        )
    if statuses["fully_visible"] or statuses["ambiguous"]:
        return None, targets, dict(statuses)
    visibility = "partially_visible" if statuses["partially_visible"] else "unobserved"
    return visibility, targets, dict(statuses)


def _materialize_s3d_observation(
    record: dict[str, Any],
    observation_id: str,
    output_root: Path,
    inset_fraction: float,
    target_side_margin_mm: float,
) -> tuple[dict[str, Any], np.ndarray, PerspectiveCamera, list[int]]:
    room_evidence = _structured_room_entry_evidence(record)
    rgb_full = Image.open(record["rgb_path"]).convert("RGB")
    depth_full = np.asarray(Image.open(record["depth_path"]))
    semantic_full = np.asarray(Image.open(record["semantic_path"]))
    instance_full = np.asarray(Image.open(record["instance_path"]))
    camera = PerspectiveCamera.from_pose(record["camera_pose_values"], rgb_full.width, rgb_full.height)
    outer_polygon = _structured_polygon(record)
    target_mask, plane_evidence = _structured_target_side_mask(
        record, depth_full, target_side_margin_mm
    )
    final_box, safe_polygon, cutoff_metrics = _safe_interior_box(
        outer_polygon,
        rgb_full.width,
        rgb_full.height,
        inset_fraction,
        inclusion_mask=target_mask,
    )
    safe_width = max(1.0, float(safe_polygon[:, 0].max() - safe_polygon[:, 0].min()))
    safe_height = max(1.0, float(safe_polygon[:, 1].max() - safe_polygon[:, 1].min()))
    if (final_box[2] - final_box[0]) / safe_width < 0.30:
        raise ValueError("depth-verified crop is too narrow relative to the doorway")
    if (final_box[3] - final_box[1]) / safe_height < 0.40:
        raise ValueError("depth-verified crop is too short relative to the doorway")
    if (float(safe_polygon[:, 1].max()) - final_box[3]) / safe_height > 0.20:
        raise ValueError("depth-verified crop does not reach the lower doorway/floor region")
    visual_evidence = _structured_visual_evidence(record, final_box)

    public_dir = output_root / "public" / "observations" / observation_id
    private_dir = output_root / "private" / "observations" / observation_id
    audit_dir = output_root / "audit" / "observations" / observation_id
    public_dir.mkdir(parents=True)
    private_dir.mkdir(parents=True)
    audit_dir.mkdir(parents=True)
    rgb_crop = rgb_full.crop(tuple(final_box))
    rgb_crop.save(public_dir / "input_rgb.png")
    Image.fromarray(depth_full[final_box[1] : final_box[3], final_box[0] : final_box[2]]).save(
        private_dir / "input_depth_mm.png"
    )
    Image.fromarray(semantic_full[final_box[1] : final_box[3], final_box[0] : final_box[2]]).save(
        private_dir / "input_semantic.png"
    )
    Image.fromarray(instance_full[final_box[1] : final_box[3], final_box[0] : final_box[2]]).save(
        private_dir / "input_instance.png"
    )
    overlay = _render_overlay(
        rgb_full,
        safe_polygon,
        final_box,
        f"{observation_id} | {record['source_room_type']} -> {record['target_room_type']}",
    )
    overlay.save(audit_dir / "cutoff_overlay.png")
    rgb_crop.save(audit_dir / "interior_rgb.png")

    camera_record = {
        "schema_version": 2,
        "frame": "opencv_camera_x_right_y_down_z_forward",
        "metric_unit": "metres",
        "image_width": rgb_crop.width,
        "image_height": rgb_crop.height,
        "intrinsics": _adjust_intrinsics(record["camera_intrinsics"], final_box),
    }
    _write_json(public_dir / "camera.json", camera_record)
    evidence = {
        "schema_version": 2,
        "dataset": "Structured3D",
        "scene_id": record["scene_id"],
        "source_split": "train_number_range_00000_02999",
        "source_doorway_id": _s3d_doorway_id(record),
        "source_room_id": int(record["source_room_id"]),
        "target_room_id": int(record["target_room_id"]),
        "source_room_type": record["source_room_type"],
        "target_room_type": record["target_room_type"],
        "door_id": int(record["door_id"]),
        "room_entry_evidence": room_evidence,
        "door_plane_evidence": plane_evidence,
        "visual_interior_evidence": visual_evidence,
        "cutoff_metrics": cutoff_metrics,
        "outer_aperture_polygon_full_px": outer_polygon.tolist(),
        "safe_aperture_polygon_full_px": safe_polygon.tolist(),
        "interior_crop_box_full_px": final_box,
        "camera_to_world_m": _camera_to_world(camera).tolist(),
        "source_paths": {
            "rgb": record["rgb_path"],
            "depth": record["depth_path"],
            "semantic": record["semantic_path"],
            "instance": record["instance_path"],
        },
    }
    _write_json(private_dir / "evidence.json", evidence)
    observation = {
        "schema_version": 2,
        "observation_id": observation_id,
        "dataset": "Structured3D",
        "scene_id": record["scene_id"],
        "split_group": f"Structured3D:{record['scene_id']}",
        "image_size": [rgb_crop.width, rgb_crop.height],
        "depth_format": "uint16_millimetres_png",
        "public_files": {
            "input_rgb": f"public/observations/{observation_id}/input_rgb.png",
            "camera": f"public/observations/{observation_id}/camera.json",
        },
        "private_files": {
            "input_depth": f"private/observations/{observation_id}/input_depth_mm.png",
            "input_semantic": f"private/observations/{observation_id}/input_semantic.png",
            "input_instance": f"private/observations/{observation_id}/input_instance.png",
            "evidence": f"private/observations/{observation_id}/evidence.json",
        },
        "audit_files": {
            "cutoff_overlay": f"audit/observations/{observation_id}/cutoff_overlay.png",
            "interior_rgb": f"audit/observations/{observation_id}/interior_rgb.png",
        },
    }
    return observation, instance_full, camera, final_box


def _matterport_axes_and_corners(obj: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.asarray(obj["obb_center"], dtype=np.float64)
    size = np.asarray(obj["obb_size"], dtype=np.float64)
    axis1 = np.asarray(obj["obb_axis1"], dtype=np.float64)
    axis1 /= max(1e-12, float(np.linalg.norm(axis1)))
    axis2 = np.asarray(obj["obb_axis2"], dtype=np.float64)
    axis2 /= max(1e-12, float(np.linalg.norm(axis2)))
    axis3 = np.cross(axis1, axis2)
    axis3 /= max(1e-12, float(np.linalg.norm(axis3)))
    axes = np.stack([axis1, axis2, axis3])
    corners = np.asarray(
        [
            center + sx * size[0] * axis1 + sy * size[1] * axis2 + sz * size[2] * axis3
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
    )
    return center, axes, corners


def _mp_visibility(task: dict[str, Any] | None) -> str:
    if task is None:
        return "missing"
    observation = str(task.get("observation", ""))
    visible = task.get("seg_validation", {}).get("visible") is True
    if observation == "fully_in_crop" and visible:
        return "fully_visible"
    if observation == "partially_in_crop" and visible:
        return "partially_visible"
    return "unobserved"


def _materialize_matterport_observation(
    records: list[dict[str, Any]],
    observation_id: str,
    source_root: Path,
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    representative = max(records, key=lambda row: (float(row.get("crop_visible_fraction", 0.0)), row["task_id"]))
    files = representative["package_files"]
    if "input_depth" not in files:
        raise ValueError("strict consolidated track requires registered crop depth")
    rgb_source = source_root / files["input_rgb"]
    depth_source = source_root / files["input_depth"]
    camera_source = source_root / files["camera"]
    occupancy_source = source_root / files["occupancy_semantics"]
    rgb = Image.open(rgb_source).convert("RGB")
    depth = np.load(depth_source)
    if depth.shape != (rgb.height, rgb.width):
        raise ValueError(f"Matterport RGB/depth shape mismatch: {(rgb.height, rgb.width)} vs {depth.shape}")

    public_dir = output_root / "public" / "observations" / observation_id
    private_dir = output_root / "private" / "observations" / observation_id
    audit_dir = output_root / "audit" / "observations" / observation_id
    public_dir.mkdir(parents=True)
    private_dir.mkdir(parents=True)
    audit_dir.mkdir(parents=True)
    _copy_release_file(rgb_source, public_dir / "input_rgb.png")
    _copy_release_file(depth_source, private_dir / "input_depth_m.npy")
    _copy_release_file(occupancy_source, private_dir / "scene_occupancy_semantics.json")
    if "full_rgb_audit" in files:
        _copy_release_file(source_root / files["full_rgb_audit"], audit_dir / "full_rgb.png")
    _copy_release_file(rgb_source, audit_dir / "interior_rgb.png")

    crop_box = [int(value) for value in representative["crop_box_px"]]
    camera_record = {
        "schema_version": 2,
        "frame": "opencv_camera_x_right_y_down_z_forward",
        "metric_unit": "metres",
        "image_width": rgb.width,
        "image_height": rgb.height,
        "intrinsics": _adjust_intrinsics(representative["camera_intrinsics"], crop_box),
    }
    _write_json(public_dir / "camera.json", camera_record)
    occupancy = json.loads(occupancy_source.read_text())
    transform = np.asarray(representative["camera_to_world"], dtype=np.float64)
    evidence = {
        "schema_version": 2,
        "dataset": "Matterport3D",
        "scene_id": representative["scene_id"],
        "source_doorway_id": representative["doorway_id"],
        "source_room_id": int(representative["source_room_id"]),
        "target_room_id": int(representative["target_room_id"]),
        "source_room_type": representative.get("source_room_type"),
        "target_room_type": representative.get("target_room_type"),
        "cutoff_policy": "three_reviewer_consensus_manual_interior_crop",
        "camera_outside_target_room": True,
        "crop_center_ray_hits_target_room": True,
        "crop_box_full_px": crop_box,
        "camera_to_world_m": transform.tolist(),
        "source_camera_file": str(camera_source),
    }
    _write_json(private_dir / "evidence.json", evidence)
    observation = {
        "schema_version": 2,
        "observation_id": observation_id,
        "dataset": "Matterport3D",
        "scene_id": representative["scene_id"],
        "split_group": f"Matterport3D:{representative['scene_id']}",
        "image_size": [rgb.width, rgb.height],
        "depth_format": "float_metric_npy",
        "public_files": {
            "input_rgb": f"public/observations/{observation_id}/input_rgb.png",
            "camera": f"public/observations/{observation_id}/camera.json",
        },
        "private_files": {
            "input_depth": f"private/observations/{observation_id}/input_depth_m.npy",
            "occupancy_semantics": f"private/observations/{observation_id}/scene_occupancy_semantics.json",
            "evidence": f"private/observations/{observation_id}/evidence.json",
        },
        "audit_files": {
            "interior_rgb": f"audit/observations/{observation_id}/interior_rgb.png",
            **(
                {"full_rgb": f"audit/observations/{observation_id}/full_rgb.png"}
                if "full_rgb_audit" in files
                else {}
            ),
        },
    }
    return observation, occupancy, transform


def _matterport_queries(
    observation: dict[str, Any],
    source_records: list[dict[str, Any]],
    occupancy: dict[str, Any],
    transform: np.ndarray,
    source_task_index: dict[tuple[str, int], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    representative = source_records[0]
    target_room_id = int(representative["target_room_id"])
    image_id = representative["doorway_id"].split(":", 1)[1]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obj in occupancy.get("objects", []):
        if int(obj.get("region_id", -1)) != target_room_id:
            continue
        target_class = MPCAT40_TO_MATTERDOOR.get(str(obj.get("mpcat40_name", "")))
        if target_class:
            grouped[target_class].append(obj)

    queries: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    for target_class, objects in sorted(grouped.items()):
        targets: list[dict[str, Any]] = []
        statuses: Counter[str] = Counter()
        for obj in sorted(objects, key=lambda item: int(item["id"])):
            object_id = int(obj["id"])
            status = _mp_visibility(source_task_index.get((image_id, object_id)))
            statuses[status] += 1
            center, axes, corners = _matterport_axes_and_corners(obj)
            targets.append(
                {
                    "object_id": object_id,
                    "target_class": target_class,
                    "source_semantic_name": obj.get("mpcat40_name"),
                    "source_raw_label": obj.get("raw_label"),
                    "center_camera_m": _world_m_to_camera_m(transform, center)[0].tolist(),
                    "corners_camera_m": _world_m_to_camera_m(transform, corners).tolist(),
                    "obb_world_m": {
                        "center": center.tolist(),
                        "axes": axes.tolist(),
                        "half_extents": [float(value) for value in obj["obb_size"]],
                    },
                    "visibility_status": status,
                }
            )
        reason = None
        if statuses["missing"]:
            reason = "same_class_target_missing_exhaustive_visibility_record"
        elif statuses["fully_visible"]:
            reason = "same_class_target_fully_visible_in_final_crop"
        visibility = "partially_visible" if statuses["partially_visible"] else "unobserved"
        query_id = _stable_id("q", f"{observation['observation_id']}|{target_class}")
        if reason:
            rejections.append(
                {
                    "query_id": query_id,
                    "observation_id": observation["observation_id"],
                    "dataset": "Matterport3D",
                    "target_class": target_class,
                    "reason": reason,
                    "instance_status_counts": dict(statuses),
                }
            )
            continue
        queries.append(
            {
                "query_id": query_id,
                "observation_id": observation["observation_id"],
                "dataset": "Matterport3D",
                "scene_id": observation["scene_id"],
                "target_class": target_class,
                "visibility": visibility,
                "targets": targets,
                "instance_status_counts": dict(statuses),
            }
        )
    return queries, rejections


def _public_query(row: dict[str, Any], observation: dict[str, Any], split: str) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "query_id": row["query_id"],
        "observation_id": row["observation_id"],
        "dataset": row["dataset"],
        "split": split,
        "target_class": row["target_class"],
        "input_rgb": observation["public_files"]["input_rgb"],
        "camera": observation["public_files"]["camera"],
        "maximum_ordered_supports": 16,
    }


def _scene_split(split_group: str) -> str:
    bucket = int(hashlib.sha256(split_group.encode("utf-8")).hexdigest()[:8], 16) % 10
    return "dev" if bucket == 0 else "test"


def _choose_primary(queries: list[dict[str, Any]], minimum_cell: int = 20) -> tuple[list[str], dict[str, Any]]:
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        by_cell[(query["dataset"], query["target_class"], query["visibility"])].append(query)
    datasets = ("Matterport3D", "Structured3D")
    classes = sorted({query["target_class"] for query in queries})
    selected: list[str] = []
    quotas: dict[str, int] = {}
    for target_class in classes:
        for visibility in ("partially_visible", "unobserved"):
            counts = [len(by_cell[(dataset, target_class, visibility)]) for dataset in datasets]
            quota = min(counts)
            if quota < minimum_cell:
                continue
            quotas[f"{target_class}|{visibility}"] = quota
            for dataset in datasets:
                cell = sorted(
                    by_cell[(dataset, target_class, visibility)],
                    key=lambda row: _stable_order(row["query_id"]),
                )
                selected.extend(row["query_id"] for row in cell[:quota])
    selected_set = set(selected)
    report = {
        "minimum_per_dataset_cell": minimum_cell,
        "cell_quotas_per_dataset": quotas,
        "query_count": len(selected),
        "dataset_counts": {
            dataset: sum(query["query_id"] in selected_set and query["dataset"] == dataset for query in queries)
            for dataset in datasets
        },
        "visibility_counts": {
            visibility: sum(
                query["query_id"] in selected_set and query["visibility"] == visibility for query in queries
            )
            for visibility in ("partially_visible", "unobserved")
        },
    }
    return sorted(selected), report


def _write_cards(output_root: Path, summary: dict[str, Any], primary: dict[str, Any]) -> None:
    observations = summary["observation_count"]
    queries = summary["query_count"]
    primary_cells = ", ".join(sorted(primary["cell_quotas_per_dataset"])) or "none"
    if primary["visibility_counts"].get("partially_visible", 0) == 0:
        primary_coverage_note = (
            f"No partial-visibility cell met the frozen minimum of "
            f"{primary['minimum_per_dataset_cell']} queries per source, so the cross-domain "
            "headline panel is explicitly an unobserved-object test."
        )
    else:
        primary_coverage_note = "The headline panel contains both visibility regimes."
    benchmark_card = f"""# MatterDoor benchmark card

## Scientific position

Navigation is the motivation, not the experiment. Prior embodied-navigation work already establishes that richer semantic history and exploration can improve search. MatterDoor begins after that result and asks the next scientific question: **under previously unseen scenes and source/domain shift, is a zero-shot generative 3D distribution sufficiently accurate, calibrated, physically valid and decision-useful to deserve the name belief?**

Given one calibrated pre-entry doorway-interior RGB observation and an object-class query, every valid target is either partially visible or unobserved in the final crop. A method predicts a weighted metric 3D distribution over all matching target locations in the adjacent room. The benchmark separates plausible-looking samples from trustworthy belief: probability mass must reach the true objects, uncertainty must remain meaningful, supports must obey room geometry, and the distribution must improve a frozen single-shot search decision.

MatterDoor is evaluation-only. It provides no benchmark training split, does not train a navigation policy and does not re-prove that semantic memory helps navigation. Its controlled actionability test measures whether the predicted belief supplies useful evidence to a fixed downstream consumer.

## Version and composition

- Schema version: 2
- Build job: {summary['slurm_job_id']}
- Observations: {observations:,}
- Doorway-class queries: {queries:,}
- Matterport3D observations: {summary['dataset_observation_counts'].get('Matterport3D', 0):,}
- Structured3D observations: {summary['dataset_observation_counts'].get('Structured3D', 0):,}
- Matterport3D buildings: {summary['dataset_scene_counts'].get('Matterport3D', 0):,}
- Structured3D scenes: {summary['dataset_scene_counts'].get('Structured3D', 0):,}
- Partially visible queries: {summary['visibility_counts'].get('partially_visible', 0):,}
- Unobserved queries: {summary['visibility_counts'].get('unobserved', 0):,}
- Locked cross-domain primary queries: {primary['query_count']:,}
- Primary panel per-source queries: {primary['dataset_counts'].get('Matterport3D', 0):,}
- Primary panel partial / unobserved: {primary['visibility_counts'].get('partially_visible', 0):,} / {primary['visibility_counts'].get('unobserved', 0):,}

Each physical doorway observation is stored once. The evaluation unit is `(doorway observation, queried class)`, and all eligible same-class instances in the target room are unioned as ground truth.

## Method-visible contract

`public/queries.jsonl` supplies an opaque query ID, one native-resolution lossless RGB aperture crop, crop-adjusted intrinsics, the queried class, the camera-frame output convention, and a maximum of 16 ordered supports. It does not expose depth, room IDs, visibility, target geometry, semantic rasters, source paths, or future observations.

## Evaluator-private truth

`private/ground_truth.jsonl` contains visibility, all matching target OBBs in the common camera frame, instance multiplicity and source provenance. Registered depth and structural/semantic evidence live under `private/observations/`.

## Entry and cutoff eligibility

Structured3D observations must satisfy all of the following before a crop is created: camera geometrically inside source room A and outside target room B; a floor-touching annotated passage directly joins A and B; the camera ray crosses that passage into B; targets lie inside B and on the far side of the same portal; the crop is the largest axis-aligned rectangle inside a 6% inset projected aperture whose observed points lie inside B and at least 0.35 m beyond the portal plane; and door/window/curtain-dominated views are rejected. Matterport3D uses the original three-reviewer consensus interior crop and enters the strict track only when aligned metric crop depth exists.

## Required prediction

Return one JSONL record per query with 1--16 supports ordered by descending weight. Each support contains finite `xyz_m=[x,y,z]` coordinates in the documented OpenCV camera frame (`x` right, `y` down, `z` forward) and a finite non-negative weight. Weights must sum to one within `1e-6`; deterministic methods return one support with weight one. Missing, duplicate, malformed or invalid query records remain in the denominator as failures and are never silently renormalized.

## Evaluation

Primary belief measures are Mass@1m, localization log score and top-1 box-gap distance. Distribution diagnostics include mOPR/bOPR at 0.25/0.5/1m and cumulative prefixes `K={{1,4,8,16}}`. Physical diagnostics include target-room containment, structural violations, support and metric scale. Actionability uses one frozen first-goal consumer over evaluator-private geometry. All comparisons are paired on identical query IDs; uncertainty is bootstrapped by doorway, with scene/building clustering as sensitivity analysis.

The headline comparison is the locked cross-domain panel in `panels/primary_cross_domain_query_ids.txt`. It has equal Matterport3D and Structured3D counts in every retained class-by-visibility cell. Retained cells in this release are: {primary_cells}. {primary_coverage_note} The {summary['visibility_counts'].get('partially_visible', 0):,} partial-visibility queries remain mandatory source-stratified secondary evaluation; they must not be presented as cross-source balanced. Dataset-specific results and the exhaustive pool are mandatory secondary reports.

## Leakage and split policy

No MatterDoor-specific training or adaptation is permitted for the evaluation-only claim. `dev` and `test` are deterministically scene/building-disjoint. The workspace includes private truth for development; a hosted benchmark must physically withhold the test private tree.

## Known limitations

Structured3D is synthetic and Matterport3D is captured real imagery. The two sources use different aperture evidence and depth encodings, so source-stratified reporting is mandatory. MatterDoor measures robustness across unseen scenes and sources, but a method may claim a quantified train-to-test distribution shift only when its own pretraining data are documented. The object catalog is limited to released semantic classes and geometry. The benchmark measures pre-entry belief quality and controlled actionability, not full embodied robustness, interaction, or physical-robot safety.
"""
    dataset_card = f"""# MatterDoor dataset card

## Summary

MatterDoor v2 is a consolidated evaluation dataset of {observations:,} unique calibrated doorway-interior observations and {queries:,} object-conditioned metric 3D queries from Matterport3D and Structured3D. Targets are measured after the final aperture cutoff and are either partially visible or unobserved.

## Directory schema

```text
public/queries.jsonl
public/observations/<observation_id>/input_rgb.png
public/observations/<observation_id>/camera.json
private/ground_truth.jsonl
private/observations/<observation_id>/...
audit/observations/<observation_id>/...
panels/*.txt
rejections/*.jsonl
summary.json
validation.json
AGENTS.md
SHA256SUMS
```

Public files are sufficient to run a method. Private files are sufficient to reproduce membership, visibility, metric target geometry and structural checks. Audit overlays show the accepted Structured3D aperture polygon in yellow and final crop in green.

Every listed RGB, camera, depth, semantic, instance, occupancy and evidence payload is physically materialized inside this release as a regular storage-independent file. Runtime evaluation does not dereference source-dataset paths. Source paths retained in private evidence are provenance only.

## Collection and preprocessing

Matterport3D observations are recovered from the exhaustive object enumeration over the original manually accepted three-reviewer doorway crops. Structured3D candidates come only from scene numbers 00000--02999 and are filtered using released room, door, pose, depth, instance and 3D OBB annotations. Source datasets are never modified.

The final crop is stored at native resolution as a lossless PNG. Depth is aligned pixel-for-pixel but evaluator-private. Structured3D depth is unsigned 16-bit millimetres; Matterport3D depth retains its source metric NumPy representation. Intrinsics are translated to the final crop coordinate system.

## Query construction

Objects are grouped by target-room semantic class. All eligible matching instances form one query ground-truth set. A query is rejected if any matching target is fully visible or has ambiguous visibility. It is `partially_visible` if at least one retained instance has verified target pixels in the final image and `unobserved` otherwise.

## Splits and panels

The dataset is evaluation-only. Deterministic hashing assigns entire Structured3D scenes and Matterport3D buildings to scene-disjoint `dev` or `test` groups. The exhaustive query set is in `public/queries.jsonl`; the equal-source primary panel is frozen under `panels/`.

## Privacy, safety and bias

Structured3D is synthetic. Matterport3D may inherit visual, geographic and household biases from its source collection. This package contains indoor scene imagery and no newly collected personal information. It is not intended for surveillance, person localization, safety-critical navigation or claims about universal household distributions.

## Licensing and distribution

This derived package does not grant rights beyond the underlying Matterport3D and Structured3D terms. Source attribution, redistribution eligibility and access controls must be reviewed before any public release. Internal absolute source paths are evaluator-private and must be removed from a distributable archive.

## Maintenance

Membership, thresholds, query IDs and the primary panel are immutable for schema version 2. Corrections require a new version, a machine-readable change log and re-evaluation of every method on identical new IDs.
"""
    agents_guide = f"""# MatterDoor v2 release instructions

## Authoritative state

This directory is a complete, evaluator-ready MatterDoor v2 release generated by Slurm job {summary['slurm_job_id']}. `summary.json` and `validation.json` are authoritative. The release contains {observations:,} query-bearing doorway observations and {queries:,} doorway-class queries. Do not infer counts from an older paper table or mining directory.

All RGB, camera, depth, semantic/instance or occupancy, evidence and target-geometry payloads used by the benchmark are physically present below this directory. They are independent regular files, not symlinks or hard links to source datasets. Absolute source paths in private evidence are provenance records only.

## Scientific question

Navigation is finished motivation: prior work shows that richer semantic state can improve search. This benchmark does not train or compare navigation policies. It tests the next question: whether a zero-shot generative metric 3D distribution remains accurate, calibrated, physically coherent and useful for a fixed single-shot search decision under unseen-scene and cross-source distribution shift. A visually plausible set of samples is not automatically a belief.

The unit is `(one pre-entry doorway observation, one queried object class)`. All eligible same-class instances inside the exact target room are unioned as evaluator truth. Valid targets are partially visible or unobserved after the final crop. A prediction contains 1--16 supports ordered by descending weight in OpenCV camera coordinates (`x` right, `y` down, `z` forward), metres. Weights are finite, non-negative and sum to one within `1e-6`; invalid records are failures rather than silently renormalized.

## Access boundary

- Method code may read only `public/queries.jsonl` and files referenced below `public/`.
- `private/` is evaluator-only: registered depth, semantics/occupancy, visibility and metric target geometry.
- `audit/` is dataset-curation evidence, not method input.
- `rejections/` is the complete reason-coded exclusion ledger.
- `panels/primary_cross_domain_query_ids.txt` is the locked headline panel.
- `SHA256SUMS` is the release integrity manifest.

The primary cross-domain panel has {primary['query_count']:,} unobserved queries, balanced {primary['dataset_counts'].get('Matterport3D', 0):,}/{primary['dataset_counts'].get('Structured3D', 0):,} across Matterport3D and Structured3D. Partial-visibility queries are mandatory source-stratified secondary evaluation because no partial cell met the frozen minimum-per-source criterion.

## Immutability and execution

Do not edit membership, thresholds, panels, splits, labels, private truth or files in place. Any scientific correction requires a new versioned build and fresh checksums. Never move private test truth into a method-visible location. Missing or invalid method outputs remain failures in the denominator.

The parent repository `AGENTS.md` applies. Never run validation, rendering, preprocessing, inference, hashing or benchmarks on the login node. Use the project Slurm entrypoints. The reproducible builder is `doorway_miner/src/doorway_miner/full_benchmark.py`; the full CPU job is `cluster/slurm_doorway_full_benchmark_v2_cpu.sh`; integrity is generated by `cluster/slurm_doorway_release_integrity_cpu.sh`.
"""
    (output_root / "BENCHMARK_CARD.md").write_text(benchmark_card)
    (output_root / "DATASET_CARD.md").write_text(dataset_card)
    (output_root / "AGENTS.md").write_text(agents_guide)


def _make_audit_montages(output_root: Path, observations: list[dict[str, Any]]) -> None:
    selected = sorted(observations, key=lambda row: _stable_order(row["observation_id"]))[:120]
    montage_root = output_root / "audit" / "montages"
    montage_root.mkdir(parents=True, exist_ok=True)
    for page_index in range(0, len(selected), 20):
        page = selected[page_index : page_index + 20]
        canvas = Image.new("RGB", (5 * 320, 4 * 260), (20, 20, 20))
        for index, observation in enumerate(page):
            audit_files = observation["audit_files"]
            source = output_root / audit_files.get("cutoff_overlay", audit_files["interior_rgb"])
            image = Image.open(source).convert("RGB")
            image.thumbnail((320, 240), Image.Resampling.LANCZOS)
            card = Image.new("RGB", (320, 260), (20, 20, 20))
            card.paste(image, ((320 - image.width) // 2, 0))
            ImageDraw.Draw(card).text(
                (5, 242),
                f"{observation['observation_id']} {observation['dataset']}",
                fill=(255, 255, 255),
                font=ImageFont.load_default(),
            )
            canvas.paste(card, ((index % 5) * 320, (index // 5) * 260))
        canvas.save(montage_root / f"review_{page_index // 20:02d}.jpg", quality=94, subsampling=0)


def _validate(
    output_root: Path,
    observations: list[dict[str, Any]],
    public_queries: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    primary_ids: set[str],
    primary_report: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    observation_by_id = {row["observation_id"]: row for row in observations}
    if len(observation_by_id) != len(observations):
        errors.append("duplicate observation IDs")
    query_ids = [row["query_id"] for row in public_queries]
    if len(set(query_ids)) != len(query_ids):
        errors.append("duplicate public query IDs")
    truth_by_id = {row["query_id"]: row for row in ground_truth}
    if set(query_ids) != set(truth_by_id):
        errors.append("public/private query ID mismatch")
    used_observation_ids = {row["observation_id"] for row in public_queries}
    if used_observation_ids != set(observation_by_id):
        missing = len(used_observation_ids - set(observation_by_id))
        orphaned = len(set(observation_by_id) - used_observation_ids)
        errors.append(
            f"observation/query membership mismatch: {missing} missing, {orphaned} orphaned"
        )
    if not primary_ids.issubset(set(query_ids)):
        errors.append("primary panel contains unknown query IDs")
    if primary_report["dataset_counts"].get("Matterport3D") != primary_report["dataset_counts"].get("Structured3D"):
        errors.append("primary panel source counts are unequal")

    for observation in observations:
        rgb_path = output_root / observation["public_files"]["input_rgb"]
        camera_path = output_root / observation["public_files"]["camera"]
        depth_path = output_root / observation["private_files"]["input_depth"]
        payload_paths = {
            output_root / relative_path
            for namespace in ("public_files", "private_files", "audit_files")
            for relative_path in observation[namespace].values()
        }
        for payload_path in payload_paths:
            if payload_path.is_symlink():
                errors.append(
                    f"{observation['observation_id']}: symlinked payload {payload_path.name}"
                )
            elif not payload_path.is_file():
                errors.append(
                    f"{observation['observation_id']}: missing payload {payload_path.name}"
                )
            elif payload_path.stat().st_nlink != 1:
                errors.append(
                    f"{observation['observation_id']}: hard-linked payload {payload_path.name}"
                )
        if not rgb_path.is_file() or not camera_path.is_file() or not depth_path.is_file():
            errors.append(f"{observation['observation_id']}: missing required observation file")
            continue
        rgb = Image.open(rgb_path)
        camera = json.loads(camera_path.read_text())
        if [rgb.width, rgb.height] != observation["image_size"]:
            errors.append(f"{observation['observation_id']}: RGB size mismatch")
        if [camera["image_width"], camera["image_height"]] != observation["image_size"]:
            errors.append(f"{observation['observation_id']}: camera size mismatch")
        if observation["dataset"] == "Structured3D":
            depth_shape = np.asarray(Image.open(depth_path)).shape
        else:
            depth_shape = np.load(depth_path, mmap_mode="r").shape
        if depth_shape != (rgb.height, rgb.width):
            errors.append(f"{observation['observation_id']}: RGB/depth size mismatch")

    for query in public_queries:
        if query["observation_id"] not in observation_by_id:
            errors.append(f"{query['query_id']}: unknown observation")
        forbidden = {"visibility", "targets", "target_room_id", "source_room_id"}
        if forbidden & set(query):
            errors.append(f"{query['query_id']}: private field leaked into public query")
        truth = truth_by_id.get(query["query_id"])
        if not truth or not truth.get("targets"):
            errors.append(f"{query['query_id']}: missing target truth")
        elif truth["visibility"] not in {"partially_visible", "unobserved"}:
            errors.append(f"{query['query_id']}: invalid visibility")

    return {
        "schema_version": 2,
        "status": "pass" if not errors else "fail",
        "error_count": len(errors),
        "errors": errors[:100],
        "verified_observation_count": len(observations),
        "verified_query_count": len(public_queries),
        "verified_primary_query_count": len(primary_ids),
        "all_observations_have_registered_depth": not any(
            "missing required observation file" in error or "RGB/depth" in error for error in errors
        ),
        "all_payloads_storage_independent": not any(
            "symlinked payload" in error or "hard-linked payload" in error for error in errors
        ),
        "public_private_separation_checked": True,
    }


def build_full_benchmark(
    output_root: Path,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    matterport_root: Path = DEFAULT_MATTERPORT_ROOT,
    structured_roots: list[Path] | None = None,
    structured_inset_fraction: float = 0.06,
    target_side_margin_mm: float = 350.0,
    max_structured_groups: int | None = None,
    max_matterport_groups: int | None = None,
) -> dict[str, Any]:
    _require_slurm()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    structured_roots = structured_roots or DEFAULT_STRUCTURED_ROOTS

    raw_s3d: list[dict[str, Any]] = []
    for root in structured_roots:
        raw_s3d.extend(_read_jsonl(root / "candidates.jsonl"))
    s3d_catalog = _s3d_catalog(raw_s3d)
    s3d_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in raw_s3d:
        s3d_groups[_s3d_doorway_id(record)].append(record)

    observations: list[dict[str, Any]] = []
    ground_truth: list[dict[str, Any]] = []
    observation_rejections: list[dict[str, Any]] = []
    query_rejections: list[dict[str, Any]] = []

    structured_items = sorted(s3d_groups.items())
    if max_structured_groups is not None:
        structured_items = structured_items[:max_structured_groups]
    for index, (doorway_id, records) in enumerate(structured_items):
        representative = max(records, key=lambda row: (float(row.get("score", 0.0)), -int(row["object_id"])))
        observation_id = _stable_id("s3d", doorway_id)
        try:
            observation, instance_full, camera, final_box = _materialize_s3d_observation(
                representative,
                observation_id,
                output_root,
                structured_inset_fraction,
                target_side_margin_mm,
            )
            observations.append(observation)
            classes = sorted(
                target_class
                for scene_id, room_id, target_class in s3d_catalog
                if scene_id == representative["scene_id"]
                and room_id == int(representative["target_room_id"])
            )
            for target_class in classes:
                objects = s3d_catalog[
                    (representative["scene_id"], int(representative["target_room_id"]), target_class)
                ]
                visibility, targets, statuses = _s3d_target_truth(
                    representative, target_class, objects, final_box, instance_full, camera
                )
                query_id = _stable_id("q", f"{observation_id}|{target_class}")
                if visibility is None:
                    query_rejections.append(
                        {
                            "query_id": query_id,
                            "observation_id": observation_id,
                            "dataset": "Structured3D",
                            "target_class": target_class,
                            "reason": "same_class_target_fully_visible_or_ambiguous",
                            "instance_status_counts": statuses,
                        }
                    )
                    continue
                ground_truth.append(
                    {
                        "schema_version": 2,
                        "query_id": query_id,
                        "observation_id": observation_id,
                        "dataset": "Structured3D",
                        "scene_id": representative["scene_id"],
                        "target_class": target_class,
                        "visibility": visibility,
                        "targets": targets,
                        "instance_status_counts": statuses,
                    }
                )
        except Exception as exc:
            shutil.rmtree(output_root / "public" / "observations" / observation_id, ignore_errors=True)
            shutil.rmtree(output_root / "private" / "observations" / observation_id, ignore_errors=True)
            shutil.rmtree(output_root / "audit" / "observations" / observation_id, ignore_errors=True)
            observation_rejections.append(
                {
                    "dataset": "Structured3D",
                    "source_doorway_id": doorway_id,
                    "observation_id": observation_id,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
        if (index + 1) % 100 == 0:
            print(
                json.dumps(
                    {
                        "structured_groups_processed": index + 1,
                        "structured_observations_accepted": sum(
                            row["dataset"] == "Structured3D" for row in observations
                        ),
                    }
                ),
                flush=True,
            )

    matterport_records = _read_jsonl(matterport_root / "manifest.jsonl")
    mp_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in matterport_records:
        mp_groups[record["doorway_id"]].append(record)
    source_tasks = _read_jsonl(MATTERDOOR_TASKS)
    source_task_index = {
        (str(task["image_id"]), int(task["object_id"])): task for task in source_tasks
    }
    matterport_items = sorted(mp_groups.items())
    if max_matterport_groups is not None:
        matterport_items = matterport_items[:max_matterport_groups]
    for doorway_id, records in matterport_items:
        observation_id = _stable_id("mp3d", doorway_id)
        try:
            observation, occupancy, transform = _materialize_matterport_observation(
                records, observation_id, matterport_root, output_root
            )
            queries, rejected = _matterport_queries(
                observation, records, occupancy, transform, source_task_index
            )
            observations.append(observation)
            ground_truth.extend({"schema_version": 2, **query} for query in queries)
            query_rejections.extend(rejected)
        except Exception as exc:
            shutil.rmtree(output_root / "public" / "observations" / observation_id, ignore_errors=True)
            shutil.rmtree(output_root / "private" / "observations" / observation_id, ignore_errors=True)
            shutil.rmtree(output_root / "audit" / "observations" / observation_id, ignore_errors=True)
            observation_rejections.append(
                {
                    "dataset": "Matterport3D",
                    "source_doorway_id": doorway_id,
                    "observation_id": observation_id,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    used_observation_ids = {row["observation_id"] for row in ground_truth}
    orphaned_observations = [
        row for row in observations if row["observation_id"] not in used_observation_ids
    ]
    for observation in orphaned_observations:
        observation_id = observation["observation_id"]
        for namespace in ("public", "private", "audit"):
            shutil.rmtree(output_root / namespace / "observations" / observation_id)
        observation_rejections.append(
            {
                "dataset": observation["dataset"],
                "scene_id": observation["scene_id"],
                "observation_id": observation_id,
                "reason": "no eligible class query remains after same-class visibility audit",
            }
        )
    observations = [
        row for row in observations if row["observation_id"] in used_observation_ids
    ]
    observations.sort(key=lambda row: row["observation_id"])
    observation_by_id = {row["observation_id"]: row for row in observations}
    ground_truth.sort(key=lambda row: row["query_id"])
    public_queries = [
        _public_query(row, observation_by_id[row["observation_id"]], _scene_split(observation_by_id[row["observation_id"]]["split_group"]))
        for row in ground_truth
    ]
    primary_ids_list, primary_report = _choose_primary(ground_truth)
    primary_ids = set(primary_ids_list)

    _write_jsonl(output_root / "observations.jsonl", observations)
    _write_jsonl(output_root / "public" / "queries.jsonl", public_queries)
    _write_jsonl(output_root / "private" / "ground_truth.jsonl", ground_truth)
    _write_jsonl(output_root / "rejections" / "observations.jsonl", observation_rejections)
    _write_jsonl(output_root / "rejections" / "queries.jsonl", query_rejections)
    (output_root / "panels").mkdir(parents=True, exist_ok=True)
    (output_root / "panels" / "primary_cross_domain_query_ids.txt").write_text(
        "".join(f"{query_id}\n" for query_id in primary_ids_list)
    )
    (output_root / "panels" / "full_query_ids.txt").write_text(
        "".join(f"{row['query_id']}\n" for row in public_queries)
    )
    for split in ("dev", "test"):
        (output_root / "panels" / f"{split}_query_ids.txt").write_text(
            "".join(f"{row['query_id']}\n" for row in public_queries if row["split"] == split)
        )
    _write_json(output_root / "panels" / "primary_report.json", primary_report)

    summary = {
        "schema_version": 2,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "storage_contract": "independent_regular_files_no_source_links",
        "source_roots": {
            "cross_dataset_v1": str(source_root),
            "Matterport3D": str(matterport_root),
            "Structured3D": [str(root) for root in structured_roots],
        },
        "raw_structured_candidate_count": len(raw_s3d),
        "raw_structured_doorway_count": len(s3d_groups),
        "source_matterport_doorway_count": len(mp_groups),
        "processed_structured_doorway_count": len(structured_items),
        "processed_matterport_doorway_count": len(matterport_items),
        "observation_count": len(observations),
        "query_count": len(public_queries),
        "dataset_observation_counts": dict(sorted(Counter(row["dataset"] for row in observations).items())),
        "dataset_scene_counts": {
            dataset: len({row["scene_id"] for row in observations if row["dataset"] == dataset})
            for dataset in ("Matterport3D", "Structured3D")
        },
        "dataset_query_counts": dict(sorted(Counter(row["dataset"] for row in ground_truth).items())),
        "visibility_counts": dict(sorted(Counter(row["visibility"] for row in ground_truth).items())),
        "class_counts": dict(sorted(Counter(row["target_class"] for row in ground_truth).items())),
        "split_counts": dict(sorted(Counter(row["split"] for row in public_queries).items())),
        "observation_rejection_count": len(observation_rejections),
        "query_rejection_count": len(query_rejections),
        "observation_rejection_reason_counts": dict(
            sorted(Counter(row["reason"] for row in observation_rejections).items())
        ),
        "query_rejection_reason_counts": dict(
            sorted(Counter(row["reason"] for row in query_rejections).items())
        ),
        "primary_cross_domain_query_count": len(primary_ids),
        "sample_budget": 16,
    }
    _write_json(output_root / "summary.json", summary)
    _write_json(
        output_root / "evaluation_protocol.json",
        {
            "schema_version": 2,
            "evaluation_only": True,
            "method_visible": ["input_rgb", "crop_adjusted_intrinsics", "target_class"],
            "evaluator_private": ["depth", "semantic_or_occupancy", "visibility", "target_obbs", "room_geometry"],
            "prediction_frame": "opencv_camera_x_right_y_down_z_forward_metres",
            "maximum_ordered_supports": 16,
            "prediction_schema": {
                "format": "jsonl_one_record_per_query",
                "record": {
                    "query_id": "string",
                    "supports": [{"xyz_m": ["x", "y", "z"], "weight": "float"}],
                },
                "support_count": {"minimum": 1, "maximum": 16},
                "ordering": "descending_weight",
                "coordinates": "finite_metric_opencv_camera_xyz",
                "weights": "finite_non_negative_sum_to_one_within_1e-6",
                "duplicates": "invalid",
                "silent_weight_renormalization": False,
            },
            "sample_prefixes": [1, 4, 8, 16],
            "primary_metrics": ["Mass@1m", "localization_log_score", "top1_box_gap_distance_m"],
            "secondary_metrics": ["mOPR@0.25/0.5/1m", "bOPR@0.25/0.5/1m", "target_room_containment", "physical_violation_rate"],
            "actionability": "frozen_first_goal_consumer_over_evaluator_private_geometry",
            "missing_output_policy": "failure_in_denominator",
            "primary_panel": "panels/primary_cross_domain_query_ids.txt",
            "primary_aggregation": "equal_weight_macro_over_dataset_class_visibility_cells",
            "uncertainty": "paired_bootstrap_clustered_by_observation_then_scene_sensitivity",
        },
    )
    _write_cards(output_root, summary, primary_report)
    _make_audit_montages(output_root, observations)
    validation = _validate(
        output_root, observations, public_queries, ground_truth, primary_ids, primary_report
    )
    _write_json(output_root / "validation.json", validation)
    if validation["status"] != "pass":
        raise RuntimeError(f"benchmark validation failed with {validation['error_count']} errors")
    (output_root / "README.md").write_text(
        "# MatterDoor v2 consolidated benchmark\n\n"
        "Navigation is the motivation; this release tests whether a zero-shot generative 3D distribution "
        "is trustworthy and useful enough to be treated as a belief under unseen-scene and cross-source shift.\n\n"
        "The authoritative composition is in `summary.json`; the benchmark and dataset contracts are in "
        "`BENCHMARK_CARD.md` and `DATASET_CARD.md`. Method inputs are physically separated under `public/`; "
        "registered metric truth is under `private/`. Read `AGENTS.md` before modifying or evaluating the "
        "release. `validation.json` must report `pass`.\n"
    )
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build the complete consolidated MatterDoor v2 benchmark")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--matterport-root", type=Path, default=DEFAULT_MATTERPORT_ROOT)
    parser.add_argument("--structured-root", type=Path, action="append")
    parser.add_argument("--structured-inset-fraction", type=float, default=0.06)
    parser.add_argument("--target-side-margin-mm", type=float, default=350.0)
    parser.add_argument("--max-structured-groups", type=int)
    parser.add_argument("--max-matterport-groups", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            build_full_benchmark(
                output_root=args.output,
                source_root=args.source_root,
                matterport_root=args.matterport_root,
                structured_roots=args.structured_root,
                structured_inset_fraction=args.structured_inset_fraction,
                target_side_margin_mm=args.target_side_margin_mm,
                max_structured_groups=args.max_structured_groups,
                max_matterport_groups=args.max_matterport_groups,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
