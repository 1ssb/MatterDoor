# Release portability adaptation; see SOURCE_MANIFEST.json.
"""Recover MatterDoor tasks from the exhaustive pre-embodiment object pool."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .labels import MPCAT40_TO_MATTERDOOR, ROBOT_NODE_TO_MATTERDOOR


PROJECT_ROOT = Path(os.environ.get("MATTERDOOR_PROJECT_ROOT", str(Path(__file__).resolve().parents[3])))
PIPELINE_ROOT = PROJECT_ROOT / "pipeline"
DATA_ROOT = PIPELINE_ROOT / "benchmark" / "data"
TASK_ROOT = DATA_ROOT / "tasks"
UPSTREAM_EXHAUSTIVE = TASK_ROOT / "benchmark_suite_validated.jsonl"
LINEAGE_MANIFESTS = {
    "geometry_locked730": TASK_ROOT / "robotics_tasks_final.jsonl",
    "prompt375": TASK_ROOT / "robotics_tasks.jsonl",
    "clean370": TASK_ROOT / "robotics_tasks_matterdoor370_clean.jsonl",
    "accepted364": TASK_ROOT / "robotics_tasks_matterdoor370_clean_accepted364.jsonl",
    "gt_nonempty318": TASK_ROOT / "robotics_tasks_matterdoor370_final_gt_nonempty318.jsonl",
    "embodied_clean288": TASK_ROOT / "robotics_tasks_matterdoor370_final_gt_nonempty288_exclusions_applied.jsonl",
}
SUPPORT_MANIFEST = PIPELINE_ROOT / "shared" / "final_set_manifest.json"
ANNOTATIONS = DATA_ROOT / "annotations" / "crop_annotations.json"


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("MatterDoor recovery requires a Slurm allocation")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _task_ids(path: Path) -> set[str]:
    return {row["task_id"] for row in _read_jsonl(path)}


def _load_lineages() -> dict[str, set[str]]:
    lineages = {name: _task_ids(path) for name, path in LINEAGE_MANIFESTS.items()}
    support = json.loads(SUPPORT_MANIFEST.read_text())
    lineages["support173"] = {
        row["task_id"] for row in support["rows"] if row.get("status") == "ok"
    }
    return lineages


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("degenerate OBB axis")
    return vector / norm


def _obb_geometry(obj: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.asarray(obj["obb_center"], dtype=np.float64)
    size = np.asarray(obj["obb_size"], dtype=np.float64)
    axis1 = _unit(np.asarray(obj["obb_axis1"], dtype=np.float64))
    axis2 = _unit(np.asarray(obj["obb_axis2"], dtype=np.float64))
    axis3 = _unit(np.cross(axis1, axis2))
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


def _world_to_camera(transform: dict[str, Any], points: np.ndarray) -> np.ndarray:
    camera_to_world = np.asarray(transform["camera"]["T_camera_to_world"], dtype=np.float64)
    rotation = camera_to_world[:3, :3]
    translation = camera_to_world[:3, 3]
    return (rotation.T @ (points - translation).T).T


def _intersection_fraction(bbox: list[float], crop: list[int]) -> float:
    x0, y0, x1, y1 = map(float, bbox)
    cx0, cy0, cx1, cy1 = map(float, crop)
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area <= 0.0:
        return 0.0
    intersection = max(0.0, min(x1, cx1) - max(x0, cx0)) * max(
        0.0, min(y1, cy1) - max(y0, cy0)
    )
    return intersection / area


def _finite_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    parsed = float(value)
    return parsed if math.isfinite(parsed) else default


def _historical_tags(task: dict[str, Any], memberships: dict[str, bool]) -> list[str]:
    tags: list[str] = []
    if not memberships["geometry_locked730"]:
        observation = task.get("observation")
        segmentation_visible = task.get("seg_validation", {}).get("visible")
        if observation == "partially_in_crop" and segmentation_visible is True:
            tags.append("visible_partial_removed_by_occlusion_only_lock")
        elif observation == "on_image_outside_crop" and segmentation_visible is True:
            tags.append("full_image_visibility_irrelevant_to_input_crop")
        elif observation == "off_image":
            tags.append("outside_outpainting_canvas_but_metric_3d_target_valid")
    if _finite_float(task.get("extension_px")) > 512.0:
        tags.append("outpainting_context_window_only")
    if task.get("side") in {"top", "bottom"}:
        tags.append("outpainting_vertical_extension_unsupported")
    if not memberships["prompt375"] and not tags:
        tags.append("prompt_balancing_or_duplicate_filter")
    if memberships["prompt375"] and not memberships["clean370"]:
        tags.append("room_object_prior_policy")
    if memberships["clean370"] and not memberships["accepted364"]:
        tags.append("embodied_package_tail_failure")
    if memberships["accepted364"] and not memberships["gt_nonempty318"]:
        tags.append("empty_target_point_cloud_but_obb_available")
    if memberships["gt_nonempty318"] and not memberships["embodied_clean288"]:
        tags.append("planner_vlm_or_segmentation_exclusion")
    if memberships["embodied_clean288"] and not memberships["support173"]:
        tags.append("matterdoor1k_support_sampling_only")
    if memberships["support173"]:
        tags.append("existing_normalized_support_task")
    return tags


def _validate_task(
    task: dict[str, Any],
    annotations: dict[str, dict[str, Any]],
    house_cache: dict[str, dict[str, Any]],
    transform_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    errors: list[str] = []
    image_id = task["image_id"]
    building_id = task["building_id"]
    annotation = annotations.get(image_id)
    crop_path = DATA_ROOT / "crops" / f"{image_id}.png"
    full_path = DATA_ROOT / "images" / f"{image_id}.png"
    transform_path = DATA_ROOT / "transforms" / f"{image_id}.json"
    house_path = DATA_ROOT / "houses" / f"{building_id}.json"
    if annotation is None:
        errors.append("missing_manual_consensus_annotation")
    if not crop_path.is_file():
        errors.append("missing_manual_crop_rgb")
    if not full_path.is_file():
        errors.append("missing_full_rgb")
    if not transform_path.is_file():
        errors.append("missing_camera_transform")
    if not house_path.is_file():
        errors.append("missing_house_semantics")
    if errors:
        return {"errors": errors}

    transform = transform_cache.setdefault(image_id, json.loads(transform_path.read_text()))
    house = house_cache.setdefault(building_id, json.loads(house_path.read_text()))
    objects = {int(obj["id"]): obj for obj in house.get("objects", [])}
    obj = objects.get(int(task["object_id"]))
    if obj is None:
        return {"errors": ["target_object_missing_from_house"]}

    crop = [int(value) for value in task["crop_xyxy"]]
    if annotation["crop_xyxy"] != crop:
        errors.append("task_manual_crop_mismatch")
    if transform["crop_xyxy"] != crop:
        errors.append("task_camera_crop_mismatch")
    width, height = map(int, task["image_size"])
    if crop[0] < 0 or crop[1] < 0 or crop[2] > width or crop[3] > height:
        errors.append("crop_outside_image")
    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        errors.append("empty_crop")
    with Image.open(crop_path) as image:
        if image.size != (crop[2] - crop[0], crop[3] - crop[1]):
            errors.append("manual_crop_raster_size_mismatch")

    target_room = transform.get("target_room", {})
    camera_region = transform.get("camera_region", {})
    if int(target_room.get("id", -1)) != int(task["target_room_id"]):
        errors.append("target_room_transform_mismatch")
    if int(camera_region.get("id", -1)) != int(task["camera_region_id"]):
        errors.append("camera_room_transform_mismatch")
    if int(camera_region.get("id", -1)) == int(target_room.get("id", -1)):
        errors.append("camera_not_outside_target_room")
    if target_room.get("ray_intersected") is not True:
        errors.append("manual_crop_ray_does_not_hit_target_room")
    if int(obj.get("region_id", -1)) != int(task["target_room_id"]):
        errors.append("object_not_in_target_room")
    if obj.get("mpcat40_name") != task.get("mpcat40_name"):
        errors.append("object_semantic_mismatch")

    try:
        center_world, axes_world, corners_world = _obb_geometry(obj)
    except (KeyError, TypeError, ValueError) as exc:
        return {"errors": errors + [f"invalid_object_obb:{exc}"]}
    if np.max(np.abs(center_world - np.asarray(task["obb_center_world"], dtype=np.float64))) > 0.03:
        errors.append("object_center_mismatch")
    if np.max(np.abs(np.asarray(obj["obb_size"]) - np.asarray(task["obb_size"]))) > 0.03:
        errors.append("object_size_mismatch")
    center_camera = _world_to_camera(transform, center_world[None, :])[0]
    corners_camera = _world_to_camera(transform, corners_world)
    if not np.all(np.isfinite(center_camera)) or center_camera[2] <= 0.1:
        errors.append("object_not_in_front_of_camera")
    if abs(float(center_camera[2]) - float(task["object_depth_m"])) > 0.25:
        errors.append("object_depth_mismatch")

    observation = task.get("observation")
    bbox_raw = task.get("bbox2d")
    bbox = [float(value) for value in bbox_raw] if bbox_raw is not None else None
    visible_fraction = _intersection_fraction(bbox, crop) if bbox is not None else 0.0
    if observation == "fully_in_crop":
        errors.append("target_fully_inside_input_crop")
    elif observation == "partially_in_crop":
        if bbox is None or not 0.001 < visible_fraction < 0.999:
            errors.append("partial_visibility_geometry_failed")
    elif observation == "on_image_outside_crop":
        if bbox is None or visible_fraction > 0.001:
            errors.append("outside_crop_geometry_failed")
    elif observation == "off_image":
        if float(task.get("image_visible_fraction", 0.0)) >= 0.999:
            errors.append("off_image_geometry_failed")
    else:
        errors.append("unsupported_visibility_tier")
    refined = str(task.get("observation_refined", ""))
    segmentation = task.get("seg_validation", {})
    if observation == "partially_in_crop" and segmentation.get("visible") not in {True, False}:
        errors.append("partial_target_visibility_not_measured")
    if observation == "on_image_outside_crop" and not refined.startswith("on_image_outside_crop"):
        errors.append("outside_crop_visibility_label_invalid")

    room_min = np.asarray(target_room.get("bbox_min", [np.nan] * 3), dtype=np.float64)
    room_max = np.asarray(target_room.get("bbox_max", [np.nan] * 3), dtype=np.float64)
    if not np.all((center_world >= room_min - 0.05) & (center_world <= room_max + 0.05)):
        errors.append("obb_center_outside_target_room")
    corner_overlap = np.any(
        np.all((corners_world >= room_min - 0.05) & (corners_world <= room_max + 0.05), axis=1)
    )
    if not corner_overlap:
        errors.append("obb_does_not_overlap_target_room")

    official_group = MPCAT40_TO_MATTERDOOR.get(str(task.get("mpcat40_name", "")))
    robot_group = ROBOT_NODE_TO_MATTERDOOR.get(str(task.get("robot_node", "")))
    semantic_status = "strict"
    if official_group is None:
        semantic_status = "review"
    elif robot_group is None or official_group != robot_group:
        semantic_status = "mismatch"
        errors.append("official_semantic_robot_mapping_mismatch")

    return {
        "errors": errors,
        "semantic_status": semantic_status,
        "target_class": official_group or robot_group,
        "annotation": annotation,
        "transform": transform,
        "object": obj,
        "center_world": center_world,
        "center_camera": center_camera,
        "axes_world": axes_world,
        "corners_world": corners_world,
        "corners_camera": corners_camera,
        "visible_fraction_recomputed": visible_fraction,
        "crop_path": crop_path,
        "full_path": full_path,
        "transform_path": transform_path,
        "house_path": house_path,
    }


def _write_obb_ply(path: Path, corners: np.ndarray) -> None:
    edges = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
    with path.open("w") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write("element vertex 8\nproperty float x\nproperty float y\nproperty float z\n")
        stream.write("element edge 12\nproperty int vertex1\nproperty int vertex2\nend_header\n")
        for point in corners:
            stream.write(f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f}\n")
        for first, second in edges:
            stream.write(f"{first} {second}\n")


def _source_object_cloud(image_id: str, object_id: int) -> Path | None:
    objects_root = DATA_ROOT / "gt_package" / image_id / "objects"
    if not objects_root.is_dir():
        return None
    matches = sorted(objects_root.glob(f"{object_id:03d}_*.ply"))
    return matches[0] if matches else None


def _materialize(
    task: dict[str, Any],
    checked: dict[str, Any],
    memberships: dict[str, bool],
    historical_tags: list[str],
    task_root: Path,
) -> dict[str, Any]:
    task_root.mkdir(parents=True, exist_ok=False)
    package_id = f"mp3d_{task['task_id']}"
    files: dict[str, str] = {}
    for key, source, name in (
        ("input_rgb", checked["crop_path"], "input_rgb.png"),
        ("full_rgb_audit", checked["full_path"], "full_rgb.png"),
        ("camera", checked["transform_path"], "camera.json"),
        ("occupancy_semantics", checked["house_path"], "scene_occupancy_semantics.json"),
    ):
        _link_or_copy(source, task_root / name)
        files[key] = f"tasks/{package_id}/{name}"

    depth_path = DATA_ROOT / "gt_package" / task["image_id"] / "crop_depth.npy"
    if depth_path.is_file():
        _link_or_copy(depth_path, task_root / "input_depth.npy")
        files["input_depth"] = f"tasks/{package_id}/input_depth.npy"
    object_cloud = _source_object_cloud(task["image_id"], int(task["object_id"]))
    if object_cloud is not None and object_cloud.stat().st_size > 100:
        _link_or_copy(object_cloud, task_root / "target_points.ply")
        files["target_points"] = f"tasks/{package_id}/target_points.ply"

    obb = {
        "frame": "matterport_world",
        "center": checked["center_world"].tolist(),
        "size_half_extents": [float(value) for value in checked["object"]["obb_size"]],
        "axes": checked["axes_world"].tolist(),
        "corners": checked["corners_world"].tolist(),
        "source": "Matterport house object OBB",
    }
    (task_root / "target_obb.json").write_text(json.dumps(obb, indent=2, sort_keys=True) + "\n")
    _write_obb_ply(task_root / "target_obb.ply", checked["corners_world"])
    (task_root / "source_task.json").write_text(json.dumps(task, indent=2, sort_keys=True) + "\n")
    (task_root / "manual_crop_annotation.json").write_text(
        json.dumps(checked["annotation"], indent=2, sort_keys=True) + "\n"
    )
    files.update(
        {
            "target_obb": f"tasks/{package_id}/target_obb.json",
            "target_obb_ply": f"tasks/{package_id}/target_obb.ply",
            "source_task": f"tasks/{package_id}/source_task.json",
            "manual_crop_annotation": f"tasks/{package_id}/manual_crop_annotation.json",
        }
    )
    transform = checked["transform"]
    crop = [int(value) for value in task["crop_xyxy"]]
    record = {
        "schema_version": 1,
        "task_id": package_id,
        "legacy_task_id": task["task_id"],
        "dataset": "Matterport3D",
        "source_split": "manual_consensus_exhaustive_target_room_enumeration",
        "evidence_tier": "room_verified",
        "scene_id": task["building_id"],
        "doorway_id": f"Matterport3D:{task['image_id']}",
        "source_room_id": int(task["camera_region_id"]),
        "source_room_type": task.get("camera_room_type"),
        "target_room_id": int(task["target_room_id"]),
        "target_room_type": task.get("target_room_type"),
        "target_class": checked["target_class"],
        "source_semantic_name": task["mpcat40_name"],
        "source_raw_label": task.get("raw_label"),
        "robot_node": task.get("robot_node"),
        "object_id": int(task["object_id"]),
        "object_centroid_camera_m": checked["center_camera"].tolist(),
        "object_centroid_world_m": checked["center_world"].tolist(),
        "object_distance_m": float(np.linalg.norm(checked["center_camera"])),
        "object_camera_depth_m": float(checked["center_camera"][2]),
        "object_bbox_px_full": (
            [float(value) for value in task["bbox2d"]] if task.get("bbox2d") is not None else None
        ),
        "visibility": (
            "partially_visible"
            if task["observation"] == "partially_in_crop"
            and task.get("seg_validation", {}).get("visible") is True
            else "unobserved"
        ),
        "projection_regime": task["observation"],
        "source_visibility_label": task.get("observation_refined"),
        "crop_visible_fraction": float(checked["visible_fraction_recomputed"]),
        "camera_intrinsics": transform["camera"]["K"],
        "camera_to_world": transform["camera"]["T_camera_to_world"],
        "image_width": int(task["image_size"][0]),
        "image_height": int(task["image_size"][1]),
        "crop_box_px": crop,
        "manual_crop_consensus": True,
        "lineage_membership": memberships,
        "historical_filter_tags": historical_tags,
        "source_manifest": str(UPSTREAM_EXHAUSTIVE),
        "package_files": files,
        "evidence_contract": {
            "three_annotator_doorway_consensus": True,
            "camera_outside_target_room": True,
            "crop_center_ray_hits_target_room": True,
            "target_in_target_room": True,
            "target_has_released_3d_obb": True,
            "target_distance_from_calibrated_camera": True,
            "target_visibility_geometry_verified": True,
            "target_input_partial_or_absent_verified": True,
            "official_mpcat40_semantic_supported": True,
            "metric_obstacle_occupancy_released": True,
            "semantic_spatial_distribution_released": True,
            "valid_without_exact_floor_or_navmesh": True,
        },
    }
    (task_root / "task.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def _audit_card(row: dict[str, Any], width: int = 480, height: int = 280) -> Image.Image:
    task = row["source_task"]
    full_path = DATA_ROOT / "images" / f"{task['image_id']}.png"
    crop_path = DATA_ROOT / "crops" / f"{task['image_id']}.png"
    canvas = Image.new("RGB", (width, height), (20, 20, 20))
    if full_path.is_file():
        full = Image.open(full_path).convert("RGB")
        draw = ImageDraw.Draw(full)
        draw.rectangle(task["crop_xyxy"], outline=(0, 255, 80), width=5)
        if task.get("bbox2d") is not None:
            draw.rectangle(task["bbox2d"], outline=(255, 80, 30), width=5)
        full.thumbnail((320, 235))
        canvas.paste(full, (0, 0))
    if crop_path.is_file():
        crop = Image.open(crop_path).convert("RGB")
        crop.thumbnail((155, 235))
        canvas.paste(crop, (325 + (155 - crop.width) // 2, 0))
    label = (
        f"{row['decision']} | {task['robot_node']} ({task['mpcat40_name']}) | "
        f"{task['observation']} | {task['object_depth_m']:.1f}m"
    )
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 235, width, height), fill=(0, 0, 0))
    draw.text((5, 242), label[:78], fill=(255, 255, 255), font=ImageFont.load_default())
    draw.text((5, 258), task["task_id"][:78], fill=(220, 220, 220), font=ImageFont.load_default())
    return canvas


def _write_montages(rows: list[dict[str, Any]], audit_root: Path, prefix: str) -> None:
    page_size = 16
    for start in range(0, len(rows), page_size):
        page = rows[start : start + page_size]
        canvas = Image.new("RGB", (4 * 480, 4 * 280), (25, 25, 25))
        for index, row in enumerate(page):
            canvas.paste(_audit_card(row), ((index % 4) * 480, (index // 4) * 280))
        canvas.save(audit_root / f"{prefix}_{start // page_size:02d}.jpg", quality=90)


def recover(output_root: Path) -> dict[str, Any]:
    _require_slurm()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    tasks_root = output_root / "tasks"
    tasks_root.mkdir()
    annotations = {row["image_id"]: row for row in json.loads(ANNOTATIONS.read_text())}
    lineages = _load_lineages()
    source_tasks = _read_jsonl(UPSTREAM_EXHAUSTIVE)
    house_cache: dict[str, dict[str, Any]] = {}
    transform_cache: dict[str, dict[str, Any]] = {}
    triage: list[dict[str, Any]] = []
    checked_by_id: dict[str, dict[str, Any]] = {}

    for task in source_tasks:
        task_id = task["task_id"]
        memberships = {name: task_id in ids for name, ids in lineages.items()}
        checked = _validate_task(task, annotations, house_cache, transform_cache)
        checked_by_id[task_id] = checked
        decision = "accepted"
        reasons = list(checked.get("errors", []))
        if reasons:
            decision = "rejected"
        elif checked.get("semantic_status") != "strict":
            decision = "semantic_review"
            reasons.append("official_mpcat40_not_in_strict_target_taxonomy")
        triage.append(
            {
                "task_id": task_id,
                "image_id": task["image_id"],
                "object_id": int(task["object_id"]),
                "decision": decision,
                "reasons": reasons,
                "target_class": checked.get("target_class"),
                "mpcat40_name": task.get("mpcat40_name"),
                "robot_node": task.get("robot_node"),
                "raw_label": task.get("raw_label"),
                "visibility": task.get("observation"),
                "memberships": memberships,
                "historical_filter_tags": _historical_tags(task, memberships),
                "source_task": task,
            }
        )

    accepted_by_identity: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in triage:
        if row["decision"] == "accepted":
            accepted_by_identity[(row["image_id"], row["object_id"])].append(row)
    for duplicate_rows in accepted_by_identity.values():
        if len(duplicate_rows) <= 1:
            continue
        duplicate_rows.sort(
            key=lambda row: (
                not row["memberships"]["accepted364"],
                not row["memberships"]["clean370"],
                _finite_float(row["source_task"].get("extension_px")),
                row["task_id"],
            )
        )
        for row in duplicate_rows[1:]:
            row["decision"] = "rejected"
            row["reasons"].append("duplicate_same_manual_crop_and_object")

    records: list[dict[str, Any]] = []
    for row in triage:
        if row["decision"] != "accepted":
            continue
        package_id = f"mp3d_{row['task_id']}"
        records.append(
            _materialize(
                row["source_task"],
                checked_by_id[row["task_id"]],
                row["memberships"],
                row["historical_filter_tags"],
                tasks_root / package_id,
            )
        )

    with (output_root / "manifest.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    with (output_root / "triage.jsonl").open("w") as stream:
        for row in triage:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_root / "decision_ledger.csv").open("w", newline="") as stream:
        fieldnames = [
            "task_id", "image_id", "object_id", "decision", "target_class", "mpcat40_name",
            "robot_node", "raw_label", "visibility", "reasons", "historical_filter_tags",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in triage:
            writer.writerow(
                {
                    key: "|".join(row[key]) if isinstance(row.get(key), list) else row.get(key)
                    for key in fieldnames
                }
            )

    decision_counts = Counter(row["decision"] for row in triage)
    class_counts = Counter(record["target_class"] for record in records)
    visibility_counts = Counter(record["visibility"] for record in records)
    historical_counts = Counter(
        tag for row in triage if row["decision"] == "accepted" for tag in row["historical_filter_tags"]
    )
    lineage_recovered = {
        name: sum(row["decision"] == "accepted" and row["memberships"][name] for row in triage)
        for name in lineages
    }
    summary = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "source_enumerated_task_count": len(source_tasks),
        "accepted_task_count": len(records),
        "decision_counts": dict(sorted(decision_counts.items())),
        "unique_doorway_count": len({record["doorway_id"] for record in records}),
        "unique_scene_count": len({record["scene_id"] for record in records}),
        "class_counts": dict(sorted(class_counts.items())),
        "visibility_counts": dict(sorted(visibility_counts.items())),
        "accepted_historical_filter_tag_counts": dict(sorted(historical_counts.items())),
        "accepted_lineage_membership_counts": dict(sorted(lineage_recovered.items())),
        "source_manifest": str(UPSTREAM_EXHAUSTIVE),
        "manual_crop_annotation_source": str(ANNOTATIONS),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    audit_root = output_root / "audit"
    audit_root.mkdir()
    accepted_rows = [row for row in triage if row["decision"] == "accepted"]
    accepted_rows.sort(key=lambda row: (row["target_class"], row["visibility"], row["task_id"]))
    review_rows = [row for row in triage if row["decision"] != "accepted"]
    review_rows.sort(key=lambda row: (row["decision"], row["mpcat40_name"], row["task_id"]))
    _write_montages(accepted_rows, audit_root, "accepted")
    _write_montages(review_rows, audit_root, "review")
    (output_root / "README.md").write_text(
        "# Recovered MatterDoor computer-vision pool\n\n"
        f"This package recovers {len(records):,} tasks from the {len(source_tasks):,}-object exhaustive target-room enumeration over "
        "the original human doorway crops. "
        "Every retained task uses a three-annotator consensus doorway crop, a calibrated Matterport camera, an "
        "explicit different target room hit by the crop-centre ray, a target object assigned to that room, an official "
        "Matterport semantic category, a released 3D OBB, and a measured partially visible or absent-from-input target. "
        "The compact scene package also supplies metric room bounds and semantic object OBBs as a distributional "
        "occupancy representation: it distinguishes free room volume from walls and occupied object volumes without "
        "requiring a particular robot floor polygon or navmesh.\n\n"
        "Outpainting context limits, vertical canvas-extension support, class downsampling, room-object priors, empty "
        "mesh-cut target clouds, planner-floor failures, VLM priors, and support-set sampling are recorded as historical "
        "tags but are not CV validity gates. Ambiguous official semantic leaves and exact duplicate crop-object records "
        "remain outside the released manifest and are listed in `triage.jsonl` and `decision_ledger.csv`.\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(recover(args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
