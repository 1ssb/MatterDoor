# Release portability adaptation; see SOURCE_MANIFEST.json.
"""Structured3D adapter for auditable doorway-view task mining."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import (
    PerspectiveCamera,
    clipped_bbox,
    normalize,
    obb_corners,
    order_floor_boundary,
    point_in_polygon,
    point_polygon_boundary_distance,
    polygon_centroid,
)
from .labels import DOOR_LABEL_ID, NYU40, NYU40_TO_MATTERDOOR


CVML_ROOT = Path(os.environ.get("MATTERDOOR_SOURCE_ROOT", "data/source"))
STRUCTURED3D_ROOT = CVML_ROOT / "Structured3D"
ANNOTATION_ROOT = STRUCTURED3D_ROOT / "Structured3D_annotation_3d" / "Structured3D"
BBOX_ROOT = STRUCTURED3D_ROOT / "Structured3D_bbox" / "Structured3D"
PERSPECTIVE_GLOB = "Structured3D_perspective_full_*/Structured3D"
ROOM_TYPES = {
    "living room",
    "bedroom",
    "kitchen",
    "bathroom",
    "dining room",
    "study",
    "corridor",
    "balcony",
    "storage",
    "entrance",
    "laundry",
    "office",
}


@dataclass(frozen=True)
class MiningConfig:
    scene_start: int = 0
    max_scenes: int = 3000
    target_count: int = 3000
    candidate_limit: int = 25000
    crop_size: int = 720
    max_per_scene: int = 5
    max_per_class: int = 500
    min_door_alignment: float = 0.55
    min_target_alignment: float = 0.40
    min_door_width_px: int = 28
    min_door_height_px: int = 100
    min_depth_beyond_fraction: float = 0.10
    depth_behind_margin_mm: float = 350.0
    min_object_distance_m: float = 1.0
    max_object_distance_m: float = 10.0
    min_partial_pixels: int = 30
    max_partial_visible_fraction: float = 0.45
    max_hidden_pixels: int = 5
    max_reveal_px: int = 500
    seed: int = 20261124
    task_prefix: str = "s3d_door"


@dataclass
class Room:
    room_id: int
    room_type: str
    polygon_xy_mm: np.ndarray
    boundary_method: str

    @property
    def center_xy_mm(self) -> np.ndarray:
        return polygon_centroid(self.polygon_xy_mm)


@dataclass
class Door:
    door_id: int
    points_mm: np.ndarray
    adjacent_room_ids: tuple[int, ...]

    @property
    def center_mm(self) -> np.ndarray:
        return self.points_mm.mean(axis=0)


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("mining and packaging must run inside a Slurm allocation")


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _scene_number(scene_id: str) -> int:
    return int(scene_id.rsplit("_", 1)[1])


def iter_training_scenes(start: int, limit: int) -> Iterable[Path]:
    """Yield only the official training-number range; val/test are untouched."""
    eligible_index = 0
    emitted = 0
    for split_root in sorted(STRUCTURED3D_ROOT.glob(PERSPECTIVE_GLOB)):
        with os.scandir(split_root) as entries:
            names = sorted(
                entry.name
                for entry in entries
                if entry.is_dir(follow_symlinks=False) and entry.name.startswith("scene_")
            )
        for name in names:
            if _scene_number(name) >= 3000:
                continue
            if eligible_index < start:
                eligible_index += 1
                continue
            yield split_root / name
            eligible_index += 1
            emitted += 1
            if emitted >= limit:
                return


def _incidence_edges(annotation: dict, plane_id: int) -> list[tuple[int, int]]:
    planes = annotation["planes"]
    plane_index = next(index for index, plane in enumerate(planes) if int(plane["ID"]) == plane_id)
    plane_line = np.asarray(annotation["planeLineMatrix"])
    line_junction = np.asarray(annotation["lineJunctionMatrix"])
    line_indices = np.flatnonzero(plane_line[plane_index] != 0)
    edges: list[tuple[int, int]] = []
    for line_index in line_indices:
        endpoints = np.flatnonzero(line_junction[line_index] != 0)
        if len(endpoints) == 2:
            edges.append((int(endpoints[0]), int(endpoints[1])))
    return edges


def parse_rooms_and_doors(annotation: dict) -> tuple[dict[int, Room], list[Door]]:
    planes_by_id = {int(plane["ID"]): plane for plane in annotation["planes"]}
    junctions = {
        int(junction["ID"]): np.asarray(junction["coordinate"], dtype=np.float64)
        for junction in annotation["junctions"]
    }
    junction_xy = {junction_id: coordinate[:2] for junction_id, coordinate in junctions.items()}

    rooms: dict[int, Room] = {}
    door_semantics: list[dict] = []
    for semantic in annotation["semantics"]:
        semantic_type = str(semantic["type"]).lower()
        if semantic_type == "door":
            door_semantics.append(semantic)
            continue
        floor_ids = [
            int(plane_id)
            for plane_id in semantic.get("planeID", [])
            if str(planes_by_id[int(plane_id)]["type"]).lower() == "floor"
        ]
        if not floor_ids or semantic_type not in ROOM_TYPES:
            continue
        floor_id = floor_ids[0]
        try:
            polygon, method = order_floor_boundary(_incidence_edges(annotation, floor_id), junction_xy)
        except ValueError:
            continue
        if len(polygon) >= 3:
            room_id = int(semantic["ID"])
            rooms[room_id] = Room(room_id, semantic_type, polygon, method)

    doors: list[Door] = []
    for semantic in door_semantics:
        vertex_ids: set[int] = set()
        for plane_id in semantic.get("planeID", []):
            for left, right in _incidence_edges(annotation, int(plane_id)):
                vertex_ids.update((left, right))
        if len(vertex_ids) < 4:
            continue
        points = np.asarray([junctions[junction_id] for junction_id in sorted(vertex_ids)])
        center_xy = points[:, :2].mean(axis=0)
        distances = sorted(
            (point_polygon_boundary_distance(center_xy, room.polygon_xy_mm), room_id)
            for room_id, room in rooms.items()
        )
        adjacent = tuple(room_id for distance, room_id in distances[:2] if distance <= 900.0)
        if len(adjacent) >= 2:
            doors.append(Door(int(semantic["ID"]), points, adjacent))
    return rooms, doors


def assign_boxes_to_rooms(boxes: list[dict], rooms: dict[int, Room]) -> dict[int, list[dict]]:
    assignments: dict[int, list[dict]] = defaultdict(list)
    for box in boxes:
        center_xy = np.asarray(box["centroid"], dtype=np.float64)[:2]
        containing = [room_id for room_id, room in rooms.items() if point_in_polygon(center_xy, room.polygon_xy_mm)]
        if containing:
            best = min(
                containing,
                key=lambda room_id: float(np.linalg.norm(center_xy - rooms[room_id].center_xy_mm)),
            )
            assignments[best].append(box)
            continue
        distances = sorted(
            (point_polygon_boundary_distance(center_xy, room.polygon_xy_mm), room_id)
            for room_id, room in rooms.items()
        )
        if distances and distances[0][0] <= 300.0:
            assignments[distances[0][1]].append(box)
    return assignments


def _frame_paths(scene_dir: Path) -> list[Path]:
    return sorted(scene_dir.glob("2D_rendering/*/perspective/full/*"))


def _paired_instance_path(scene_dir: Path, frame_dir: Path) -> Path:
    return BBOX_ROOT / scene_dir.name / frame_dir.relative_to(scene_dir) / "instance.png"


def _source_room_id(scene_dir: Path, frame_dir: Path) -> int:
    return int(frame_dir.relative_to(scene_dir).parts[1])


def _door_frame_evidence(
    door: Door,
    source_room: Room,
    target_room: Room,
    camera: PerspectiveCamera,
    semantic: np.ndarray,
    depth_mm: np.ndarray,
    config: MiningConfig,
) -> dict[str, Any] | None:
    direction_to_door = normalize(door.center_mm - camera.eye_mm)
    door_alignment = float(camera.forward @ direction_to_door)
    if door_alignment < config.min_door_alignment:
        return None
    target_point = np.array([*target_room.center_xy_mm, camera.eye_mm[2]], dtype=np.float64)
    target_alignment = float(camera.forward @ normalize(target_point - camera.eye_mm))
    if target_alignment < config.min_target_alignment:
        return None

    projected, depths = camera.project(door.points_mm)
    valid = depths > 100.0
    if int(valid.sum()) < 4:
        return None
    door_bbox = clipped_bbox(projected[valid], camera.width, camera.height)
    if door_bbox is None:
        return None
    x0, y0, x1, y1 = door_bbox
    if x1 - x0 < config.min_door_width_px or y1 - y0 < config.min_door_height_px:
        return None
    if not (0 <= (x0 + x1) / 2 < camera.width and 0 <= (y0 + y1) / 2 < camera.height):
        return None

    pad_x = max(3, int(0.08 * (x1 - x0)))
    pad_y = max(3, int(0.08 * (y1 - y0)))
    ax0, ax1 = min(x1, x0 + pad_x), max(x0, x1 - pad_x)
    ay0, ay1 = min(y1, y0 + pad_y), max(y0, y1 - pad_y)
    aperture_depth = depth_mm[ay0:ay1, ax0:ax1]
    door_depth_mm = float(np.median(depths[valid]))
    valid_depth = aperture_depth > 0
    beyond = valid_depth & (aperture_depth.astype(np.float64) > door_depth_mm + config.depth_behind_margin_mm)
    beyond_fraction = float(beyond.sum() / max(1, valid_depth.sum()))
    door_pixels = int((semantic[y0:y1, x0:x1] == DOOR_LABEL_ID).sum())
    if beyond_fraction < config.min_depth_beyond_fraction:
        return None
    if door_pixels < 20 and beyond_fraction < 0.25:
        return None

    crop_width = min(config.crop_size, camera.width)
    door_center_x = int(round((x0 + x1) / 2.0))
    crop_x0 = max(0, min(camera.width - crop_width, door_center_x - crop_width // 2))
    crop_x1 = crop_x0 + crop_width
    if x0 < crop_x0 + 8 or x1 > crop_x1 - 8:
        return None

    return {
        "door_id": door.door_id,
        "source_room_id": source_room.room_id,
        "target_room_id": target_room.room_id,
        "door_bbox_px": [x0, y0, x1, y1],
        "crop_box_px": [crop_x0, 0, crop_x1, camera.height],
        "door_center_mm": door.center_mm.tolist(),
        "door_points_mm": door.points_mm.tolist(),
        "door_distance_m": float(np.linalg.norm(door.center_mm - camera.eye_mm) / 1000.0),
        "door_alignment": door_alignment,
        "target_room_alignment": target_alignment,
        "door_semantic_pixels": door_pixels,
        "depth_beyond_fraction": beyond_fraction,
    }


def _projected_box(camera: PerspectiveCamera, box: dict) -> tuple[list[float], float] | None:
    points, depths = camera.project(obb_corners(box))
    valid = depths > 100.0
    if int(valid.sum()) < 4:
        return None
    valid_points = points[valid]
    x0, y0 = valid_points.min(axis=0)
    x1, y1 = valid_points.max(axis=0)
    return [float(x0), float(y0), float(x1), float(y1)], float(np.median(depths[valid]) / 1000.0)


def _rectangle_intersection_area(left: list[float], right: list[float]) -> float:
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _target_candidate(
    frame: dict[str, Any],
    camera: PerspectiveCamera,
    box: dict,
    class_id: int,
    class_confidence: float,
    instance: np.ndarray,
    max_visible_pixels: int,
    witness_frame: str,
    config: MiningConfig,
) -> dict[str, Any] | None:
    projection = _projected_box(camera, box)
    if projection is None:
        return None
    bbox, object_depth_m = projection
    center = np.asarray(box["centroid"], dtype=np.float64)
    distance_m = float(np.linalg.norm(center - camera.eye_mm) / 1000.0)
    if not config.min_object_distance_m <= distance_m <= config.max_object_distance_m:
        return None
    if object_depth_m * 1000.0 <= frame["door_distance_m"] * 1000.0 + 200.0:
        return None

    crop = [float(value) for value in frame["crop_box_px"]]
    full = [0.0, 0.0, float(camera.width), float(camera.height)]
    projected_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    raw_intersection = _rectangle_intersection_area(bbox, full)
    if raw_intersection < 25.0:
        return None
    crop_intersection = _rectangle_intersection_area(bbox, crop)
    overlap_fraction = crop_intersection / projected_area

    crop_x0, crop_y0, crop_x1, crop_y1 = (int(value) for value in frame["crop_box_px"])
    object_id = int(box["ID"])
    visible_pixels = int((instance[crop_y0:crop_y1, crop_x0:crop_x1] == object_id).sum())
    visible_fraction = float(visible_pixels / max(1.0, crop_intersection)) if crop_intersection > 0 else 0.0
    relative_visibility = float(visible_pixels / max(1, max_visible_pixels))

    left_extension = max(0.0, crop[0] - bbox[2])
    right_extension = max(0.0, bbox[0] - crop[2])
    if bbox[2] <= crop[0]:
        side, reveal_px = "left", left_extension
    elif bbox[0] >= crop[2]:
        side, reveal_px = "right", right_extension
    else:
        side = "left" if (bbox[0] + bbox[2]) / 2.0 < (crop[0] + crop[2]) / 2.0 else "right"
        reveal_px = 0.0

    if visible_pixels >= config.min_partial_pixels and (
        visible_fraction <= config.max_partial_visible_fraction
        or overlap_fraction <= 0.85
        or relative_visibility <= 0.70
    ):
        visibility = "partially_visible"
    elif visible_pixels <= config.max_hidden_pixels and reveal_px <= config.max_reveal_px:
        visibility = "unobserved"
    else:
        return None

    score = (
        2.0 * frame["door_alignment"]
        + frame["target_room_alignment"]
        + min(1.0, 2.0 * frame["depth_beyond_fraction"])
        + min(1.0, class_confidence)
        + (0.4 if visibility == "partially_visible" else 0.2)
        - min(0.5, reveal_px / 1000.0)
    )
    return {
        **frame,
        "object_id": object_id,
        "target_class": NYU40_TO_MATTERDOOR[class_id],
        "source_semantic_id": class_id,
        "source_semantic_name": NYU40[class_id],
        "class_confidence": class_confidence,
        "object_bbox_3d": box,
        "object_centroid_mm": box["centroid"],
        "object_distance_m": distance_m,
        "object_camera_depth_m": object_depth_m,
        "object_bbox_px_full": bbox,
        "object_visible_pixels_in_crop": visible_pixels,
        "object_projected_crop_overlap_fraction": overlap_fraction,
        "object_visible_fraction_of_projected_crop": visible_fraction,
        "object_relative_visibility": relative_visibility,
        "visibility": visibility,
        "reveal_side": side,
        "reveal_px": reveal_px,
        "witness_frame_dir": witness_frame,
        "score": score,
    }


def mine_scene(scene_dir: Path, config: MiningConfig) -> tuple[list[dict[str, Any]], dict[str, int]]:
    scene_id = scene_dir.name
    annotation_path = ANNOTATION_ROOT / scene_id / "annotation_3d.json"
    bbox_path = BBOX_ROOT / scene_id / "bbox_3d.json"
    if not annotation_path.is_file() or not bbox_path.is_file():
        return [], {"missing_scene_assets": 1}

    annotation = _json(annotation_path)
    boxes = _json(bbox_path)
    rooms, doors = parse_rooms_and_doors(annotation)
    if len(rooms) < 2 or not doors:
        return [], {"no_room_pair_or_door": 1}
    boxes_by_room = assign_boxes_to_rooms(boxes, rooms)
    boxes_by_id = {int(box["ID"]): box for box in boxes}

    class_counts: dict[int, Counter[int]] = defaultdict(Counter)
    max_pixels: Counter[int] = Counter()
    witness: dict[int, str] = {}
    frame_records: list[dict[str, Any]] = []
    diagnostics: Counter[str] = Counter()

    for frame_dir in _frame_paths(scene_dir):
        rgb_path = frame_dir / "rgb_rawlight.png"
        semantic_path = frame_dir / "semantic.png"
        depth_path = frame_dir / "depth.png"
        instance_path = _paired_instance_path(scene_dir, frame_dir)
        pose_path = frame_dir / "camera_pose.txt"
        if not all(path.is_file() for path in (rgb_path, semantic_path, depth_path, instance_path, pose_path)):
            diagnostics["missing_frame_assets"] += 1
            continue
        source_room_id = _source_room_id(scene_dir, frame_dir)
        if source_room_id not in rooms:
            diagnostics["unmapped_source_room"] += 1
            continue

        semantic = np.asarray(Image.open(semantic_path))
        instance = np.asarray(Image.open(instance_path))
        depth = np.asarray(Image.open(depth_path))
        height, width = semantic.shape
        camera = PerspectiveCamera.from_pose((float(value) for value in pose_path.read_text().split()), width, height)

        target_mask = np.isin(semantic, list(NYU40_TO_MATTERDOOR)) & (instance != 65535)
        if target_mask.any():
            composites, counts = np.unique(instance[target_mask].astype(np.int64) * 64 + semantic[target_mask], return_counts=True)
            frame_object_counts: Counter[int] = Counter()
            for composite, count in zip(composites.tolist(), counts.tolist()):
                object_id, class_id = divmod(int(composite), 64)
                if object_id not in boxes_by_id:
                    continue
                class_counts[object_id][class_id] += int(count)
                frame_object_counts[object_id] += int(count)
            for object_id, count in frame_object_counts.items():
                if count > max_pixels[object_id]:
                    max_pixels[object_id] = count
                    witness[object_id] = str(frame_dir)

        source_room = rooms[source_room_id]
        for door in doors:
            if source_room_id not in door.adjacent_room_ids:
                continue
            for target_room_id in door.adjacent_room_ids:
                if target_room_id == source_room_id or target_room_id not in rooms:
                    continue
                evidence = _door_frame_evidence(
                    door, source_room, rooms[target_room_id], camera, semantic, depth, config
                )
                if evidence is None:
                    continue
                frame_records.append(
                    {
                        **evidence,
                        "dataset": "Structured3D",
                        "source_split": "train",
                        "scene_id": scene_id,
                        "source_room_type": source_room.room_type,
                        "target_room_type": rooms[target_room_id].room_type,
                        "frame_id": frame_dir.name,
                        "frame_dir": str(frame_dir),
                        "rgb_path": str(rgb_path),
                        "depth_path": str(depth_path),
                        "semantic_path": str(semantic_path),
                        "instance_path": str(instance_path),
                        "camera_pose_values": [float(value) for value in pose_path.read_text().split()],
                        "image_width": width,
                        "image_height": height,
                        "camera_eye_mm": camera.eye_mm.tolist(),
                        "camera_forward": camera.forward.tolist(),
                        "camera_up": camera.up.tolist(),
                        "camera_intrinsics": camera.intrinsics.tolist(),
                    }
                )

    object_classes: dict[int, tuple[int, float]] = {}
    for object_id, counts in class_counts.items():
        class_id, count = counts.most_common(1)[0]
        total = sum(counts.values())
        if count >= 100 and class_id in NYU40_TO_MATTERDOOR:
            object_classes[object_id] = (class_id, float(count / total))

    candidates: list[dict[str, Any]] = []
    for frame in frame_records:
        instance = np.asarray(Image.open(frame["instance_path"]))
        camera = PerspectiveCamera.from_pose(
            frame["camera_pose_values"], frame["image_width"], frame["image_height"]
        )
        for box in boxes_by_room.get(frame["target_room_id"], []):
            object_id = int(box["ID"])
            if object_id not in object_classes or object_id not in witness:
                continue
            class_id, confidence = object_classes[object_id]
            candidate = _target_candidate(
                frame,
                camera,
                box,
                class_id,
                confidence,
                instance,
                max_pixels[object_id],
                witness[object_id],
                config,
            )
            if candidate is not None:
                candidates.append(candidate)
    diagnostics["door_frame_records"] += len(frame_records)
    diagnostics["valid_targets"] += len(candidates)
    return candidates, dict(diagnostics)


def _balanced_select(candidates: list[dict[str, Any]], config: MiningConfig) -> list[dict[str, Any]]:
    candidates = sorted(
        candidates,
        key=lambda item: (-float(item["score"]), item["scene_id"], item["frame_id"], item["object_id"]),
    )
    selected: list[dict[str, Any]] = []
    scene_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    identities: set[tuple] = set()
    for relax_class_cap in (False, True):
        for candidate in candidates:
            identity = (
                candidate["scene_id"],
                candidate["source_room_id"],
                candidate["frame_id"],
                candidate["object_id"],
            )
            if identity in identities:
                continue
            if scene_counts[candidate["scene_id"]] >= config.max_per_scene:
                continue
            if not relax_class_cap and class_counts[candidate["target_class"]] >= config.max_per_class:
                continue
            selected.append(candidate)
            identities.add(identity)
            scene_counts[candidate["scene_id"]] += 1
            class_counts[candidate["target_class"]] += 1
            if len(selected) >= config.target_count:
                return selected
    return selected


def _save_mask(path: Path, instance_path: Path, object_id: int, crop_box: list[int] | None = None) -> None:
    instance = np.asarray(Image.open(instance_path))
    mask = np.where(instance == object_id, 255, 0).astype(np.uint8)
    image = Image.fromarray(mask, mode="L")
    if crop_box is not None:
        image = image.crop(tuple(crop_box))
    image.save(path)


def _materialize_task(candidate: dict[str, Any], task_dir: Path, task_id: str) -> dict[str, Any]:
    task_dir.mkdir(parents=True, exist_ok=False)
    crop_box = [int(value) for value in candidate["crop_box_px"]]
    rgb = Image.open(candidate["rgb_path"]).convert("RGB")
    depth = Image.open(candidate["depth_path"])
    semantic = Image.open(candidate["semantic_path"])
    instance = Image.open(candidate["instance_path"])
    rgb.crop(tuple(crop_box)).save(task_dir / "input_rgb.png")
    depth.crop(tuple(crop_box)).save(task_dir / "input_depth_mm.png")
    semantic.crop(tuple(crop_box)).save(task_dir / "input_semantic.png")
    instance.crop(tuple(crop_box)).save(task_dir / "input_instance.png")
    _save_mask(task_dir / "input_target_mask.png", Path(candidate["instance_path"]), candidate["object_id"], crop_box)

    witness_dir = Path(candidate["witness_frame_dir"])
    witness_rgb_path = witness_dir / "rgb_rawlight.png"
    witness_instance_path = BBOX_ROOT / candidate["scene_id"] / witness_dir.relative_to(Path(candidate["frame_dir"]).parents[4]) / "instance.png"
    if witness_rgb_path.is_file() and witness_instance_path.is_file():
        shutil.copy2(witness_rgb_path, task_dir / "target_witness_rgb.png")
        _save_mask(task_dir / "target_witness_mask.png", witness_instance_path, candidate["object_id"])

    manifest_record = dict(candidate)
    manifest_record["task_id"] = task_id
    manifest_record["package_files"] = {
        "input_rgb": f"tasks/{task_id}/input_rgb.png",
        "input_depth_mm": f"tasks/{task_id}/input_depth_mm.png",
        "input_semantic": f"tasks/{task_id}/input_semantic.png",
        "input_instance": f"tasks/{task_id}/input_instance.png",
        "input_target_mask": f"tasks/{task_id}/input_target_mask.png",
        "target_witness_rgb": f"tasks/{task_id}/target_witness_rgb.png",
        "target_witness_mask": f"tasks/{task_id}/target_witness_mask.png",
    }
    manifest_record["evidence_contract"] = {
        "camera_outside_target_room": candidate["source_room_id"] != candidate["target_room_id"],
        "camera_points_through_annotated_door": True,
        "metric_depth_through_aperture": True,
        "target_has_released_3d_obb": True,
        "target_class_joined_by_instance_id": True,
        "target_visibility_measured_by_instance_pixels": True,
    }
    (task_dir / "task.json").write_text(json.dumps(manifest_record, indent=2, sort_keys=True) + "\n")
    return manifest_record


def _audit_card(record: dict[str, Any], package_root: Path) -> Image.Image:
    rgb_path = package_root / record["package_files"]["input_rgb"]
    image = Image.open(rgb_path).convert("RGB").resize((360, 360))
    draw = ImageDraw.Draw(image)
    crop_x0 = record["crop_box_px"][0]
    scale = 0.5
    door = record["door_bbox_px"]
    door_box = [
        (door[0] - crop_x0) * scale,
        door[1] * scale,
        (door[2] - crop_x0) * scale,
        door[3] * scale,
    ]
    draw.rectangle(door_box, outline=(0, 255, 80), width=3)
    target = record["object_bbox_px_full"]
    target_box = [
        (target[0] - crop_x0) * scale,
        target[1] * scale,
        (target[2] - crop_x0) * scale,
        target[3] * scale,
    ]
    draw.rectangle(target_box, outline=(255, 70, 30), width=3)
    label = f"{record['task_id']}  {record['target_class']}  {record['visibility']}  {record['object_distance_m']:.1f}m"
    draw.rectangle((0, 330, 360, 360), fill=(0, 0, 0))
    draw.text((5, 337), label, fill=(255, 255, 255), font=ImageFont.load_default())
    return image


def _write_montages(records: list[dict[str, Any]], package_root: Path) -> None:
    audit_root = package_root / "audit"
    audit_root.mkdir(exist_ok=True)
    page_size = 20
    for page_start in range(0, len(records), page_size):
        page_records = records[page_start : page_start + page_size]
        canvas = Image.new("RGB", (5 * 360, 4 * 360), (25, 25, 25))
        for index, record in enumerate(page_records):
            canvas.paste(_audit_card(record, package_root), ((index % 5) * 360, (index // 5) * 360))
        canvas.save(audit_root / f"montage_{page_start // page_size:02d}.jpg", quality=90)


def mine_and_package(output_root: Path, config: MiningConfig) -> dict[str, Any]:
    _require_slurm()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    raw_candidates: list[dict[str, Any]] = []
    diagnostic_totals: Counter[str] = Counter()
    scenes_scanned = 0
    for scene_dir in iter_training_scenes(config.scene_start, config.max_scenes):
        candidates, diagnostics = mine_scene(scene_dir, config)
        raw_candidates.extend(candidates)
        diagnostic_totals.update(diagnostics)
        scenes_scanned += 1
        if scenes_scanned % 25 == 0:
            print(json.dumps({"scenes_scanned": scenes_scanned, "candidates": len(raw_candidates)}), flush=True)
        if len(raw_candidates) >= config.candidate_limit:
            break

    selected = _balanced_select(raw_candidates, config)
    tasks_root = output_root / "tasks"
    tasks_root.mkdir()
    records: list[dict[str, Any]] = []
    for index, candidate in enumerate(selected):
        task_id = f"{config.task_prefix}_{index:05d}"
        records.append(_materialize_task(candidate, tasks_root / task_id, task_id))

    with (output_root / "manifest.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    with (output_root / "candidates.jsonl").open("w") as stream:
        for candidate in raw_candidates:
            stream.write(json.dumps(candidate, sort_keys=True) + "\n")

    class_counts = Counter(record["target_class"] for record in records)
    visibility_counts = Counter(record["visibility"] for record in records)
    summary = {
        "schema_version": 1,
        "dataset": "Structured3D",
        "source_split": "train",
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "config": config.__dict__,
        "scenes_scanned": scenes_scanned,
        "raw_candidate_count": len(raw_candidates),
        "selected_count": len(records),
        "class_counts": dict(sorted(class_counts.items())),
        "visibility_counts": dict(sorted(visibility_counts.items())),
        "diagnostics": dict(sorted(diagnostic_totals.items())),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_montages(records, output_root)
    (output_root / "README.md").write_text(
        "# CVML doorway benchmark package\n\n"
        "Each task is a camera view from one Structured3D room through an annotated door into a distinct target room. "
        "The package preserves the RGB input, metric depth in millimetres, semantic and instance rasters, the target's "
        "released 3D OBB, camera pose/intrinsics, target distance, and a separate witness view/mask. "
        "`manifest.jsonl` is authoritative; `audit/` provides review montages (green=door, orange=projected target OBB).\n\n"
        "Only the official training-number range (`scene_00000` through `scene_02999`) is eligible. "
        "No source file under the user-supplied source dataset root is modified.\n"
    )
    return summary
