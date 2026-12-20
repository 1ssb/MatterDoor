# Release portability adaptation; see SOURCE_MANIFEST.json.
"""3RScan doorway miner using released RGB-D poses and semantic 3D OBBs."""

from __future__ import annotations

import io
import json
import os
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import normalize


ROOT = Path(os.environ.get("MATTERDOOR_SOURCE_ROOT", "data/source")) / "3RScan"
DATA_ROOT = ROOT / "data"
TRAIN_SPLIT = ROOT / "splits" / "train.txt"

LABEL_GROUPS = {
    "seating": {"chair", "sofa", "sofa chair", "armchair", "stool", "bench", "couch"},
    "cabinetry": {"cabinet", "wardrobe", "chest of drawers", "drawer", "cupboard"},
    "sink": {"sink", "washbasin"},
    "table": {"table", "desk", "coffee table", "dining table", "counter"},
    "shelving": {"shelf", "shelves", "bookshelf", "bookcase"},
    "bed": {"bed", "bunk bed"},
    "plant": {"plant", "potted plant"},
    "screen": {"tv", "television", "monitor", "screen"},
    "kitchen_appliance": {
        "refrigerator",
        "fridge",
        "microwave",
        "oven",
        "stove",
        "dishwasher",
        "washing machine",
        "dryer",
    },
}
LABEL_TO_GROUP = {label: group for group, labels in LABEL_GROUPS.items() for label in labels}


@dataclass(frozen=True)
class ThreeRScanConfig:
    max_scenes: int = 600
    target_count: int = 600
    candidate_limit: int = 4000
    frame_stride: int = 6
    crop_size: int = 540
    max_per_scene: int = 5
    max_per_class: int = 100
    min_door_alignment: float = 0.64
    min_target_alignment: float = 0.35
    min_depth_beyond_fraction: float = 0.08
    depth_behind_margin_mm: float = 300.0
    min_distance_m: float = 1.0
    max_distance_m: float = 10.0
    max_hidden_compatible_fraction: float = 0.02
    max_partial_compatible_fraction: float = 0.65
    min_occluded_fraction: float = 0.25
    max_reveal_px: int = 500


@dataclass(frozen=True)
class OBB:
    object_id: int
    label: str
    center_m: np.ndarray
    axes: np.ndarray
    lengths_m: np.ndarray
    raw: dict[str, Any]

    @classmethod
    def from_group(cls, group: dict[str, Any]) -> "OBB":
        box = group["obb"]
        axes = np.asarray(box["normalizedAxes"], dtype=np.float64).reshape(3, 3)
        axes = np.asarray([normalize(axis) for axis in axes])
        return cls(
            object_id=int(group["objectId"]),
            label=str(group["label"]).lower().strip(),
            center_m=np.asarray(box["centroid"], dtype=np.float64),
            axes=axes,
            lengths_m=np.asarray(box["axesLengths"], dtype=np.float64),
            raw=group,
        )

    def local(self, point_m: np.ndarray) -> np.ndarray:
        return self.axes @ (np.asarray(point_m, dtype=np.float64) - self.center_m)

    def contains_xy(self, point_m: np.ndarray, margin_m: float = 0.0) -> bool:
        local = self.local(point_m)
        vertical = int(np.argmax(np.abs(self.axes[:, 2])))
        horizontal = [axis for axis in range(3) if axis != vertical]
        return all(abs(float(local[axis])) <= self.lengths_m[axis] / 2.0 + margin_m for axis in horizontal)

    def boundary_distance_xy(self, point_m: np.ndarray) -> float:
        local = self.local(point_m)
        vertical = int(np.argmax(np.abs(self.axes[:, 2])))
        horizontal = [axis for axis in range(3) if axis != vertical]
        q = np.asarray([local[axis] for axis in horizontal])
        half = np.asarray([self.lengths_m[axis] / 2.0 for axis in horizontal])
        outside = np.maximum(np.abs(q) - half, 0.0)
        if np.any(outside > 0):
            return float(np.linalg.norm(outside))
        return float(np.min(half - np.abs(q)))

    def corners(self) -> np.ndarray:
        half = self.lengths_m / 2.0
        return np.asarray(
            [
                self.center_m
                + s0 * half[0] * self.axes[0]
                + s1 * half[1] * self.axes[1]
                + s2 * half[2] * self.axes[2]
                for s0 in (-1.0, 1.0)
                for s1 in (-1.0, 1.0)
                for s2 in (-1.0, 1.0)
            ]
        )


@dataclass(frozen=True)
class Camera:
    camera_to_world: np.ndarray
    intrinsics: np.ndarray
    width: int
    height: int

    @property
    def eye_m(self) -> np.ndarray:
        return self.camera_to_world[:3, 3]

    @property
    def forward(self) -> np.ndarray:
        return normalize(self.camera_to_world[:3, :3] @ np.array([0.0, 0.0, 1.0]))

    @property
    def up(self) -> np.ndarray:
        right = normalize(self.camera_to_world[:3, :3] @ np.array([1.0, 0.0, 0.0]))
        return normalize(np.cross(right, self.forward))

    def project(self, points_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.atleast_2d(np.asarray(points_m, dtype=np.float64))
        camera = (self.camera_to_world[:3, :3].T @ (points - self.eye_m).T).T
        z = camera[:, 2]
        safe = np.where(z > 1e-6, z, 1.0)
        pixels = np.column_stack(
            [
                self.intrinsics[0, 0] * camera[:, 0] / safe + self.intrinsics[0, 2],
                self.intrinsics[1, 1] * camera[:, 1] / safe + self.intrinsics[1, 2],
            ]
        )
        return pixels, z


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("3RScan mining requires a Slurm allocation")


def _parse_info(text: str) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for line in text.splitlines():
        if " = " not in line:
            continue
        key, raw = line.split(" = ", 1)
        values[key.strip()] = raw.strip()
    matrix = np.asarray([float(value) for value in values["m_calibrationColorIntrinsic"].split()]).reshape(4, 4)
    return {
        "width": int(values["m_colorWidth"]),
        "height": int(values["m_colorHeight"]),
        "depth_width": int(values["m_depthWidth"]),
        "depth_height": int(values["m_depthHeight"]),
        "depth_shift": float(values["m_depthShift"]),
        "intrinsics": matrix[:3, :3],
        "frame_count": int(values["m_frames.size"]),
    }


def _read_image(archive: zipfile.ZipFile, name: str) -> Image.Image:
    return Image.open(io.BytesIO(archive.read(name)))


def _read_pose(archive: zipfile.ZipFile, frame_index: int) -> np.ndarray | None:
    name = f"frame-{frame_index:06d}.pose.txt"
    try:
        matrix = np.loadtxt(io.StringIO(archive.read(name).decode("utf-8")))
    except (KeyError, ValueError):
        return None
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    return matrix


def _floor_boxes(groups: list[dict[str, Any]]) -> list[OBB]:
    return [OBB.from_group(group) for group in groups if str(group.get("label", "")).lower().startswith("floor") and group.get("obb")]


def _door_boxes(groups: list[dict[str, Any]]) -> list[OBB]:
    return [OBB.from_group(group) for group in groups if str(group.get("label", "")).lower() == "door" and group.get("obb")]


def _target_boxes(groups: list[dict[str, Any]]) -> list[OBB]:
    return [
        OBB.from_group(group)
        for group in groups
        if str(group.get("label", "")).lower().strip() in LABEL_TO_GROUP and group.get("obb")
    ]


def _assign_floor(box: OBB, floors: list[OBB]) -> OBB | None:
    containing = [floor for floor in floors if floor.contains_xy(box.center_m, margin_m=0.15)]
    if containing:
        return min(containing, key=lambda floor: np.prod(floor.lengths_m))
    nearest = sorted((floor.boundary_distance_xy(box.center_m), floor.object_id, floor) for floor in floors)
    return nearest[0][2] if nearest and nearest[0][0] <= 0.35 else None


def _door_floor_pairs(door: OBB, floors: list[OBB]) -> list[tuple[OBB, OBB]]:
    nearest = sorted((floor.boundary_distance_xy(door.center_m), floor.object_id, floor) for floor in floors)
    close = [floor for distance, _, floor in nearest if distance <= 1.0][:3]
    pairs: list[tuple[OBB, OBB]] = []
    for left_index in range(len(close)):
        for right_index in range(left_index + 1, len(close)):
            left, right = close[left_index], close[right_index]
            if np.linalg.norm(left.center_m[:2] - right.center_m[:2]) >= 0.8:
                pairs.append((left, right))
    return pairs


def _bbox(points: np.ndarray, valid: np.ndarray, width: int, height: int) -> list[int] | None:
    if int(valid.sum()) < 4:
        return None
    subset = points[valid]
    x0 = max(0, int(np.floor(subset[:, 0].min())))
    y0 = max(0, int(np.floor(subset[:, 1].min())))
    x1 = min(width, int(np.ceil(subset[:, 0].max())) + 1)
    y1 = min(height, int(np.ceil(subset[:, 1].max())) + 1)
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def _intersection(left: list[float], right: list[float]) -> float:
    return max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1])
    )


def _door_evidence(
    camera: Camera,
    door: OBB,
    source_room_id: int | None,
    target_room_id: int | None,
    target_point_m: np.ndarray,
    depth_mm: np.ndarray,
    config: ThreeRScanConfig,
) -> dict[str, Any] | None:
    door_alignment = float(camera.forward @ normalize(door.center_m - camera.eye_m))
    target_alignment = float(camera.forward @ normalize(target_point_m - camera.eye_m))
    if door_alignment < config.min_door_alignment or target_alignment < config.min_target_alignment:
        return None
    projected, depths = camera.project(door.corners())
    valid = depths > 0.1
    door_bbox = _bbox(projected, valid, camera.width, camera.height)
    if door_bbox is None:
        return None
    x0, y0, x1, y1 = door_bbox
    if x1 - x0 < 24 or y1 - y0 < 80:
        return None
    door_depth_m = float(np.median(depths[valid]))
    pad_x = max(2, int(0.10 * (x1 - x0)))
    pad_y = max(2, int(0.10 * (y1 - y0)))
    aperture = depth_mm[y0 + pad_y : y1 - pad_y, x0 + pad_x : x1 - pad_x]
    valid_depth = aperture > 0
    beyond = valid_depth & (aperture > door_depth_m * 1000.0 + config.depth_behind_margin_mm)
    fraction = float(beyond.sum() / max(1, valid_depth.sum()))
    if fraction < config.min_depth_beyond_fraction:
        return None
    crop_width = min(config.crop_size, camera.width)
    center_x = int(round((x0 + x1) / 2))
    crop_x0 = max(0, min(camera.width - crop_width, center_x - crop_width // 2))
    crop_x1 = crop_x0 + crop_width
    if x0 < crop_x0 + 5 or x1 > crop_x1 - 5:
        return None
    return {
        "door_id": door.object_id,
        "source_room_id": source_room_id,
        "target_room_id": target_room_id,
        "door_bbox_px": door_bbox,
        "crop_box_px": [crop_x0, 0, crop_x1, camera.height],
        "door_center_m": door.center_m.tolist(),
        "door_obb": door.raw["obb"],
        "door_distance_m": float(np.linalg.norm(door.center_m - camera.eye_m)),
        "door_alignment": door_alignment,
        "target_room_alignment": target_alignment,
        "depth_beyond_fraction": fraction,
    }


def _target_evidence(
    camera: Camera,
    depth_mm: np.ndarray,
    frame: dict[str, Any],
    target_box: OBB,
    config: ThreeRScanConfig,
) -> dict[str, Any] | None:
    points, depths = camera.project(target_box.corners())
    valid = depths > 0.1
    if int(valid.sum()) < 4:
        return None
    bbox_unclipped = [
        float(points[valid, 0].min()),
        float(points[valid, 1].min()),
        float(points[valid, 0].max()),
        float(points[valid, 1].max()),
    ]
    full = [0.0, 0.0, float(camera.width), float(camera.height)]
    crop = [float(value) for value in frame["crop_box_px"]]
    if _intersection(bbox_unclipped, full) < 25.0:
        return None
    distance_m = float(np.linalg.norm(target_box.center_m - camera.eye_m))
    if not config.min_distance_m <= distance_m <= config.max_distance_m:
        return None
    nearest_depth_m = float(depths[valid].min())
    farthest_depth_m = float(depths[valid].max())
    if nearest_depth_m <= frame["door_distance_m"] + 0.20:
        return None

    ix0 = max(int(np.floor(bbox_unclipped[0])), int(crop[0]), 0)
    iy0 = max(int(np.floor(bbox_unclipped[1])), int(crop[1]), 0)
    ix1 = min(int(np.ceil(bbox_unclipped[2])) + 1, int(crop[2]), camera.width)
    iy1 = min(int(np.ceil(bbox_unclipped[3])) + 1, int(crop[3]), camera.height)
    if ix1 > ix0 and iy1 > iy0:
        observed = depth_mm[iy0:iy1, ix0:ix1].astype(np.float64)
        observed_valid = observed > 0
        compatible = observed_valid & (observed >= nearest_depth_m * 1000.0 - 250.0) & (
            observed <= farthest_depth_m * 1000.0 + 500.0
        )
        occluded = observed_valid & (observed < nearest_depth_m * 1000.0 - 250.0)
        compatible_fraction = float(compatible.sum() / max(1, observed_valid.sum()))
        occluded_fraction = float(occluded.sum() / max(1, observed_valid.sum()))
        valid_depth_fraction = float(observed_valid.sum() / observed.size)
    else:
        compatible_fraction = 0.0
        occluded_fraction = 0.0
        valid_depth_fraction = 0.0

    projected_area = max(
        1.0,
        (bbox_unclipped[2] - bbox_unclipped[0]) * (bbox_unclipped[3] - bbox_unclipped[1]),
    )
    crop_overlap_fraction = _intersection(bbox_unclipped, crop) / projected_area
    if bbox_unclipped[2] <= crop[0]:
        side = "left"
        reveal_px = crop[0] - bbox_unclipped[2]
    elif bbox_unclipped[0] >= crop[2]:
        side = "right"
        reveal_px = bbox_unclipped[0] - crop[2]
    else:
        side = "left" if (bbox_unclipped[0] + bbox_unclipped[2]) / 2 < (crop[0] + crop[2]) / 2 else "right"
        reveal_px = 0.0

    if (
        valid_depth_fraction >= 0.08
        and 0.02 < compatible_fraction <= config.max_partial_compatible_fraction
        and (occluded_fraction >= config.min_occluded_fraction or crop_overlap_fraction <= 0.85)
    ):
        visibility = "partially_visible"
    elif reveal_px <= config.max_reveal_px and (
        crop_overlap_fraction == 0.0
        or (valid_depth_fraction >= 0.08 and compatible_fraction <= config.max_hidden_compatible_fraction and occluded_fraction >= 0.50)
    ):
        visibility = "unobserved"
    else:
        return None

    score = (
        2.0 * frame["door_alignment"]
        + frame["target_room_alignment"]
        + min(1.0, 3.0 * frame["depth_beyond_fraction"])
        + (0.4 if visibility == "partially_visible" else 0.2)
        + min(0.5, occluded_fraction)
        - min(0.5, reveal_px / 1000.0)
    )
    return {
        **frame,
        "object_id": target_box.object_id,
        "target_class": LABEL_TO_GROUP[target_box.label],
        "source_semantic_name": target_box.label,
        "object_obb_3d": target_box.raw["obb"],
        "object_centroid_m": target_box.center_m.tolist(),
        "object_distance_m": distance_m,
        "object_camera_depth_m": float(np.median(depths[valid])),
        "object_bbox_px_full": bbox_unclipped,
        "depth_compatible_fraction": compatible_fraction,
        "depth_occluded_fraction": occluded_fraction,
        "valid_depth_fraction": valid_depth_fraction,
        "object_projected_crop_overlap_fraction": crop_overlap_fraction,
        "visibility": visibility,
        "reveal_side": side,
        "reveal_px": float(reveal_px),
        "score": score,
    }


def mine_scene(scene_id: str, config: ThreeRScanConfig) -> tuple[list[dict[str, Any]], dict[str, int]]:
    scene_root = DATA_ROOT / scene_id
    semseg_path = scene_root / "semseg.v2.json"
    sequence_path = scene_root / "sequence.zip"
    if not semseg_path.is_file() or not sequence_path.is_file():
        return [], {"missing_scene_assets": 1}
    groups = json.loads(semseg_path.read_text()).get("segGroups", [])
    floors, doors, targets = _floor_boxes(groups), _door_boxes(groups), _target_boxes(groups)
    if not doors or not targets:
        return [], {"missing_floor_door_or_target": 1}
    target_floor: dict[int, OBB | None] = {}
    for box in targets:
        target_floor[box.object_id] = _assign_floor(box, floors)
    door_pair_ids = {
        (door.object_id, min(left.object_id, right.object_id), max(left.object_id, right.object_id))
        for door in doors
        for left, right in _door_floor_pairs(door, floors)
    }

    candidates: list[dict[str, Any]] = []
    diagnostics: Counter[str] = Counter()
    with zipfile.ZipFile(sequence_path) as archive:
        info = _parse_info(archive.read("_info.txt").decode("utf-8"))
        for frame_index in range(0, info["frame_count"], config.frame_stride):
            pose = _read_pose(archive, frame_index)
            if pose is None:
                diagnostics["invalid_pose"] += 1
                continue
            camera = Camera(pose, info["intrinsics"], info["width"], info["height"])
            source_floors = [floor for floor in floors if floor.contains_xy(camera.eye_m, margin_m=0.05)]
            source_floor = min(source_floors, key=lambda floor: np.prod(floor.lengths_m)) if source_floors else None
            if source_floor is None:
                diagnostics["camera_outside_floor_obb"] += 1
            geometric_targets: list[tuple[OBB, OBB, float, float]] = []
            for door in doors:
                if float(camera.forward @ normalize(door.center_m - camera.eye_m)) < config.min_door_alignment:
                    continue
                vertical = int(np.argmax(np.abs(door.axes[:, 2])))
                horizontal = [axis for axis in range(3) if axis != vertical]
                normal_axis = min(horizontal, key=lambda axis: door.lengths_m[axis])
                normal = door.axes[normal_axis]
                camera_side = float((camera.eye_m - door.center_m) @ normal)
                if abs(camera_side) < 0.15:
                    continue
                for target_box in targets:
                    object_side = float((target_box.center_m - door.center_m) @ normal)
                    if abs(object_side) < 0.15 or camera_side * object_side >= 0.0:
                        continue
                    if float(camera.forward @ normalize(target_box.center_m - camera.eye_m)) < config.min_target_alignment:
                        continue
                    geometric_targets.append((door, target_box, camera_side, object_side))
            if not geometric_targets:
                continue

            depth_name = f"frame-{frame_index:06d}.depth.pgm"
            color_name = f"frame-{frame_index:06d}.color.jpg"
            try:
                depth_image = _read_image(archive, depth_name)
                if depth_image.size != (camera.width, camera.height):
                    depth_image = depth_image.resize((camera.width, camera.height), resample=Image.Resampling.NEAREST)
                depth_mm = np.asarray(depth_image)
                archive.getinfo(color_name)
            except KeyError:
                diagnostics["missing_rgbd_frame"] += 1
                continue

            for door, target_box, camera_side, object_side in geometric_targets:
                object_floor = target_floor[target_box.object_id]
                room_verified = False
                if source_floor is not None and object_floor is not None and source_floor.object_id != object_floor.object_id:
                    key = (
                        door.object_id,
                        min(source_floor.object_id, object_floor.object_id),
                        max(source_floor.object_id, object_floor.object_id),
                    )
                    room_verified = key in door_pair_ids
                evidence = _door_evidence(
                    camera,
                    door,
                    source_floor.object_id if source_floor is not None else None,
                    object_floor.object_id if object_floor is not None else None,
                    target_box.center_m,
                    depth_mm,
                    config,
                )
                if evidence is None:
                    continue
                frame = {
                    **evidence,
                    "dataset": "3RScan",
                    "source_split": "train",
                    "scene_id": scene_id,
                    "frame_id": f"frame-{frame_index:06d}",
                    "sequence_path": str(sequence_path),
                    "color_member": color_name,
                    "depth_member": depth_name,
                    "camera_to_world": pose.tolist(),
                    "camera_eye_m": camera.eye_m.tolist(),
                    "camera_forward": camera.forward.tolist(),
                    "camera_up": camera.up.tolist(),
                    "camera_intrinsics": info["intrinsics"].tolist(),
                    "image_width": camera.width,
                    "image_height": camera.height,
                    "evidence_tier": "room_verified" if room_verified else "door_plane_verified",
                    "door_plane_camera_side_m": camera_side,
                    "door_plane_target_side_m": object_side,
                }
                target = _target_evidence(camera, depth_mm, frame, target_box, config)
                if target is not None:
                    candidates.append(target)
    diagnostics["valid_targets"] += len(candidates)
    return candidates, dict(diagnostics)


def _select(candidates: list[dict[str, Any]], config: ThreeRScanConfig) -> list[dict[str, Any]]:
    candidates = sorted(
        candidates,
        key=lambda item: (-item["score"], item["scene_id"], item["frame_id"], item["object_id"]),
    )
    selected: list[dict[str, Any]] = []
    scene_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    used: set[tuple] = set()
    for relax in (False, True):
        for candidate in candidates:
            identity = (candidate["scene_id"], candidate["frame_id"], candidate["object_id"])
            if identity in used or scene_counts[candidate["scene_id"]] >= config.max_per_scene:
                continue
            if not relax and class_counts[candidate["target_class"]] >= config.max_per_class:
                continue
            selected.append(candidate)
            used.add(identity)
            scene_counts[candidate["scene_id"]] += 1
            class_counts[candidate["target_class"]] += 1
            if len(selected) >= config.target_count:
                return selected
    return selected


def _extract_task(candidate: dict[str, Any], task_dir: Path, task_id: str) -> dict[str, Any]:
    task_dir.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(candidate["sequence_path"]) as archive:
        rgb = _read_image(archive, candidate["color_member"]).convert("RGB")
        depth = _read_image(archive, candidate["depth_member"])
    if depth.size != rgb.size:
        depth = depth.resize(rgb.size, resample=Image.Resampling.NEAREST)
    crop = tuple(int(value) for value in candidate["crop_box_px"])
    rgb.crop(crop).save(task_dir / "input_rgb.jpg", quality=95)
    depth.crop(crop).save(task_dir / "input_depth_mm.png")
    record = dict(candidate)
    record["task_id"] = task_id
    record["package_files"] = {
        "input_rgb": f"tasks/{task_id}/input_rgb.jpg",
        "input_depth_mm": f"tasks/{task_id}/input_depth_mm.png",
    }
    record["evidence_contract"] = {
        "camera_and_target_on_opposite_door_plane_sides": True,
        "distinct_floor_regions_verified": candidate["evidence_tier"] == "room_verified",
        "camera_points_through_semantic_door_obb": True,
        "metric_depth_through_aperture": True,
        "target_has_released_semantic_3d_obb": True,
        "target_visibility_measured_by_metric_depth_occlusion": True,
    }
    (task_dir / "task.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def _audit_card(record: dict[str, Any], root: Path) -> Image.Image:
    image = Image.open(root / record["package_files"]["input_rgb"]).convert("RGB").resize((360, 360))
    draw = ImageDraw.Draw(image)
    crop_x0 = record["crop_box_px"][0]
    scale = 360.0 / (record["crop_box_px"][2] - record["crop_box_px"][0])
    door = record["door_bbox_px"]
    target = record["object_bbox_px_full"]
    draw.rectangle(
        [(door[0] - crop_x0) * scale, door[1] * scale, (door[2] - crop_x0) * scale, door[3] * scale],
        outline=(0, 255, 80),
        width=3,
    )
    draw.rectangle(
        [(target[0] - crop_x0) * scale, target[1] * scale, (target[2] - crop_x0) * scale, target[3] * scale],
        outline=(255, 70, 30),
        width=3,
    )
    draw.rectangle((0, 330, 360, 360), fill=(0, 0, 0))
    draw.text(
        (5, 337),
        f"{record['task_id']} {record['target_class']} {record['visibility']} {record['object_distance_m']:.1f}m",
        fill=(255, 255, 255),
        font=ImageFont.load_default(),
    )
    return image


def _montages(records: list[dict[str, Any]], root: Path) -> None:
    audit = root / "audit"
    audit.mkdir()
    for start in range(0, len(records), 20):
        canvas = Image.new("RGB", (1800, 1440), (25, 25, 25))
        for index, record in enumerate(records[start : start + 20]):
            canvas.paste(_audit_card(record, root), ((index % 5) * 360, (index // 5) * 360))
        canvas.save(audit / f"montage_{start // 20:02d}.jpg", quality=90)


def mine_and_package(output_root: Path, config: ThreeRScanConfig) -> dict[str, Any]:
    _require_slurm()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    train_ids = [line.strip() for line in TRAIN_SPLIT.read_text().splitlines() if line.strip()]
    raw: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    scanned = 0
    for scene_id in train_ids[: config.max_scenes]:
        scene_candidates, diagnostics = mine_scene(scene_id, config)
        raw.extend(scene_candidates)
        totals.update(diagnostics)
        scanned += 1
        if scanned % 10 == 0:
            print(json.dumps({"dataset": "3RScan", "scenes_scanned": scanned, "candidates": len(raw)}), flush=True)
        if len(raw) >= config.candidate_limit:
            break
    selected = _select(raw, config)
    tasks = output_root / "tasks"
    tasks.mkdir()
    records = [
        _extract_task(candidate, tasks / f"r3_door_{index:04d}", f"r3_door_{index:04d}")
        for index, candidate in enumerate(selected)
    ]
    with (output_root / "manifest.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    with (output_root / "candidates.jsonl").open("w") as stream:
        for candidate in raw:
            stream.write(json.dumps(candidate, sort_keys=True) + "\n")
    summary = {
        "schema_version": 1,
        "dataset": "3RScan",
        "source_split": "train",
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "config": config.__dict__,
        "scenes_scanned": scanned,
        "raw_candidate_count": len(raw),
        "selected_count": len(records),
        "class_counts": dict(sorted(Counter(record["target_class"] for record in records).items())),
        "visibility_counts": dict(sorted(Counter(record["visibility"] for record in records).items())),
        "diagnostics": dict(sorted(totals.items())),
        "evidence_tier_counts": dict(sorted(Counter(record["evidence_tier"] for record in records).items())),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _montages(records, output_root)
    (output_root / "README.md").write_text(
        "# 3RScan doorway benchmark package\n\n"
        "Tasks come only from the official 3RScan training split. Camera poses and calibrated RGB-D are joined to "
        "released semantic OBBs for doors and target objects, with floor OBBs retained when available. Partial/unobserved status is determined from "
        "the projected target OBB and metric depth occlusion. Green boxes in audit montages are semantic door OBBs; "
        "orange boxes are projected target OBBs. `room_verified` records have distinct floor regions; "
        "`door_plane_verified` records prove camera and target lie on opposite sides of the semantic door plane without "
        "claiming a navigation-grade room partition. Source data are read-only.\n"
    )
    return summary
