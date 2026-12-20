"""Build a small, auditable pilot of sharp doorway-interior observations.

The pilot is deliberately observation-centric: a doorway image is materialized
once, while the selected object query is retained only as review metadata.  The
final RGB is a native-resolution, lossless, axis-aligned rectangle lying fully
inside the available aperture evidence.  This prevents source-side wall or
door-surround pixels from leaking into the benchmark representation without
masking valid walls inside the target room.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import PerspectiveCamera, normalize, point_in_polygon
from .structured3d import ANNOTATION_ROOT, parse_rooms_and_doors


INTERIOR_TARGET_ROOM_TYPES = {
    "bathroom",
    "bedroom",
    "dining room",
    "kitchen",
    "laundry",
    "living room",
    "office",
    "storage",
    "study",
}

INTERIOR_SOURCE_ROOM_TYPES = INTERIOR_TARGET_ROOM_TYPES | {"corridor", "entrance"}


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("aperture pilot packaging requires a Slurm allocation")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _observation_id(doorway_id: str) -> str:
    prefix = "mp3d" if doorway_id.startswith("Matterport3D:") else "s3d"
    digest = hashlib.sha256(doorway_id.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Return a counter-clockwise 2D convex hull without a repeated endpoint."""
    unique = sorted({(float(point[0]), float(point[1])) for point in points})
    if len(unique) < 3:
        raise ValueError("aperture projection has fewer than three unique points")

    def cross(origin: tuple[float, float], left: tuple[float, float], right: tuple[float, float]) -> float:
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _shrink_polygon(polygon: np.ndarray, fraction: float) -> np.ndarray:
    if not 0.0 <= fraction < 0.5:
        raise ValueError(f"invalid aperture inset fraction: {fraction}")
    center = polygon.mean(axis=0)
    return center + (polygon - center) * (1.0 - 2.0 * fraction)


def _clip_polygon(polygon: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = np.asarray(polygon, dtype=np.float64).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0.0, float(width - 1))
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, float(height - 1))
    return clipped


def _polygon_mask(polygon: np.ndarray, width: int, height: int) -> tuple[np.ndarray, tuple[int, int]]:
    x0 = max(0, int(math.floor(float(polygon[:, 0].min()))))
    y0 = max(0, int(math.floor(float(polygon[:, 1].min()))))
    x1 = min(width, int(math.ceil(float(polygon[:, 0].max()))) + 1)
    y1 = min(height, int(math.ceil(float(polygon[:, 1].max()))) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        raise ValueError("projected aperture is too small")
    local = [(float(x - x0), float(y - y0)) for x, y in polygon]
    mask_image = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(mask_image).polygon(local, fill=255)
    return np.asarray(mask_image) == 255, (x0, y0)


def _largest_true_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Largest axis-aligned rectangle fully contained in a binary mask."""
    height, width = mask.shape
    histogram = np.zeros(width, dtype=np.int32)
    best_area = 0
    best = (0, 0, 0, 0)
    for row in range(height):
        histogram = np.where(mask[row], histogram + 1, 0)
        stack: list[int] = []
        for column in range(width + 1):
            current = int(histogram[column]) if column < width else 0
            while stack and int(histogram[stack[-1]]) > current:
                index = stack.pop()
                rect_height = int(histogram[index])
                left = stack[-1] + 1 if stack else 0
                rect_width = column - left
                area = rect_height * rect_width
                if area > best_area:
                    best_area = area
                    best = (left, row - rect_height + 1, column, row + 1)
            stack.append(column)
    if best_area <= 0:
        raise ValueError("aperture mask contains no interior rectangle")
    return best


def _safe_interior_box(
    polygon: np.ndarray,
    width: int,
    height: int,
    safety_fraction: float,
    inclusion_mask: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray, dict[str, float]]:
    polygon = _clip_polygon(_shrink_polygon(_convex_hull(polygon), safety_fraction), width, height)
    mask, (offset_x, offset_y) = _polygon_mask(polygon, width, height)
    polygon_pixels = int(mask.sum())
    if inclusion_mask is not None:
        if inclusion_mask.shape != (height, width):
            raise ValueError(
                f"inclusion mask shape {inclusion_mask.shape} does not match image {(height, width)}"
            )
        mask &= inclusion_mask[offset_y : offset_y + mask.shape[0], offset_x : offset_x + mask.shape[1]]
    eligible_pixels = int(mask.sum())
    left, top, right, bottom = _largest_true_rectangle(mask)
    box = [left + offset_x, top + offset_y, right + offset_x, bottom + offset_y]
    # A final one-pixel erosion makes raster-boundary inclusion deterministic.
    if box[2] - box[0] > 12 and box[3] - box[1] > 12:
        box = [box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1]
    if box[2] - box[0] < 12 or box[3] - box[1] < 12:
        raise ValueError(f"safe aperture rectangle is too small: {box}")
    rectangle_area = int((box[2] - box[0]) * (box[3] - box[1]))
    if rectangle_area < 0.08 * max(1, polygon_pixels):
        raise ValueError(
            f"depth-verified rectangle retains too little aperture area: {rectangle_area}/{polygon_pixels}"
        )
    return box, polygon, {
        "inset_polygon_pixels": float(polygon_pixels),
        "eligible_target_side_pixels": float(eligible_pixels),
        "final_rectangle_pixels": float(rectangle_area),
        "target_side_fraction_of_inset_polygon": float(eligible_pixels / max(1, polygon_pixels)),
        "rectangle_fraction_of_inset_polygon": float(rectangle_area / max(1, polygon_pixels)),
    }


def _structured_polygon(record: dict[str, Any]) -> np.ndarray:
    camera = PerspectiveCamera.from_pose(
        record["camera_pose_values"], int(record["image_width"]), int(record["image_height"])
    )
    pixels, depths = camera.project(np.asarray(record["door_points_mm"], dtype=np.float64))
    valid = depths > 100.0
    if int(valid.sum()) < 4:
        raise ValueError("fewer than four projected doorway vertices are in front of the camera")
    return _convex_hull(pixels[valid])


def _door_plane(door_points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    center = door_points.mean(axis=0)
    horizontal = door_points[:, :2] - door_points[:, :2].mean(axis=0)
    covariance = horizontal.T @ horizontal / max(1, len(horizontal))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    minor_index = int(np.argmin(eigenvalues))
    major_index = 1 - minor_index
    normal_xy = eigenvectors[:, minor_index]
    major_xy = eigenvectors[:, major_index]
    normal = np.asarray([normal_xy[0], normal_xy[1], 0.0], dtype=np.float64)
    major_offsets = horizontal @ major_xy
    minor_offsets = horizontal @ normal_xy
    width_mm = float(major_offsets.max() - major_offsets.min())
    thickness_mm = float(minor_offsets.max() - minor_offsets.min())
    return center, normal, width_mm, thickness_mm


@lru_cache(maxsize=128)
def _scene_rooms_and_doors(scene_id: str) -> tuple[dict[int, Any], dict[int, Any]]:
    annotation_path = ANNOTATION_ROOT / scene_id / "annotation_3d.json"
    annotation = json.loads(annotation_path.read_text())
    rooms, doors = parse_rooms_and_doors(annotation)
    return rooms, {door.door_id: door for door in doors}


def _structured_room_entry_evidence(record: dict[str, Any]) -> dict[str, Any]:
    """Reject aligned openings that are not coherent camera-A -> portal -> room-B views."""
    if record.get("target_room_type") not in INTERIOR_TARGET_ROOM_TYPES:
        raise ValueError(f"non-interior target room type: {record.get('target_room_type')}")
    if record.get("source_room_type") not in INTERIOR_SOURCE_ROOM_TYPES:
        raise ValueError(f"non-interior camera room type: {record.get('source_room_type')}")
    rooms, doors = _scene_rooms_and_doors(record["scene_id"])
    source_id = int(record["source_room_id"])
    target_id = int(record["target_room_id"])
    door_id = int(record["door_id"])
    if source_id not in rooms or target_id not in rooms:
        raise ValueError("source or target room is missing from authoritative room geometry")
    if door_id not in doors:
        raise ValueError("door is missing from authoritative door geometry")
    door = doors[door_id]
    if source_id not in door.adjacent_room_ids or target_id not in door.adjacent_room_ids:
        raise ValueError("selected door does not directly connect source and target rooms")

    camera_eye = np.asarray(record["camera_eye_mm"], dtype=np.float64)
    object_center = np.asarray(record["object_centroid_mm"], dtype=np.float64)
    source_room = rooms[source_id]
    target_room = rooms[target_id]
    if not point_in_polygon(camera_eye[:2], source_room.polygon_xy_mm):
        raise ValueError("camera centre is not geometrically inside the source room")
    if point_in_polygon(camera_eye[:2], target_room.polygon_xy_mm):
        raise ValueError("camera centre is geometrically inside the target room")
    if not point_in_polygon(object_center[:2], target_room.polygon_xy_mm):
        raise ValueError("queried object centre is not geometrically inside the target room")

    door_points = np.asarray(record["door_points_mm"], dtype=np.float64)
    floor_z = float(door_points[:, 2].min())
    height_mm = float(door_points[:, 2].max() - floor_z)
    center, normal, width_mm, thickness_mm = _door_plane(door_points)
    if floor_z > 150.0:
        raise ValueError(f"opening does not touch the floor: bottom={floor_z:.1f}mm")
    if not 1800.0 <= height_mm <= 3200.0:
        raise ValueError(f"implausible passage height: {height_mm:.1f}mm")
    if not 650.0 <= width_mm <= 2800.0:
        raise ValueError(f"implausible passage width: {width_mm:.1f}mm")
    if thickness_mm > 500.0:
        raise ValueError(f"implausible doorway thickness: {thickness_mm:.1f}mm")
    if not floor_z + 500.0 <= camera_eye[2] <= floor_z + height_mm + 150.0:
        raise ValueError("camera height is not coherent with the passage vertical extent")

    camera_signed = float((camera_eye - center) @ normal)
    target_center_3d = np.asarray(
        [target_room.center_xy_mm[0], target_room.center_xy_mm[1], center[2]], dtype=np.float64
    )
    target_signed = float((target_center_3d - center) @ normal)
    object_signed = float((object_center - center) @ normal)
    if camera_signed * target_signed >= -10_000.0:
        raise ValueError("target-room centre is not on the far side of the selected doorway")
    if camera_signed * object_signed >= -10_000.0:
        raise ValueError("queried object is not on the far side of the selected doorway")

    travel_xy = normalize(center[:2] - camera_eye[:2])
    post_portal_hits = [
        point_in_polygon(center[:2] + travel_xy * distance_mm, target_room.polygon_xy_mm)
        for distance_mm in (250.0, 500.0, 750.0)
    ]
    if sum(post_portal_hits) < 2:
        raise ValueError("camera-to-door ray does not continue into the selected target room")
    if float(record.get("door_alignment", 0.0)) < 0.80:
        raise ValueError("camera is too oblique to the selected doorway")
    if not 0.5 <= float(record.get("door_distance_m", 0.0)) <= 6.0:
        raise ValueError("camera-to-door distance is outside the room-entry pilot range")

    return {
        "camera_inside_source_room": True,
        "camera_outside_target_room": True,
        "door_directly_connects_rooms": True,
        "ray_continues_into_target_room": True,
        "object_inside_target_room": True,
        "object_on_far_side_of_same_door": True,
        "source_room_type": source_room.room_type,
        "target_room_type": target_room.room_type,
        "door_floor_z_mm": floor_z,
        "door_height_mm": height_mm,
        "door_width_mm": width_mm,
        "door_thickness_mm": thickness_mm,
        "post_portal_target_room_hits": post_portal_hits,
        "camera_signed_door_distance_mm": camera_signed,
        "target_room_signed_door_distance_mm": target_signed,
        "object_signed_door_distance_mm": object_signed,
    }


def _structured_target_side_mask(
    record: dict[str, Any],
    depth_mm: np.ndarray,
    margin_mm: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Classify pixels by whether their observed point lies beyond the door plane.

    Structured3D perspective depth is z-depth in the camera convention used by
    ``PerspectiveCamera.project``.  Consequently an observed world point is
    ``eye + depth * (forward + x/fx*right - y/fy*up)``.
    """
    height, width = depth_mm.shape
    camera = PerspectiveCamera.from_pose(record["camera_pose_values"], width, height)
    door_points = np.asarray(record["door_points_mm"], dtype=np.float64)
    center, normal, _, _ = _door_plane(door_points)
    camera_signed_distance = float((camera.eye_mm - center) @ normal)
    if abs(camera_signed_distance) < 50.0:
        raise ValueError("camera is too close to the inferred doorway plane")
    camera_side = 1.0 if camera_signed_distance > 0.0 else -1.0

    columns = np.arange(width, dtype=np.float64)
    rows = np.arange(height, dtype=np.float64)
    x_scale = (columns - camera.intrinsics[0, 2]) / camera.intrinsics[0, 0]
    y_scale = -(rows - camera.intrinsics[1, 2]) / camera.intrinsics[1, 1]
    # Only the horizontal coordinates are needed because the doorway normal is horizontal.
    base_xy = camera.forward[:2, None, None]
    base_xy = base_xy + camera.right[:2, None, None] * x_scale[None, None, :]
    base_xy = base_xy + camera.up[:2, None, None] * y_scale[None, :, None]
    point_x = camera.eye_mm[0] + depth_mm.astype(np.float64) * base_xy[0]
    point_y = camera.eye_mm[1] + depth_mm.astype(np.float64) * base_xy[1]
    signed = (point_x - center[0]) * normal[0] + (point_y - center[1]) * normal[1]
    target_side = (depth_mm > 0) & (signed * camera_side < -float(margin_mm))
    rooms, _ = _scene_rooms_and_doors(record["scene_id"])
    target_polygon = rooms[int(record["target_room_id"])].polygon_xy_mm
    inside_target_room = _points_inside_polygon(point_x, point_y, target_polygon)
    verified = target_side & inside_target_room
    return verified, {
        "depth_convention": "camera_z_millimetres",
        "door_plane_center_mm": center.tolist(),
        "door_plane_normal_xy": normal.tolist(),
        "camera_signed_distance_to_plane_mm": camera_signed_distance,
        "target_side_margin_mm": float(margin_mm),
        "observed_point_must_lie_inside_target_room_polygon": True,
        "target_side_pixel_count": int(target_side.sum()),
        "target_room_pixel_count": int(inside_target_room.sum()),
        "joint_verified_pixel_count": int(verified.sum()),
    }


def _points_inside_polygon(x: np.ndarray, y: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized ray-crossing test for an image-sized field of XY points."""
    polygon = np.asarray(polygon, dtype=np.float64)
    inside = np.zeros(x.shape, dtype=bool)
    for index in range(len(polygon)):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % len(polygon)]
        crosses = (y1 > y) != (y2 > y)
        denominator = y2 - y1
        if abs(float(denominator)) < 1e-12:
            continue
        x_at_y = (x2 - x1) * (y - y1) / denominator + x1
        inside ^= crosses & (x < x_at_y)
    return inside


def _structured_visual_evidence(record: dict[str, Any], final_box: list[int]) -> dict[str, Any]:
    semantic = np.asarray(Image.open(record["semantic_path"]))
    x0, y0, x1, y1 = final_box
    crop = semantic[y0:y1, x0:x1]
    if crop.size == 0:
        raise ValueError("empty semantic crop")
    occluding_ids = np.asarray([8, 9, 13, 16, 28], dtype=semantic.dtype)
    occluding_fraction = float(np.isin(crop, occluding_ids).mean())
    floor_fraction = float((crop == 2).mean())
    object_fraction = float(np.isin(crop, np.asarray([3, 4, 5, 6, 7, 10, 12, 14, 15, 17, 24, 25, 32, 34, 35, 39, 40], dtype=semantic.dtype)).mean())
    if occluding_fraction > 0.12:
        raise ValueError(f"door/window/curtain blocks the room view: {occluding_fraction:.3f}")
    if floor_fraction < 0.005 and object_fraction < 0.02:
        raise ValueError(
            f"crop lacks visible room-interior floor/object evidence: floor={floor_fraction:.3f}, object={object_fraction:.3f}"
        )
    return {
        "occluding_door_window_curtain_fraction": occluding_fraction,
        "floor_fraction": floor_fraction,
        "interior_object_fraction": object_fraction,
    }


def _structured_final_visibility(record: dict[str, Any], final_box: list[int]) -> dict[str, Any]:
    instance = np.asarray(Image.open(record["instance_path"]))
    x0, y0, x1, y1 = final_box
    object_id = int(record["object_id"])
    visible_pixels = int((instance[y0:y1, x0:x1] == object_id).sum())
    if visible_pixels <= 5:
        visibility = "unobserved"
    elif visible_pixels >= 30:
        visibility = "partially_visible"
    else:
        raise ValueError(f"ambiguous final target visibility: {visible_pixels} pixels")
    return {
        "visibility": visibility,
        "visible_target_pixels": visible_pixels,
        "source_visibility": record["visibility"],
    }


def _matterport_polygon(record: dict[str, Any]) -> np.ndarray:
    x0, y0, x1, y1 = (float(value) for value in record["crop_box_px"])
    return np.asarray([[x0, y0], [x1 - 1.0, y0], [x1 - 1.0, y1 - 1.0], [x0, y1 - 1.0]])


def _adjust_intrinsics(intrinsics: Iterable[Iterable[float]], box: list[int]) -> list[list[float]]:
    adjusted = np.asarray(intrinsics, dtype=np.float64).copy()
    adjusted[0, 2] -= float(box[0])
    adjusted[1, 2] -= float(box[1])
    return adjusted.tolist()


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _source_images(
    source_root: Path, record: dict[str, Any]
) -> tuple[Path, Path | None, list[int], str | None]:
    if record["dataset"] == "Structured3D":
        return (
            Path(record["rgb_path"]),
            Path(record["depth_path"]),
            [0, 0, int(record["image_width"]), int(record["image_height"])],
            "uint16_millimetres_png",
        )
    files = record["package_files"]
    rgb = source_root / files["full_rgb_audit"]
    depth_relative = files.get("input_depth")
    depth = source_root / depth_relative if depth_relative else None
    return rgb, depth, [int(value) for value in record["crop_box_px"]], "source_metric_npy" if depth else None


def _crop_depth(
    depth_path: Path,
    dataset: str,
    source_box: list[int],
    final_box: list[int],
    output_dir: Path,
) -> tuple[str, list[int]]:
    if dataset == "Structured3D":
        depth = Image.open(depth_path)
        crop = depth.crop(tuple(final_box))
        name = "interior_depth_mm.png"
        crop.save(output_dir / name)
        return name, [crop.height, crop.width]
    depth = np.load(depth_path)
    source_height = source_box[3] - source_box[1]
    source_width = source_box[2] - source_box[0]
    if depth.shape != (source_height, source_width):
        raise ValueError(
            f"Matterport depth shape {depth.shape} does not match consensus crop {(source_height, source_width)}"
        )
    x0 = final_box[0] - source_box[0]
    y0 = final_box[1] - source_box[1]
    x1 = final_box[2] - source_box[0]
    y1 = final_box[3] - source_box[1]
    crop = depth[y0:y1, x0:x1]
    name = "interior_depth_m.npy"
    np.save(output_dir / name, crop)
    return name, [int(crop.shape[0]), int(crop.shape[1])]


def _render_overlay(
    source_rgb: Image.Image,
    polygon: np.ndarray,
    final_box: list[int],
    label: str,
) -> Image.Image:
    overlay = source_rgb.copy()
    draw = ImageDraw.Draw(overlay)
    closed = [tuple(point) for point in polygon] + [tuple(polygon[0])]
    draw.line(closed, fill=(255, 190, 0), width=4)
    draw.rectangle(final_box, outline=(0, 255, 90), width=5)
    font = ImageFont.load_default()
    text_box = draw.textbbox((0, 0), label, font=font)
    text_width = text_box[2] - text_box[0]
    draw.rectangle((0, 0, text_width + 12, 24), fill=(0, 0, 0))
    draw.text((6, 6), label, fill=(255, 255, 255), font=font)
    return overlay


def _area_proxy(record: dict[str, Any]) -> float:
    box = record.get("door_bbox_px") or record["crop_box_px"]
    return float(max(0, box[2] - box[0]) * max(0, box[3] - box[1]))


def _select_pilot(records: list[dict[str, Any]], per_stratum: int) -> list[dict[str, Any]]:
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_doorways: set[str] = set()
    for record in sorted(records, key=lambda row: (row["dataset"], row["visibility"], row["task_id"])):
        if record["doorway_id"] in seen_doorways:
            continue
        seen_doorways.add(record["doorway_id"])
        strata[(record["dataset"], record["visibility"])].append(record)

    selected: list[dict[str, Any]] = []
    selected_doorways: set[str] = set()
    for key in sorted(strata):
        candidates = sorted(strata[key], key=lambda row: (-_area_proxy(row), row["task_id"]))
        if not candidates:
            continue
        # Spread examples over the usable size distribution instead of choosing
        # only the visually easiest, largest openings.
        positions = np.linspace(0, max(0, len(candidates) - 1), per_stratum + 2)[1:-1]
        for position in positions:
            index = int(round(float(position)))
            record = candidates[index]
            if record["doorway_id"] in selected_doorways:
                continue
            selected.append(record)
            selected_doorways.add(record["doorway_id"])
    return selected


def build_pilot(
    source_root: Path,
    output_root: Path,
    per_stratum: int = 2,
    structured_inset_fraction: float = 0.06,
    matterport_inset_fraction: float = 0.02,
    datasets: set[str] | None = None,
    target_side_margin_mm: float = 100.0,
) -> dict[str, Any]:
    _require_slurm()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    observation_root = output_root / "observations"
    observation_root.mkdir()

    manifest_name = "manifest.jsonl" if datasets == {"Structured3D"} else "primary_cross_domain.jsonl"
    records = _read_jsonl(source_root / manifest_name)
    if datasets is not None:
        records = [record for record in records if record["dataset"] in datasets]
    if not records:
        raise ValueError(f"no records remain for requested datasets: {sorted(datasets or [])}")
    candidates = _select_pilot(records, per_stratum * 150)
    pilot_records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    cards: list[tuple[Image.Image, Image.Image, str]] = []
    success_counts: dict[tuple[str, str], int] = defaultdict(int)
    attempted_count = 0
    quota_skipped_count = 0

    for record in candidates:
        if all(
            success_counts[(record["dataset"], visibility)] >= per_stratum
            for visibility in ("partially_visible", "unobserved")
        ):
            break
        attempted_count += 1
        observation_id = _observation_id(record["doorway_id"])
        target_dir = observation_root / observation_id
        target_dir.mkdir()
        try:
            room_entry_evidence = (
                _structured_room_entry_evidence(record)
                if record["dataset"] == "Structured3D"
                else None
            )
            source_rgb_path, source_depth_path, source_box, depth_format = _source_images(source_root, record)
            source_rgb = Image.open(source_rgb_path).convert("RGB")
            if record["dataset"] == "Structured3D":
                outer_polygon = _structured_polygon(record)
                inset = structured_inset_fraction
                full_depth = np.asarray(Image.open(source_depth_path))
                target_side_mask, plane_evidence = _structured_target_side_mask(
                    record, full_depth, target_side_margin_mm
                )
            else:
                outer_polygon = _matterport_polygon(record)
                inset = matterport_inset_fraction
                target_side_mask = None
                plane_evidence = None
            final_box, safe_polygon, cutoff_metrics = _safe_interior_box(
                outer_polygon,
                source_rgb.width,
                source_rgb.height,
                inset,
                inclusion_mask=target_side_mask,
            )
            safe_x0 = float(safe_polygon[:, 0].min())
            safe_y0 = float(safe_polygon[:, 1].min())
            safe_x1 = float(safe_polygon[:, 0].max())
            safe_y1 = float(safe_polygon[:, 1].max())
            safe_width = max(1.0, safe_x1 - safe_x0)
            safe_height = max(1.0, safe_y1 - safe_y0)
            if (final_box[2] - final_box[0]) / safe_width < 0.30:
                raise ValueError("depth-verified crop is too narrow relative to the doorway")
            if (final_box[3] - final_box[1]) / safe_height < 0.40:
                raise ValueError("depth-verified crop is too short relative to the doorway")
            if (safe_y1 - final_box[3]) / safe_height > 0.20:
                raise ValueError("depth-verified crop does not reach the lower doorway/floor region")
            visual_evidence = (
                _structured_visual_evidence(record, final_box)
                if record["dataset"] == "Structured3D"
                else None
            )
            final_visibility = (
                _structured_final_visibility(record, final_box)
                if record["dataset"] == "Structured3D"
                else {
                    "visibility": record["visibility"],
                    "source_visibility": record["visibility"],
                }
            )
            stratum = (record["dataset"], final_visibility["visibility"])
            if success_counts[stratum] >= per_stratum:
                shutil.rmtree(target_dir, ignore_errors=True)
                quota_skipped_count += 1
                continue
            interior = source_rgb.crop(tuple(final_box))
            interior.save(target_dir / "interior_rgb.png")
            overlay = _render_overlay(
                source_rgb,
                safe_polygon,
                final_box,
                f"{observation_id} | {record['dataset']} | {record['visibility']}",
            )
            overlay.save(target_dir / "cutoff_overlay.png")

            depth_file = None
            depth_shape = None
            if source_depth_path is not None and source_depth_path.is_file():
                depth_file, depth_shape = _crop_depth(
                    source_depth_path,
                    record["dataset"],
                    source_box,
                    final_box,
                    target_dir,
                )

            metadata = {
                "schema_version": 2,
                "observation_id": observation_id,
                "source_doorway_id": record["doorway_id"],
                "source_task_id": record["task_id"],
                "dataset": record["dataset"],
                "scene_id": record["scene_id"],
                "review_query": {
                    "target_class": record["target_class"],
                    "visibility": final_visibility["visibility"],
                },
                "visibility_evidence": final_visibility,
                "cutoff_policy": {
                    "outer_evidence": (
                        "projected_3d_door_convex_hull"
                        if record["dataset"] == "Structured3D"
                        else "three_reviewer_consensus_aperture_rectangle"
                    ),
                    "inset_fraction": inset,
                    "final_shape": "largest_axis_aligned_rectangle_fully_inside_inset_aperture",
                    "source_side_surround_pixels_allowed": False,
                    "native_resolution_lossless": True,
                    "target_side_depth_required": record["dataset"] == "Structured3D",
                },
                "door_plane_evidence": plane_evidence,
                "room_entry_evidence": room_entry_evidence,
                "visual_interior_evidence": visual_evidence,
                "cutoff_metrics": cutoff_metrics,
                "source_image_size": [source_rgb.width, source_rgb.height],
                "outer_aperture_polygon_px": outer_polygon.tolist(),
                "safe_aperture_polygon_px": safe_polygon.tolist(),
                "interior_crop_box_px": final_box,
                "interior_image_size": [interior.width, interior.height],
                "camera_intrinsics_full": record["camera_intrinsics"],
                "camera_intrinsics_interior": _adjust_intrinsics(record["camera_intrinsics"], final_box),
                "camera_to_world": record.get("camera_to_world"),
                "depth_format": depth_format,
                "depth_shape": depth_shape,
                "files": {
                    "interior_rgb": f"observations/{observation_id}/interior_rgb.png",
                    "cutoff_overlay": f"observations/{observation_id}/cutoff_overlay.png",
                    **(
                        {"interior_depth": f"observations/{observation_id}/{depth_file}"}
                        if depth_file
                        else {}
                    ),
                },
            }
            _write_json(target_dir / "observation.json", metadata)
            pilot_records.append(metadata)
            cards.append((overlay, interior, observation_id))
            success_counts[stratum] += 1
        except Exception as exc:
            shutil.rmtree(target_dir, ignore_errors=True)
            failures.append(
                {
                    "task_id": record["task_id"],
                    "doorway_id": record["doorway_id"],
                    "dataset": record["dataset"],
                    "visibility": record["visibility"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    with (output_root / "manifest.jsonl").open("w") as stream:
        for record in pilot_records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    with (output_root / "failures.jsonl").open("w") as stream:
        for failure in failures:
            stream.write(json.dumps(failure, sort_keys=True) + "\n")

    if cards:
        cell_width, cell_height = 640, 320
        canvas = Image.new("RGB", (cell_width * 2, cell_height * len(cards)), (20, 20, 20))
        for row_index, (overlay, interior, observation_id) in enumerate(cards):
            left = overlay.copy()
            left.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
            right = interior.copy()
            right.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
            left_x = (cell_width - left.width) // 2
            right_x = cell_width + (cell_width - right.width) // 2
            y = row_index * cell_height
            canvas.paste(left, (left_x, y + (cell_height - left.height) // 2))
            canvas.paste(right, (right_x, y + (cell_height - right.height) // 2))
            ImageDraw.Draw(canvas).text(
                (right_x + 4, y + 4), observation_id, fill=(255, 255, 255), font=ImageFont.load_default()
            )
        canvas.save(output_root / "review_montage.jpg", quality=94, subsampling=0)

    summary = {
        "schema_version": 2,
        "source_root": str(source_root),
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "requested_per_dataset_visibility_stratum": per_stratum,
        "candidate_count": len(candidates),
        "attempted_count": attempted_count,
        "quota_skipped_count": quota_skipped_count,
        "materialized_count": len(pilot_records),
        "failure_count": len(failures),
        "depth_count": sum("interior_depth" in row["files"] for row in pilot_records),
        "dataset_counts": {
            dataset: sum(row["dataset"] == dataset for row in pilot_records)
            for dataset in sorted({row["dataset"] for row in pilot_records})
        },
        "visibility_counts": {
            visibility: sum(row["review_query"]["visibility"] == visibility for row in pilot_records)
            for visibility in ("partially_visible", "unobserved")
        },
    }
    _write_json(output_root / "summary.json", summary)
    (output_root / "README.md").write_text(
        "# Doorway-interior cutoff pilot\n\n"
        "`interior_rgb.png` is the proposed benchmark observation: a lossless native-resolution rectangle "
        "lying fully inside an inset aperture. Yellow in each overlay is the inset aperture polygon; green is "
        "the final maximal safe rectangle. No source-side wall or doorway surround outside the yellow boundary "
        "is permitted in the final image. Walls and objects inside the target room are intentionally retained.\n"
    )
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build a reviewable sharp doorway-interior pilot")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--structured-inset-fraction", type=float, default=0.06)
    parser.add_argument("--matterport-inset-fraction", type=float, default=0.02)
    parser.add_argument("--target-side-margin-mm", type=float, default=100.0)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=("Structured3D", "Matterport3D"),
        help="limit the pilot to one or more sources; repeat to select both",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build_pilot(
                source_root=args.source_root,
                output_root=args.output,
                per_stratum=args.per_stratum,
                structured_inset_fraction=args.structured_inset_fraction,
                matterport_inset_fraction=args.matterport_inset_fraction,
                datasets=set(args.dataset) if args.dataset else None,
                target_side_margin_mm=args.target_side_margin_mm,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
