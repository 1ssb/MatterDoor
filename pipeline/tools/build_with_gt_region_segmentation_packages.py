#!/usr/bin/env python3
"""Build all with_GT packages with full target-region GT point clouds.

This intentionally starts from every source package, not from a strict audit
subset.  For each package it resolves the benchmark task, finds the target
Matterport region segmentation, converts the full region mesh vertices into the
same review handoff frame used by GT_package point clouds, and verifies that
the annotated target object has non-empty mesh support inside that region.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

Point = tuple[float, float, float]

PLY_TYPES: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "uchar": ("B", 1),
    "int8": ("b", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "ushort": ("H", 2),
    "int16": ("h", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "uint": ("I", 4),
    "int32": ("i", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}

GT_OVERRIDES = {
    "mesh_oriented.ply",
    "GT_target_object_point_cloud.ply",
    "GT_target_object_bbox.ply",
    "GT_target_object_points_and_bbox.ply",
    "GT_target_object_metadata.json",
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def read_ply_header(f: Any) -> tuple[str, list[dict[str, Any]]]:
    first = f.readline()
    if first.strip() != b"ply":
        return "", []
    fmt = "ascii"
    elements: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    while True:
        raw = f.readline()
        if not raw:
            return "", []
        line = raw.decode("ascii", errors="replace").strip()
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) >= 3:
            try:
                count = int(parts[2])
            except ValueError:
                count = 0
            current = {"name": parts[1], "count": count, "properties": []}
            elements.append(current)
        elif parts[0] == "property" and current is not None:
            props = current["properties"]
            if len(parts) >= 5 and parts[1] == "list":
                props.append(("list", parts[2], parts[3], parts[4]))
            elif len(parts) >= 3:
                props.append(("scalar", parts[1], parts[2]))
        elif line == "end_header":
            return fmt, elements


def scalar_layout(properties: list[tuple[str, ...]]) -> tuple[str, int, list[str]] | None:
    fmt_parts: list[str] = []
    names: list[str] = []
    stride = 0
    for prop in properties:
        if not prop or prop[0] != "scalar" or len(prop) < 3:
            return None
        type_name = prop[1]
        if type_name not in PLY_TYPES:
            return None
        code, width = PLY_TYPES[type_name]
        fmt_parts.append(code)
        stride += width
        names.append(prop[2])
    return "<" + "".join(fmt_parts), stride, names


def read_ascii_vertices(f: Any, elements: list[dict[str, Any]]) -> list[Point]:
    for element in elements:
        count = int(element.get("count", 0))
        if element.get("name") != "vertex":
            for _ in range(count):
                if not f.readline():
                    return []
            continue
        names = [prop[2] for prop in element.get("properties", []) if len(prop) >= 3 and prop[0] == "scalar"]
        try:
            x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
        except ValueError:
            return []
        points: list[Point] = []
        needed = max(x_idx, y_idx, z_idx)
        for _ in range(count):
            raw = f.readline()
            if not raw:
                break
            fields = raw.decode("ascii", errors="replace").split()
            if len(fields) <= needed:
                continue
            try:
                point = (float(fields[x_idx]), float(fields[y_idx]), float(fields[z_idx]))
            except ValueError:
                continue
            if all(math.isfinite(v) for v in point):
                points.append(point)
        return points
    return []


def read_binary_vertices(f: Any, elements: list[dict[str, Any]]) -> list[Point]:
    for element in elements:
        count = int(element.get("count", 0))
        layout = scalar_layout(element.get("properties", []))
        if element.get("name") != "vertex":
            if layout is None:
                return []
            _fmt, stride, _names = layout
            f.seek(stride * count, os.SEEK_CUR)
            continue
        if layout is None:
            return []
        struct_fmt, stride, names = layout
        try:
            x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
        except ValueError:
            return []
        points: list[Point] = []
        for _ in range(count):
            row = f.read(stride)
            if len(row) != stride:
                break
            values = struct.unpack(struct_fmt, row)
            point = (float(values[x_idx]), float(values[y_idx]), float(values[z_idx]))
            if all(math.isfinite(v) for v in point):
                points.append(point)
        return points
    return []


def read_xyz_ply(path: Path) -> list[Point]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        fmt, elements = read_ply_header(f)
        if fmt == "ascii":
            return read_ascii_vertices(f, elements)
        if fmt == "binary_little_endian":
            return read_binary_vertices(f, elements)
    return []


def write_xyz_ply_atomic(path: Path, points: list[Point]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("end_header\n")
            for x, y, z in points:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def rel_symlink_target(link_path: Path, target_path: Path) -> str:
    return os.path.relpath(target_path.resolve(), start=link_path.parent.resolve())


def ensure_symlink(source: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        existing = (dest.parent / os.readlink(dest)).resolve()
        return "exists" if existing == source.resolve() else "conflict_symlink"
    if dest.exists():
        return "exists_path"
    dest.symlink_to(rel_symlink_target(dest, source), target_is_directory=source.is_dir())
    return "linked"


def point_from_list(value: Any) -> Point | None:
    if not isinstance(value, list) or len(value) < 3:
        return None
    try:
        point = (float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, ValueError):
        return None
    return point if all(math.isfinite(v) for v in point) else None


def matrix4(value: Any) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    out: list[list[float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 4:
            return None
        try:
            out.append([float(v) for v in row])
        except (TypeError, ValueError):
            return None
    return out


def transform_point(matrix: list[list[float]], point: Point) -> Point:
    x, y, z = point
    return (
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z + matrix[0][3],
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z + matrix[1][3],
        matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z + matrix[2][3],
    )


def floor_to_review(point: Point) -> Point:
    x, y, z = point
    return (x, -z, y)


def world_to_floor(point: Point, world_to_camera: list[list[float]], floor_from_camera: list[list[float]]) -> Point:
    return transform_point(floor_from_camera, transform_point(world_to_camera, point))


def world_to_review(point: Point, world_to_camera: list[list[float]], floor_from_camera: list[list[float]]) -> Point:
    return floor_to_review(world_to_floor(point, world_to_camera, floor_from_camera))


def camera_to_review(point: Point, floor_from_camera: list[list[float]]) -> Point:
    return floor_to_review(transform_point(floor_from_camera, point))


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Point, b: Point) -> Point:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def normalize(v: Point) -> Point | None:
    norm = math.sqrt(dot(v, v))
    if norm <= 1e-12:
        return None
    return (v[0] / norm, v[1] / norm, v[2] / norm)


def extract_object_cloud_obb(mesh_points: list[Point], obj: dict[str, Any], tolerance_m: float) -> list[Point]:
    center = point_from_list(obj.get("obb_center"))
    axis1_raw = point_from_list(obj.get("obb_axis1"))
    axis2_raw = point_from_list(obj.get("obb_axis2"))
    size = point_from_list(obj.get("obb_size"))
    axis1 = normalize(axis1_raw) if axis1_raw else None
    axis2 = normalize(axis2_raw) if axis2_raw else None
    if center is None or axis1 is None or axis2 is None or size is None:
        return []
    axis3 = normalize(cross(axis1, axis2))
    if axis3 is None:
        return []
    half = (abs(size[0]) / 2.0 + tolerance_m, abs(size[1]) / 2.0 + tolerance_m, abs(size[2]) / 2.0 + tolerance_m)
    out: list[Point] = []
    for point in mesh_points:
        diff = (point[0] - center[0], point[1] - center[1], point[2] - center[2])
        if abs(dot(diff, axis1)) <= half[0] and abs(dot(diff, axis2)) <= half[1] and abs(dot(diff, axis3)) <= half[2]:
            out.append(point)
    return out


def downsample(points: list[Point], max_points: int) -> list[Point]:
    if max_points <= 0 or len(points) <= max_points:
        return points
    step = math.ceil(len(points) / max_points)
    return points[::step][:max_points]


def point_distance(a: Point, b: Point) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def nearest_region_stats(points: list[Point], region: list[Point], voxel_size: float, hit_threshold_m: float) -> dict[str, float | int]:
    if not points or not region or voxel_size <= 0:
        return {
            "target_region_nearest_hit_fraction": 0.0,
            "target_region_nearest_median_m": -1.0,
            "target_region_nearest_max_m": -1.0,
            "target_region_nearest_checked": 0,
        }
    inv = 1.0 / voxel_size
    grid: dict[tuple[int, int, int], list[Point]] = {}
    for point in region:
        key = (math.floor(point[0] * inv), math.floor(point[1] * inv), math.floor(point[2] * inv))
        grid.setdefault(key, []).append(point)
    distances: list[float] = []
    for point in points:
        base = (math.floor(point[0] * inv), math.floor(point[1] * inv), math.floor(point[2] * inv))
        best = float("inf")
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for candidate in grid.get((base[0] + dx, base[1] + dy, base[2] + dz), []):
                        dist = point_distance(point, candidate)
                        if dist < best:
                            best = dist
        if math.isfinite(best):
            distances.append(best)
    if not distances:
        return {
            "target_region_nearest_hit_fraction": 0.0,
            "target_region_nearest_median_m": -1.0,
            "target_region_nearest_max_m": -1.0,
            "target_region_nearest_checked": 0,
        }
    distances.sort()
    hits = sum(1 for dist in distances if dist <= hit_threshold_m)
    return {
        "target_region_nearest_hit_fraction": hits / len(distances),
        "target_region_nearest_median_m": distances[len(distances) // 2],
        "target_region_nearest_max_m": max(distances),
        "target_region_nearest_checked": len(distances),
    }


def bbox_edge_points(corners: list[Point], samples_per_edge: int) -> list[Point]:
    if len(corners) != 8:
        return []
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    out: list[Point] = []
    n = max(2, samples_per_edge)
    for a_idx, b_idx in edges:
        a = corners[a_idx]
        b = corners[b_idx]
        for i in range(n):
            t = i / (n - 1)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t))
    return out


def package_dirs(source_root: Path) -> list[Path]:
    return sorted(path for path in source_root.iterdir() if path.is_dir())


def package_crop_id(source_pkg: Path) -> str:
    index = load_json(source_pkg / "metadata" / "final_package_index.json")
    if index.get("crop_full_id"):
        return str(index["crop_full_id"])
    details = load_json(source_pkg / "metadata" / "GT_task_benchmark_details.json")
    return str(details.get("image_id") or "")


def target_region_id(task: dict[str, Any], target: dict[str, Any]) -> int | None:
    room = task.get("room") if isinstance(task.get("room"), dict) else {}
    for value in (room.get("target_room_id"), target.get("region_id")):
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def find_house_object(house: dict[str, Any], object_id: Any) -> dict[str, Any]:
    objects = house.get("objects") if isinstance(house.get("objects"), list) else []
    for obj in objects:
        if obj.get("id") == object_id:
            return obj
    return {}


def task_object_ply_path(args: argparse.Namespace, crop_id: str, task_id: str) -> Path:
    return args.benchmark_gt_root / crop_id / "tasks" / f"{task_id}_object.ply"


def object_id_from_task_id(task_id: str) -> int | None:
    if "__obj" not in task_id:
        return None
    tail = task_id.rsplit("__obj", 1)[1]
    digits = ""
    for char in tail:
        if char.isdigit():
            digits += char
        else:
            break
    return int(digits) if digits else None


def int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def preferred_floor_from_camera(package_camera: dict[str, Any], benchmark_camera: dict[str, Any]) -> list[list[float]] | None:
    projected = package_camera.get("camera0_to_gt_floor_projected_transform")
    if isinstance(projected, dict):
        matrix = matrix4(projected.get("T_gt_floor_from_camera0"))
        if matrix is not None:
            return matrix
    final_floor = package_camera.get("final_perpendicular_projection_onto_gt_floor")
    if isinstance(final_floor, dict):
        matrix = matrix4(final_floor.get("T_floor_from_camera"))
        if matrix is not None:
            return matrix
    matrix = matrix4(package_camera.get("T_floor_from_camera"))
    if matrix is not None:
        return matrix
    return matrix4(benchmark_camera.get("T_floor_from_camera"))


def build_gt_products(source_pkg: Path, args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, list[Point]]]:
    crop_id = package_crop_id(source_pkg)
    task_id = source_pkg.name
    benchmark_camera = load_json(args.benchmark_gt_root / crop_id / "camera.json")
    package_camera = load_json(source_pkg / "metadata" / "GT_camera.json")
    task = load_json(args.benchmark_gt_root / crop_id / "tasks" / f"{task_id}.json")
    source_details = load_json(source_pkg / "metadata" / "GT_task_benchmark_details.json")
    source_gt_meta = load_json(source_pkg / "GT_package" / "GT_target_object_metadata.json")
    meta_target = source_gt_meta.get("target_object") if isinstance(source_gt_meta.get("target_object"), dict) else {}
    target = task.get("target_object") if isinstance(task.get("target_object"), dict) else {}
    if not target:
        target = meta_target or source_details
    building_id = str(package_camera.get("building_id") or benchmark_camera.get("building_id") or source_details.get("building_id") or "")
    house = load_json(args.house_root / f"{building_id}.json")
    object_id = target.get("object_id") or source_details.get("object_id") or meta_target.get("object_id") or object_id_from_task_id(task_id)
    target_obj = find_house_object(house, object_id)
    region_id = target_region_id(task, target)
    for candidate_region in (target.get("target_room_id"), source_details.get("target_room_id"), meta_target.get("target_room_id"), target_obj.get("region_id")):
        if region_id is not None:
            break
        region_id = int_or_none(candidate_region)
    if region_id is None:
        raise ValueError(f"missing target region for {task_id}")
    region_mesh_path = args.mesh_root / building_id / "region_segmentations" / f"region{region_id}.ply"
    world_to_camera = matrix4(package_camera.get("T_world_to_camera")) or matrix4(benchmark_camera.get("T_world_to_camera"))
    floor_from_camera = preferred_floor_from_camera(package_camera, benchmark_camera)
    if world_to_camera is None or floor_from_camera is None:
        raise ValueError(f"missing camera/floor transforms for {task_id}")
    region_world = read_xyz_ply(region_mesh_path)
    if not region_world:
        raise ValueError(f"empty/missing region mesh: {region_mesh_path}")

    region_review_all = [world_to_review(point, world_to_camera, floor_from_camera) for point in region_world]
    region_review = downsample(region_review_all, args.max_region_points)
    object_world = extract_object_cloud_obb(region_world, target_obj, args.object_obb_tolerance_m) if target_obj else []
    object_from_region_obb_review = [world_to_review(point, world_to_camera, floor_from_camera) for point in object_world]
    object_source_path = task_object_ply_path(args, crop_id, task_id)
    object_camera = read_xyz_ply(object_source_path)
    source_object_review_path = source_pkg / "GT_package" / "GT_target_object_point_cloud.ply"
    source_object_review = read_xyz_ply(source_object_review_path) if not object_camera else []
    if object_camera:
        object_source_kind = "benchmark_task_object_camera_ply"
        object_review_all = [camera_to_review(point, floor_from_camera) for point in object_camera]
        object_source_path_for_meta = object_source_path
    elif source_object_review:
        object_source_kind = "source_package_review_gt_object_ply"
        object_review_all = source_object_review
        object_source_path_for_meta = source_object_review_path
    else:
        object_source_kind = "region_obb_vertices"
        object_review_all = object_from_region_obb_review
        object_source_path_for_meta = region_mesh_path
    object_review = downsample(object_review_all, args.max_target_points)
    nearest_stats = nearest_region_stats(
        object_review,
        region_review_all,
        args.region_nearest_voxel_m,
        args.region_nearest_hit_threshold_m,
    )

    bbox_corners_camera = [point_from_list(point) for point in target.get("obb_corners_camera", [])]
    bbox_corners_review: list[Point] = []
    if len(bbox_corners_camera) == 8 and all(point is not None for point in bbox_corners_camera):
        bbox_corners_review = [floor_to_review(transform_point(floor_from_camera, point)) for point in bbox_corners_camera if point is not None]
    bbox_review = bbox_edge_points(bbox_corners_review, args.bbox_edge_samples)
    bbox_source_kind = "task_obb_corners_camera" if bbox_review else "source_package_review_bbox_ply"
    if not bbox_review:
        bbox_review = read_xyz_ply(source_pkg / "GT_package" / "GT_target_object_bbox.ply")

    target_obj_region = None
    if target_obj.get("region_id") is not None:
        try:
            target_obj_region = int(target_obj["region_id"])
        except (TypeError, ValueError):
            target_obj_region = None
    object_region_matches = target_obj_region == region_id
    status = "ok"
    failures: list[str] = []
    if not object_region_matches:
        failures.append("target_object_region_mismatch")
    if not object_review:
        failures.append("empty_target_object_mesh_support")
    if not bbox_review:
        failures.append("empty_target_bbox")
    if failures:
        status = ",".join(failures)

    products = {
        "mesh_oriented.ply": region_review,
        "GT_target_object_point_cloud.ply": object_review,
        "GT_target_object_bbox.ply": bbox_review,
        "GT_target_object_points_and_bbox.ply": object_review + bbox_review,
    }
    meta = {
        "task_id": task_id,
        "crop_full_id": crop_id,
        "building_id": building_id,
        "target_region_id": region_id,
        "target_object_id": object_id,
        "target_object_region_id": target_obj_region,
        "target_object_region_matches": object_region_matches,
        "source_region_mesh": str(region_mesh_path),
        "coordinate_frame": "review_handoff_frame",
        "source_coordinate_frame": "matterport_region_segmentation_world_to_package_floor_to_review",
        "mesh_oriented_policy": "full_target_region_segmentation_vertices_as_point_cloud_no_frustum_or_search_volume_cut",
        "object_cut_policy": "prefer_benchmark_task_object_ply_with_region_obb_support_diagnostic",
        "target_object_source": object_source_kind,
        "target_object_source_path": str(object_source_path_for_meta),
        "target_bbox_source": bbox_source_kind,
        "object_obb_tolerance_m": float(args.object_obb_tolerance_m),
        "n_region_mesh_world": len(region_world),
        "n_region_points_before_cap": len(region_review_all),
        "n_region_points": len(region_review),
        "n_target_object_points_from_region_obb": len(object_from_region_obb_review),
        "n_target_object_points_from_task_object_ply": len(object_camera),
        "n_target_object_points_from_source_package": len(source_object_review),
        "n_target_object_points_before_cap": len(object_review_all),
        "n_target_object_points": len(object_review),
        "n_target_bbox_points": len(bbox_review),
        **nearest_stats,
        "status": status,
        "failures": failures,
        "target_object": target,
        "house_object": target_obj,
    }
    return meta, products


def materialize_package(source_pkg: Path, dest_pkg: Path, args: argparse.Namespace) -> dict[str, Any]:
    dest_pkg.mkdir(parents=True, exist_ok=True)
    for child in source_pkg.iterdir():
        if child.name == "GT_package":
            continue
        status = ensure_symlink(child, dest_pkg / child.name)
        if status.startswith("conflict"):
            raise ValueError(f"cannot link {child} -> {dest_pkg / child.name}: {status}")

    gt_out = dest_pkg / "GT_package"
    gt_out.mkdir(parents=True, exist_ok=True)
    source_gt = source_pkg / "GT_package"
    for child in source_gt.iterdir():
        if child.name in GT_OVERRIDES:
            continue
        status = ensure_symlink(child, gt_out / child.name)
        if status.startswith("conflict"):
            raise ValueError(f"cannot link {child} -> {gt_out / child.name}: {status}")

    meta, products = build_gt_products(source_pkg, args)
    for name, points in products.items():
        write_xyz_ply_atomic(gt_out / name, points)
    (gt_out / "GT_target_object_metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (dest_pkg / "region_segmentation_package_metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "package": source_pkg.name,
        "source_path": str(source_pkg),
        "dest_path": str(dest_pkg),
        "status": meta["status"],
        "failures": ";".join(meta["failures"]),
        "building_id": meta["building_id"],
        "target_region_id": meta["target_region_id"],
        "target_object_id": meta["target_object_id"],
        "target_object_region_id": meta["target_object_region_id"],
        "target_object_region_matches": meta["target_object_region_matches"],
        "source_region_mesh": meta["source_region_mesh"],
        "n_region_mesh_world": meta["n_region_mesh_world"],
        "n_region_points": meta["n_region_points"],
        "n_target_object_points_from_region_obb": meta["n_target_object_points_from_region_obb"],
        "n_target_object_points_from_task_object_ply": meta["n_target_object_points_from_task_object_ply"],
        "n_target_object_points_from_source_package": meta["n_target_object_points_from_source_package"],
        "n_target_object_points": meta["n_target_object_points"],
        "n_target_bbox_points": meta["n_target_bbox_points"],
        "target_object_source": meta["target_object_source"],
        "target_region_nearest_hit_fraction": meta["target_region_nearest_hit_fraction"],
        "target_region_nearest_median_m": meta["target_region_nearest_median_m"],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}) if rows else ["package"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("shared/packages/with_GT"))
    parser.add_argument("--out-root", type=Path, default=Path("shared/packages/with_GT_region_full_184"))
    parser.add_argument("--benchmark-gt-root", type=Path, default=Path("benchmark/data/gt_package"))
    parser.add_argument("--house-root", type=Path, default=Path("benchmark/data/houses"))
    parser.add_argument("--mesh-root", type=Path, default=Path("benchmark/data/meshes"))
    parser.add_argument("--manifest", type=Path, default=Path("shared/with_gt_region_full_184_manifest.csv"))
    parser.add_argument("--max-region-points", type=int, default=350000)
    parser.add_argument("--max-target-points", type=int, default=50000)
    parser.add_argument("--bbox-edge-samples", type=int, default=32)
    parser.add_argument("--object-obb-tolerance-m", type=float, default=0.02)
    parser.add_argument("--region-nearest-voxel-m", type=float, default=0.08)
    parser.add_argument("--region-nearest-hit-threshold-m", type=float, default=0.08)
    parser.add_argument("--limit-packages", type=int, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    packages = package_dirs(args.source_root)
    if args.limit_packages is not None:
        packages = packages[: args.limit_packages]
    args.out_root.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, Any]] = []
    print(f"[region-package] start packages={len(packages)} out_root={args.out_root}", flush=True)
    for index, source_pkg in enumerate(packages, start=1):
        try:
            record = materialize_package(source_pkg, args.out_root / source_pkg.name, args)
        except Exception as exc:
            record = {"package": source_pkg.name, "status": "error", "error": str(exc)}
        out_rows.append(record)
        print(
            f"[region-package] {index}/{len(packages)} {record['status']} {source_pkg.name} "
            f"region={record.get('n_region_points', 0)} object={record.get('n_target_object_points', 0)}",
            flush=True,
        )
    write_csv(args.manifest, out_rows)
    failures = [row for row in out_rows if row.get("status") != "ok"]
    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_root": str(args.source_root),
        "out_root": str(args.out_root),
        "manifest": str(args.manifest),
        "n_total": len(out_rows),
        "n_ok": len(out_rows) - len(failures),
        "n_fail": len(failures),
    }
    (args.out_root / "region_full_184_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[region-package] done {json.dumps(summary, sort_keys=True)}", flush=True)
    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
