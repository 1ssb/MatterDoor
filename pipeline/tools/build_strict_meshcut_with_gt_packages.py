#!/usr/bin/env python3
"""Build strict with_GT packages with house-mesh-cut GT context.

For each accepted package from a point-cloud audit manifest, this creates a new
package directory whose non-GT material links back to the source package, while
GT_package contains real mesh-derived products:

- mesh_oriented.ply: house region mesh cut to the package search/shared volume,
  transformed world -> camera -> floor -> review frame.
- GT_target_object_point_cloud.ply: target object mesh vertices cut from the
  house mesh by the house object OBB, transformed to review frame.
- GT_target_object_bbox.ply: actual task 3D bbox edges transformed to review.
- GT_target_object_points_and_bbox.ply: object points plus bbox vertices.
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


def read_audit_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_count(row: dict[str, str], key: str) -> int:
    try:
        return int(float(row.get(key) or 0))
    except ValueError:
        return 0


def accepted_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    required = [
        "mesh_vertices",
        "floor_vertices",
        "target_vertices",
        "target_bbox_vertices",
        "target_with_bbox_vertices",
        "gt_observation_vertices",
    ]
    return [
        row
        for row in rows
        if row.get("status") == "ok" and not row.get("failures") and all(parse_count(row, key) > 0 for key in required)
    ]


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


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Point, b: Point) -> Point:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def normalize(v: Point) -> Point | None:
    norm = math.sqrt(dot(v, v))
    if norm <= 1e-12:
        return None
    return (v[0] / norm, v[1] / norm, v[2] / norm)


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


def world_to_review(point: Point, world_to_camera: list[list[float]], floor_from_camera: list[list[float]]) -> Point:
    camera = transform_point(world_to_camera, point)
    floor = transform_point(floor_from_camera, camera)
    return floor_to_review(floor)


def point_in_polygon_xz(x: float, z: float, polygon: list[list[float]]) -> bool:
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, zi = float(polygon[i][0]), float(polygon[i][1])
        xj, zj = float(polygon[j][0]), float(polygon[j][1])
        intersects = (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / ((zj - zi) or 1e-12) + xi
        if intersects:
            inside = not inside
        j = i
    return inside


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


def package_crop_id(source_pkg: Path) -> str:
    index = load_json(source_pkg / "metadata" / "final_package_index.json")
    return str(index.get("crop_full_id") or "")


def find_target_object(house: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    target = task.get("target_object") if isinstance(task.get("target_object"), dict) else {}
    target_id = target.get("object_id")
    objects = house.get("objects") if isinstance(house.get("objects"), list) else []
    for obj in objects:
        if obj.get("id") == target_id:
            return obj
    return {}


def build_gt_products(source_pkg: Path, args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, list[Point]]]:
    crop_id = package_crop_id(source_pkg)
    task_id = source_pkg.name
    cam = load_json(args.benchmark_gt_root / crop_id / "camera.json")
    task = load_json(args.benchmark_gt_root / crop_id / "tasks" / f"{task_id}.json")
    building_id = str(cam.get("building_id") or "")
    house = load_json(args.house_root / f"{building_id}.json")
    target = task.get("target_object") if isinstance(task.get("target_object"), dict) else {}
    region_id = int((task.get("room") or {}).get("target_room_id") or target.get("region_id"))
    mesh_path = args.mesh_root / building_id / "region_segmentations" / f"region{region_id}.ply"
    world_to_camera = matrix4(cam.get("T_world_to_camera"))
    floor_from_camera = matrix4(cam.get("T_floor_from_camera"))
    search = load_json(source_pkg / "search_volume.json")
    polygon = search.get("polygon_xz") or (search.get("frustum_constraint") or {}).get("relaxed_constraint_polygon_xz")
    aabb = search.get("aabb") or search.get("belief_aabb") or {}
    min_xyz = aabb.get("min_xyz") or [float("-inf"), 0.0, float("-inf")]
    max_xyz = aabb.get("max_xyz") or [float("inf"), search.get("ceiling_m", 3.0), float("inf")]
    if world_to_camera is None or floor_from_camera is None:
        raise ValueError(f"missing camera transforms for {task_id}")
    if not isinstance(polygon, list):
        raise ValueError(f"missing search-volume polygon for {task_id}")
    mesh_world = read_xyz_ply(mesh_path)
    if not mesh_world:
        raise ValueError(f"empty/missing region mesh: {mesh_path}")

    mesh_review: list[Point] = []
    mesh_floor_count = 0
    margin = args.volume_margin_m
    for point_world in mesh_world:
        camera = transform_point(world_to_camera, point_world)
        floor = transform_point(floor_from_camera, camera)
        if not (float(min_xyz[1]) - margin <= floor[1] <= float(max_xyz[1]) + margin):
            continue
        if not (float(min_xyz[0]) - margin <= floor[0] <= float(max_xyz[0]) + margin):
            continue
        if not (float(min_xyz[2]) - margin <= floor[2] <= float(max_xyz[2]) + margin):
            continue
        if not point_in_polygon_xz(floor[0], floor[2], polygon):
            continue
        mesh_floor_count += 1
        mesh_review.append(floor_to_review(floor))

    target_obj = find_target_object(house, task)
    target_world = extract_object_cloud_obb(mesh_world, target_obj, args.object_obb_tolerance_m)
    target_review = [world_to_review(point, world_to_camera, floor_from_camera) for point in target_world]

    bbox_corners_camera = [point_from_list(point) for point in target.get("obb_corners_camera", [])]
    bbox_corners_review = []
    if all(point is not None for point in bbox_corners_camera) and len(bbox_corners_camera) == 8:
        bbox_corners_review = [floor_to_review(transform_point(floor_from_camera, point)) for point in bbox_corners_camera if point]
    bbox_review = bbox_edge_points(bbox_corners_review, args.bbox_edge_samples)

    mesh_review = downsample(mesh_review, args.max_mesh_points)
    target_review = downsample(target_review, args.max_target_points)
    products = {
        "mesh_oriented.ply": mesh_review,
        "GT_target_object_point_cloud.ply": target_review,
        "GT_target_object_bbox.ply": bbox_review,
        "GT_target_object_points_and_bbox.ply": target_review + bbox_review,
    }
    meta = {
        "task_id": task_id,
        "crop_full_id": crop_id,
        "building_id": building_id,
        "target_region_id": region_id,
        "source_region_mesh": str(mesh_path),
        "coordinate_frame": "review_handoff_frame",
        "source_coordinate_frame": "house_world_to_camera_to_floor",
        "mesh_cut_policy": "house_region_mesh_vertices_inside_package_search_volume_polygon_xz_and_y_bounds",
        "volume_margin_m": float(args.volume_margin_m),
        "object_cut_policy": "house_region_mesh_vertices_inside_target_object_obb",
        "object_obb_tolerance_m": float(args.object_obb_tolerance_m),
        "n_region_mesh_world": len(mesh_world),
        "n_mesh_points_before_cap": mesh_floor_count,
        "n_mesh_points": len(mesh_review),
        "n_target_object_points": len(target_review),
        "n_target_bbox_points": len(bbox_review),
        "target_object": target,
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
    (dest_pkg / "meshcut_package_metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "package": source_pkg.name,
        "source_path": str(source_pkg),
        "dest_path": str(dest_pkg),
        **{key: value for key, value in meta.items() if key.startswith("n_")},
        "source_region_mesh": meta["source_region_mesh"],
        "status": "ok" if products["mesh_oriented.ply"] and products["GT_target_object_point_cloud.ply"] and products["GT_target_object_bbox.ply"] else "empty_product",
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
    parser.add_argument("--audit-manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path("shared/packages/with_GT"))
    parser.add_argument("--out-root", type=Path, default=Path("shared/packages/with_GT_meshcut_strict"))
    parser.add_argument("--benchmark-gt-root", type=Path, default=Path("benchmark/data/gt_package"))
    parser.add_argument("--house-root", type=Path, default=Path("benchmark/data/houses"))
    parser.add_argument("--mesh-root", type=Path, default=Path("benchmark/data/meshes"))
    parser.add_argument("--manifest", type=Path, default=Path("shared/with_gt_meshcut_strict_manifest.csv"))
    parser.add_argument("--max-mesh-points", type=int, default=250000)
    parser.add_argument("--max-target-points", type=int, default=50000)
    parser.add_argument("--bbox-edge-samples", type=int, default=32)
    parser.add_argument("--volume-margin-m", type=float, default=0.02)
    parser.add_argument("--object-obb-tolerance-m", type=float, default=0.02)
    parser.add_argument("--limit-packages", type=int, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    rows = accepted_rows(read_audit_rows(args.audit_manifest))
    if args.limit_packages is not None:
        rows = rows[: args.limit_packages]
    args.out_root.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, Any]] = []
    print(f"[meshcut-package] start packages={len(rows)} out_root={args.out_root}", flush=True)
    for index, row in enumerate(rows, start=1):
        package = row["package"]
        try:
            record = materialize_package(args.source_root / package, args.out_root / package, args)
        except Exception as exc:
            record = {"package": package, "status": "error", "error": str(exc)}
        out_rows.append(record)
        print(
            f"[meshcut-package] {index}/{len(rows)} {record['status']} {package} "
            f"mesh={record.get('n_mesh_points', 0)} target={record.get('n_target_object_points', 0)}",
            flush=True,
        )
    write_csv(args.manifest, out_rows)
    failures = [row for row in out_rows if row.get("status") != "ok"]
    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "audit_manifest": str(args.audit_manifest),
        "source_root": str(args.source_root),
        "out_root": str(args.out_root),
        "manifest": str(args.manifest),
        "n_total": len(out_rows),
        "n_ok": len(out_rows) - len(failures),
        "n_fail": len(failures),
    }
    (args.out_root / "meshcut_strict_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[meshcut-package] done {json.dumps(summary, sort_keys=True)}", flush=True)
    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
