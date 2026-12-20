#!/usr/bin/env python3
"""Build one depth-aligned planner sidecar package.

This is a conservative, inspectable prototype. It does not mutate the source
planner package. The output package contains transformed copies of the PLY
clouds needed to inspect one shared frame:

- common floor plane is canonicalized to z=0 in the PLY handoff frame;
- GT region/object/observation clouds are transformed by the same floor-plane
  canonicalization;
- sample occupancy/segmentation clouds are canonicalized, then aligned in an
  egocentric camera-depth coordinate. Target-object segmentation points drive
  target alignment when present; occupancy is only a fallback for samples with
  no target segmentation.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import shutil
import struct
import tempfile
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

GT_PLYS = [
    "GT_package/common_floor_for_samples_and_GT.ply",
    "GT_package/mesh_oriented.ply",
    "GT_package/GT_target_object_point_cloud.ply",
    "GT_package/GT_target_object_bbox.ply",
    "GT_package/GT_target_object_points_and_bbox.ply",
    "GT_target_bbox.ply",
    "GT_observed.ply",
    "crop.ply",
    "search_volume_belief_prism.ply",
    "search_volume_prism.ply",
]

GT_OBSERVATION_REL = "GT_package/GT_observation_unprojected_point_cloud.ply"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def read_ply_header(f: Any) -> tuple[str, int, list[tuple[str, ...]], list[dict[str, Any]]]:
    first = f.readline()
    if first.strip() != b"ply":
        return "", 0, [], []
    fmt = "ascii"
    vertex_count = 0
    vertex_props: list[tuple[str, ...]] = []
    elements: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    while True:
        raw = f.readline()
        if not raw:
            return "", 0, [], []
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
            if parts[1] == "vertex":
                vertex_count = count
        elif parts[0] == "property" and current is not None:
            props = current["properties"]
            if len(parts) >= 5 and parts[1] == "list":
                props.append(("list", parts[2], parts[3], parts[4]))
            elif len(parts) >= 3:
                props.append(("scalar", parts[1], parts[2]))
            if current.get("name") == "vertex":
                vertex_props = props
        elif line == "end_header":
            return fmt, vertex_count, vertex_props, elements


def scalar_layout(properties: list[tuple[str, ...]]) -> tuple[str, int, list[str]] | None:
    fmt_parts: list[str] = []
    names: list[str] = []
    stride = 0
    for prop in properties:
        if not prop or prop[0] != "scalar" or len(prop) < 3:
            return None
        typ = prop[1]
        if typ not in PLY_TYPES:
            return None
        code, width = PLY_TYPES[typ]
        fmt_parts.append(code)
        stride += width
        names.append(prop[2])
    return "<" + "".join(fmt_parts), stride, names


def read_ply_points(path: Path) -> list[Point]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        fmt, vertex_count, vertex_props, elements = read_ply_header(f)
        if not fmt or vertex_count <= 0:
            return []
        if fmt == "ascii":
            return read_ascii_points(f, vertex_count, vertex_props)
        if fmt == "binary_little_endian":
            return read_binary_points(f, vertex_count, vertex_props, elements)
    return []


def read_ascii_points(f: Any, vertex_count: int, vertex_props: list[tuple[str, ...]]) -> list[Point]:
    names = [prop[2] for prop in vertex_props if len(prop) >= 3 and prop[0] == "scalar"]
    try:
        x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
    except ValueError:
        return []
    needed = max(x_idx, y_idx, z_idx)
    points: list[Point] = []
    for _ in range(vertex_count):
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
        if all(math.isfinite(value) for value in point):
            points.append(point)
    return points


def read_binary_points(
    f: Any,
    vertex_count: int,
    vertex_props: list[tuple[str, ...]],
    elements: list[dict[str, Any]],
) -> list[Point]:
    layout = scalar_layout(vertex_props)
    if layout is None:
        return []
    struct_fmt, row_stride, names = layout
    try:
        x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
    except ValueError:
        return []
    row_struct = struct.Struct(struct_fmt)
    points: list[Point] = []
    for _ in range(vertex_count):
        row = f.read(row_stride)
        if len(row) != row_stride:
            break
        values = row_struct.unpack(row)
        point = (float(values[x_idx]), float(values[y_idx]), float(values[z_idx]))
        if all(math.isfinite(value) for value in point):
            points.append(point)
    for element in elements[1:]:
        layout = scalar_layout(element.get("properties", []))
        if layout is None:
            break
        _fmt, extra_stride, _names = layout
        f.seek(extra_stride * int(element.get("count", 0)), os.SEEK_CUR)
    return points


def write_xyz_ply_atomic(path: Path, points: list[Point]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", suffix=".ply", dir=path.parent)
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


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * min(max(q, 0.0), 1.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def robust_floor_z(floor_points: list[Point]) -> float:
    z = percentile([point[2] for point in floor_points], 0.5)
    return float(z if z is not None else 0.0)


def canonicalize(points: list[Point], floor_z: float) -> list[Point]:
    return [(x, y, z - floor_z) for x, y, z in points]


def voxel_downsample_points(points: list[Point], voxel_size: float) -> list[Point]:
    if not points or voxel_size <= 0:
        return points
    inv = 1.0 / float(voxel_size)
    cells: dict[tuple[int, int, int], list[float]] = {}
    for x, y, z in points:
        key = (math.floor(x * inv), math.floor(y * inv), math.floor(z * inv))
        if key not in cells:
            cells[key] = [0.0, 0.0, 0.0, 0.0]
        acc = cells[key]
        acc[0] += x
        acc[1] += y
        acc[2] += z
        acc[3] += 1.0
    return [(sx / n, sy / n, sz / n) for sx, sy, sz, n in cells.values() if n > 0]


def stable_subsample_points(points: list[Point], max_points: int) -> list[Point]:
    if max_points <= 0 or len(points) <= max_points:
        return points
    step = int(math.ceil(len(points) / max_points))
    return points[::step][:max_points]


def load_npy_float_2d(path: Path) -> tuple[tuple[int, int], str, bytes]:
    with path.open("rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"not a numpy .npy file: {path}")
        major, minor = f.read(2)
        if (major, minor) == (1, 0):
            header_len = struct.unpack("<H", f.read(2))[0]
        elif (major, minor) in {(2, 0), (3, 0)}:
            header_len = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"unsupported npy version {(major, minor)}: {path}")
        header = ast.literal_eval(f.read(header_len).decode("latin1"))
        shape = header.get("shape")
        descr = str(header.get("descr"))
        if header.get("fortran_order"):
            raise ValueError(f"fortran-order npy not supported: {path}")
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise ValueError(f"expected 2D npy depth, got shape={shape}: {path}")
        if descr not in {"<f4", "|f4", "<f8", "|f8"}:
            raise ValueError(f"expected float32/float64 npy depth, got descr={descr}: {path}")
        return (int(shape[0]), int(shape[1])), descr, f.read()


def iter_depth_values(raw: bytes, descr: str):
    fmt = "<f" if descr.endswith("f4") else "<d"
    for (value,) in struct.iter_unpack(fmt, raw):
        yield float(value)


def transform_camera_to_review(point: Point, T_floor_from_camera: list[list[float]], floor_z: float) -> Point:
    x, y, z = point
    fx = T_floor_from_camera[0][0] * x + T_floor_from_camera[0][1] * y + T_floor_from_camera[0][2] * z + T_floor_from_camera[0][3]
    fy = T_floor_from_camera[1][0] * x + T_floor_from_camera[1][1] * y + T_floor_from_camera[1][2] * z + T_floor_from_camera[1][3]
    fz = T_floor_from_camera[2][0] * x + T_floor_from_camera[2][1] * y + T_floor_from_camera[2][2] * z + T_floor_from_camera[2][3]
    return (fx, -fz, fy - floor_z)


def translate(points: list[Point], vec: Point, amount: float) -> list[Point]:
    dx, dy, dz = vec
    return [(x + amount * dx, y + amount * dy, z + amount * dz) for x, y, z in points]


def translate_vec(points: list[Point], vec: Point) -> list[Point]:
    dx, dy, dz = vec
    return [(x + dx, y + dy, z + dz) for x, y, z in points]


def affine_depth_transform(points: list[Point], origin: Point, axis: Point, scale: float, offset: float) -> list[Point]:
    ax, ay, az = axis
    ox, oy, oz = origin
    transformed: list[Point] = []
    for x, y, z in points:
        depth = dot((x - ox, y - oy, z - oz), axis)
        delta = (scale - 1.0) * depth + offset
        transformed.append((x + delta * ax, y + delta * ay, z + delta * az))
    return transformed


def affine_depth_stats(stats: dict[str, Any], scale: float, offset: float) -> dict[str, Any]:
    shifted: dict[str, Any] = {}
    for key, value in stats.items():
        shifted[key] = scale * value + offset if isinstance(value, float) else value
    return shifted


def add_vec(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale_vec(vec: Point, amount: float) -> Point:
    return (vec[0] * amount, vec[1] * amount, vec[2] * amount)


def dot(point: Point, axis: Point) -> float:
    return point[0] * axis[0] + point[1] * axis[1] + point[2] * axis[2]


def sub_vec(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def camera_right_from_forward(depth_axis: Point) -> Point:
    fx, fy, _fz = depth_axis
    right = (fy, -fx, 0.0)
    norm = math.sqrt(right[0] ** 2 + right[1] ** 2)
    if norm < 1e-8:
        return (1.0, 0.0, 0.0)
    return (right[0] / norm, right[1] / norm, 0.0)


def axis_values(points: list[Point], origin: Point, axis: Point) -> list[float]:
    return [dot(sub_vec(point, origin), axis) for point in points]


def axis_stat(points: list[Point], origin: Point, axis: Point, stat: str) -> float | None:
    values = axis_values(points, origin, axis)
    if not values:
        return None
    if stat == "min":
        return min(values)
    if stat == "max":
        return max(values)
    if stat == "p01":
        return percentile(values, 0.01)
    if stat == "p99":
        return percentile(values, 0.99)
    if stat == "median":
        return percentile(values, 0.5)
    raise ValueError(f"unsupported axis statistic: {stat}")


def fit_sample_translation_to_gt(
    sample_points: list[Point],
    gt_points: list[Point],
    origin: Point,
    depth_axis: Point,
    args: argparse.Namespace,
) -> tuple[Point, dict[str, Any]]:
    right_axis = camera_right_from_forward(depth_axis)
    up_axis = (0.0, 0.0, 1.0)
    axes = {
        "depth": (depth_axis, args.sample_match_depth_stat),
        "lateral": (right_axis, args.sample_match_lateral_stat),
        "height": (up_axis, args.sample_match_height_stat),
    }
    translation = (0.0, 0.0, 0.0)
    axis_rows: dict[str, Any] = {}
    status = "translated"
    if not sample_points or not gt_points:
        return (
            (0.0, 0.0, 0.0),
            {
                "policy": "sample_only_translation_to_GT_target_in_camera_floor_axes",
                "status": "uncheckable_empty_sample_or_gt",
                "sample_n": len(sample_points),
                "gt_n": len(gt_points),
            },
        )
    for name, (axis, stat) in axes.items():
        sample_value = axis_stat(sample_points, origin, axis, stat)
        gt_value = axis_stat(gt_points, origin, axis, stat)
        if not isinstance(sample_value, float) or not isinstance(gt_value, float):
            status = "uncheckable_axis_stat"
            offset = 0.0
        else:
            offset = gt_value - sample_value
            translation = add_vec(translation, scale_vec(axis, offset))
        axis_rows[name] = {
            "axis_xyz": list(axis),
            "stat": stat,
            "sample_before": sample_value,
            "gt": gt_value,
            "offset_m": offset,
        }
    after = translate_vec(sample_points, translation)
    for name, (axis, stat) in axes.items():
        axis_rows[name]["sample_after"] = axis_stat(after, origin, axis, stat)
    return (
        translation,
        {
            "policy": "sample_only_translation_to_GT_target_in_camera_floor_axes",
            "status": status,
            "sample_n": len(sample_points),
            "gt_n": len(gt_points),
            "translation_xyz": list(translation),
            "axes": axis_rows,
            "sample_bounds_before": bounds(sample_points),
            "sample_bounds_after": bounds(after),
            "gt_bounds": bounds(gt_points),
        },
    )


def depth_stats(points: list[Point], origin: Point, axis: Point) -> dict[str, Any]:
    if not points:
        return {"n": 0}
    depths = [dot((x - origin[0], y - origin[1], z - origin[2]), axis) for x, y, z in points]
    return {
        "n": len(points),
        "min": min(depths),
        "p01": percentile(depths, 0.01),
        "median": percentile(depths, 0.5),
        "p99": percentile(depths, 0.99),
        "max": max(depths),
    }


def shifted_depth_stats(stats: dict[str, Any], offset: float) -> dict[str, Any]:
    shifted: dict[str, Any] = {}
    for key, value in stats.items():
        shifted[key] = value + offset if isinstance(value, float) else value
    return shifted


def bounds(points: list[Point]) -> dict[str, float | None]:
    if not points:
        return {key: None for key in ("min_x", "min_y", "min_z", "max_x", "max_y", "max_z")}
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "min_x": min(xs),
        "min_y": min(ys),
        "min_z": min(zs),
        "max_x": max(xs),
        "max_y": max(ys),
        "max_z": max(zs),
    }


def bounds_complete(box: dict[str, float | None]) -> bool:
    return all(box.get(key) is not None for key in ("min_x", "min_y", "min_z", "max_x", "max_y", "max_z"))


def bbox_inside_bounds(inner: dict[str, float | None], outer: dict[str, float | None], margin: float) -> bool | None:
    if not (bounds_complete(inner) and bounds_complete(outer)):
        return None
    return bool(
        inner["min_x"] >= outer["min_x"] - margin
        and inner["min_y"] >= outer["min_y"] - margin
        and inner["min_z"] >= outer["min_z"] - margin
        and inner["max_x"] <= outer["max_x"] + margin
        and inner["max_y"] <= outer["max_y"] + margin
        and inner["max_z"] <= outer["max_z"] + margin
    )


def aabb_gap_m(inner: dict[str, float | None], outer: dict[str, float | None]) -> float | None:
    if not (bounds_complete(inner) and bounds_complete(outer)):
        return None
    gaps = []
    for axis in ("x", "y", "z"):
        below = max(0.0, outer[f"min_{axis}"] - inner[f"min_{axis}"])
        above = max(0.0, inner[f"max_{axis}"] - outer[f"max_{axis}"])
        gaps.append(max(below, above))
    return math.sqrt(sum(gap * gap for gap in gaps))


def coverage_repair_translation(
    target_box: dict[str, float | None],
    sample_box: dict[str, float | None],
    margin: float,
) -> tuple[Point, dict[str, Any]]:
    meta: dict[str, Any] = {
        "policy": "minimal_horizontal_translation_of_samples_after_far_depth_alignment_to_cover_GT_target_bbox",
        "margin_m": float(margin),
        "target_bbox_before": target_box,
        "sample_union_before": sample_box,
    }
    if not (bounds_complete(target_box) and bounds_complete(sample_box)):
        meta.update({"status": "uncheckable", "translation_xyz": [0.0, 0.0, 0.0]})
        return (0.0, 0.0, 0.0), meta
    before_inside = bbox_inside_bounds(target_box, sample_box, margin)
    meta["inside_before"] = before_inside
    meta["gap_before_m"] = aabb_gap_m(target_box, sample_box)
    if before_inside is True:
        meta.update({"status": "already_covered", "translation_xyz": [0.0, 0.0, 0.0]})
        return (0.0, 0.0, 0.0), meta

    shifts: list[float] = []
    for axis in ("x", "y"):
        lower = float(target_box[f"max_{axis}"] - margin - sample_box[f"max_{axis}"])
        upper = float(target_box[f"min_{axis}"] + margin - sample_box[f"min_{axis}"])
        if lower <= upper:
            if lower > 0.0:
                shift = lower
            elif upper < 0.0:
                shift = upper
            else:
                shift = 0.0
        else:
            target_center = 0.5 * float(target_box[f"min_{axis}"] + target_box[f"max_{axis}"])
            sample_center = 0.5 * float(sample_box[f"min_{axis}"] + sample_box[f"max_{axis}"])
            shift = target_center - sample_center
            meta.setdefault("width_warnings", []).append(f"sample_union_narrower_than_target_bbox_on_{axis}")
        shifts.append(shift)
    repair = (shifts[0], shifts[1], 0.0)
    repaired_box = {
        "min_x": sample_box["min_x"] + repair[0],
        "max_x": sample_box["max_x"] + repair[0],
        "min_y": sample_box["min_y"] + repair[1],
        "max_y": sample_box["max_y"] + repair[1],
        "min_z": sample_box["min_z"],
        "max_z": sample_box["max_z"],
    }
    meta.update(
        {
            "status": "repaired",
            "translation_xyz": list(repair),
            "sample_union_after": repaired_box,
            "inside_after": bbox_inside_bounds(target_box, repaired_box, margin),
            "gap_after_m": aabb_gap_m(target_box, repaired_box),
        }
    )
    return repair, meta


def camera_forward_review(package: Path) -> Point:
    transforms = read_json(package / "metadata/coordinate_system_transformations.json")
    matrix = transforms.get("T_floor_from_camera")
    if not isinstance(matrix, list) or len(matrix) < 3:
        matrix = read_json(package / "metadata/GT_camera.json").get("T_floor_from_camera")
    if not isinstance(matrix, list) or len(matrix) < 3:
        return (0.0, -1.0, 0.0)
    floor_forward = (float(matrix[0][2]), float(matrix[1][2]), float(matrix[2][2]))
    review_forward = (floor_forward[0], -floor_forward[2], floor_forward[1])
    horizontal = (review_forward[0], review_forward[1], 0.0)
    norm = math.sqrt(horizontal[0] ** 2 + horizontal[1] ** 2)
    if norm < 1e-8:
        return (0.0, -1.0, 0.0)
    return (horizontal[0] / norm, horizontal[1] / norm, 0.0)


def camera_origin_review(package: Path, floor_z: float) -> Point:
    search = read_json(package / "search_volume.json")
    params = search.get("camera_frustum_parameters") if isinstance(search.get("camera_frustum_parameters"), dict) else {}
    origin_floor = params.get("camera_origin_floor_xyz")
    if isinstance(origin_floor, list) and len(origin_floor) >= 3:
        return (float(origin_floor[0]), -float(origin_floor[2]), float(origin_floor[1]) - floor_z)
    camera = read_json(package / "metadata/GT_camera.json")
    height = float(camera.get("camera_height_above_floor_m") or 0.0)
    return (0.0, 0.0, height - floor_z)


def ensure_link_or_copy(source: Path, dest: Path) -> None:
    if not source.exists() or dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    except OSError:
        if source.is_dir():
            shutil.copytree(source, dest, symlinks=True)
        else:
            shutil.copy2(source, dest)


def sample_id_variants(value: str) -> set[str]:
    text = value.strip()
    if not text:
        return set()
    suffix = text.removeprefix("sample_") if text.startswith("sample_") else text
    if not suffix.isdigit():
        return {text}
    number = int(suffix)
    return {f"sample_{number:02d}", f"sample_{number:03d}", str(number)}


def normalize_sample_id(value: str) -> str:
    variants = sample_id_variants(value)
    sample_names = sorted(name for name in variants if name.startswith("sample_"))
    return sample_names[0] if sample_names else value.strip()


def parse_sample_ids(raw: str) -> set[str] | None:
    ids: set[str] = set()
    for part in raw.split(","):
        ids.update(sample_id_variants(part))
    return ids or None


def collect_sample_plys(package: Path, kind: str, limit: int, sample_ids: set[str] | None = None) -> list[Path]:
    base = package / "point_clouds" / kind
    if not base.exists():
        base = package / "samples" / kind
    paths = sorted(base.glob("sample_*.ply"))
    if sample_ids is not None:
        paths = [path for path in paths if sample_id(path) in sample_ids]
    return paths[:limit] if limit > 0 else paths


def sample_id(path: Path) -> str:
    return path.stem


def read_first_ply_points(paths: list[Path]) -> list[Point]:
    for path in paths:
        points = read_ply_points(path)
        if points:
            return points
    return []


def copy_context(source: Path, dest: Path) -> None:
    for name in ["samples", "metadata", "crop.png", "search_volume.json", "search_volume_belief_prism.json", "search_volume_prism.json"]:
        ensure_link_or_copy(source / name, dest / name)
    ensure_link_or_copy(source / "GT_package/GT_observation.png", dest / "GT_package/GT_observation.png")
    ensure_link_or_copy(source / "GT_package/GT_target_object_metadata.json", dest / "GT_package/GT_target_object_metadata.json")


def preferred_projected_floor_transform(source: Path, camera: dict[str, Any]) -> tuple[list[list[float]] | None, str]:
    projected = camera.get("camera0_to_gt_floor_projected_transform")
    if isinstance(projected, dict):
        matrix = projected.get("T_gt_floor_from_camera0")
        if isinstance(matrix, list) and len(matrix) == 4 and all(isinstance(row, list) and len(row) == 4 for row in matrix):
            return matrix, "metadata/GT_camera.json:camera0_to_gt_floor_projected_transform/T_gt_floor_from_camera0"
    transforms = read_json(source / "metadata/coordinate_system_transformations.json")
    matrix = transforms.get("T_floor_from_camera")
    if isinstance(matrix, list) and len(matrix) == 4 and all(isinstance(row, list) and len(row) == 4 for row in matrix):
        return matrix, "metadata/coordinate_system_transformations.json:T_floor_from_camera"
    matrix = camera.get("T_floor_from_camera")
    if isinstance(matrix, list) and len(matrix) == 4 and all(isinstance(row, list) and len(row) == 4 for row in matrix):
        return matrix, "metadata/GT_camera.json:T_floor_from_camera"
    return None, "missing"


def rebuild_compact_gt_observation(
    source: Path,
    floor_z: float,
    gt_mesh: list[Point],
    depth_axis: Point,
    origin: Point,
    args: argparse.Namespace,
) -> tuple[list[Point], dict[str, Any]]:
    unproj_meta = read_json(source / "metadata/dilated_gt_observation_unprojection.json")
    camera = read_json(source / "metadata/GT_camera.json")
    depth_value = unproj_meta.get("depth_path")
    depth_path = Path(str(depth_value)) if depth_value else None
    if depth_path is not None and not depth_path.is_absolute():
        depth_path = Path.cwd() / depth_path
    K = camera.get("K")
    T_floor, T_floor_source = preferred_projected_floor_transform(source, camera)
    crop_xyxy = camera.get("crop_xyxy") if isinstance(camera.get("crop_xyxy"), list) else unproj_meta.get("crop_xyxy")
    has_k = isinstance(K, list) and len(K) == 3 and all(isinstance(row, list) and len(row) == 3 for row in K)
    has_t = T_floor is not None
    if depth_path is None or not depth_path.is_file() or not has_k or not has_t or not isinstance(crop_xyxy, list) or len(crop_xyxy) != 4:
        return [], {
            "status": "missing_intrinsic_gt_observation_inputs",
            "depth_path": str(depth_path) if depth_path is not None else "",
            "has_depth": bool(depth_path is not None and depth_path.is_file()),
            "has_K": has_k,
            "has_T_floor_from_camera": has_t,
            "T_floor_from_camera_source": T_floor_source,
            "crop_xyxy": crop_xyxy,
        }
    try:
        (h, w), descr, raw = load_npy_float_2d(depth_path)
    except ValueError as exc:
        return [], {"status": "unreadable_depth_npy", "depth_path": str(depth_path), "error": str(exc)}

    x0, y0, x1, y1 = (int(v) for v in crop_xyxy)
    dilation = int(unproj_meta.get("dilation_px") or args.gt_observation_dilation_px)
    x0d, y0d = max(0, x0 - dilation), max(0, y0 - dilation)
    x1d, y1d = min(w, x1 + dilation), min(h, y1 + dilation)
    fx = float(K[0][0])
    fy = float(K[1][1])
    cx = float(K[0][2])
    cy = float(K[1][2])

    points: list[Point] = []
    n_valid_depth = 0
    n_masked_crop = 0
    for idx, z in enumerate(iter_depth_values(raw, descr)):
        row = idx // w
        col = idx - row * w
        if row >= h:
            break
        if x0d <= col < x1d and y0d <= row < y1d:
            n_masked_crop += 1
            continue
        if not math.isfinite(z) or z <= 0.1 or z >= 80.0:
            continue
        n_valid_depth += 1
        x = (float(col) - cx) * z / fx
        y = (float(row) - cy) * z / fy
        points.append(transform_camera_to_review((x, y, z), T_floor, floor_z))

    n_after_finite = len(points)
    points = voxel_downsample_points(points, args.gt_observation_voxel_size_m)
    n_after_voxel = len(points)
    points = stable_subsample_points(points, args.max_gt_observation_points)

    obs_depth_before = depth_stats(points, origin, depth_axis)
    gt_depth = depth_stats(gt_mesh, origin, depth_axis)
    stat = args.gt_observation_depth_stat
    offset = 0.0
    gt_far = gt_depth.get(stat)
    obs_far = obs_depth_before.get(stat)
    if isinstance(gt_far, float) and isinstance(obs_far, float):
        offset = gt_far - obs_far
    aligned = translate(points, depth_axis, offset)
    return aligned, {
        "status": "ok",
        "policy": "intrinsic_unproject_metric_gt_depth_excluding_dilated_crop_then_voxel_compact_and_depth_align_to_gt_region",
        "depth_path": str(depth_path),
        "K_source": "metadata/GT_camera.json:K",
        "T_floor_from_camera_source": T_floor_source,
        "depth_shape_hw": [int(h), int(w)],
        "crop_xyxy": [x0, y0, x1, y1],
        "dilated_crop_xyxy": [x0d, y0d, x1d, y1d],
        "dilation_px": dilation,
        "n_valid_depth_unprojected_outside_dilated_crop": n_valid_depth,
        "n_masked_dilated_crop_pixels": n_masked_crop,
        "n_after_finite": n_after_finite,
        "n_after_voxel": n_after_voxel,
        "n_output": len(aligned),
        "voxel_size_m": float(args.gt_observation_voxel_size_m),
        "depth_stat": stat,
        "depth_axis_xyz": list(depth_axis),
        "gt_region_depth": gt_depth,
        "gt_observation_depth_before": obs_depth_before,
        "gt_observation_depth_after": shifted_depth_stats(obs_depth_before, offset),
        "gt_observation_depth_offset_m": offset,
    }


def transform_gt_clouds(source: Path, dest: Path, floor_z: float) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for rel in GT_PLYS:
        src = source / rel
        if not src.exists():
            continue
        points = canonicalize(read_ply_points(src), floor_z)
        write_xyz_ply_atomic(dest / rel, points)
        rows.append({"path": rel, "n": len(points), **bounds(points)})
    return {"clouds": rows}



def fit_depth_alignment(
    sample_points: list[Point],
    gt_depth: dict[str, Any],
    origin: Point,
    depth_axis: Point,
    args: argparse.Namespace,
) -> tuple[float, float, str, dict[str, Any], dict[str, Any]]:
    sample_depth = depth_stats(sample_points, origin, depth_axis)
    gt_far = gt_depth.get(key)
    sample_far = sample_depth.get(key)
    gt_near = gt_depth.get(near_key)
    sample_near = sample_depth.get(near_key)
    depth_scale = 1.0
    depth_offset = 0.0
    status = "uncheckable"
    rejected: dict[str, Any] = {}
    if args.sample_depth_affine_mode == "extent" and all(
        isinstance(value, float) for value in (gt_near, gt_far, sample_near, sample_far)
    ):
        sample_span = float(sample_far - sample_near)
        gt_span = float(gt_far - gt_near)
        if sample_span > 1e-6 and gt_span > 1e-6:
            proposed_scale = gt_span / sample_span
            proposed_offset = float(gt_near - proposed_scale * sample_near)
            rejected = {
                "proposed_scale": proposed_scale,
                "proposed_offset_m": proposed_offset,
                "sample_span_m": sample_span,
                "gt_span_m": gt_span,
            }
            if (
                args.sample_depth_scale_min <= proposed_scale <= args.sample_depth_scale_max
                and abs(proposed_offset) <= args.sample_depth_offset_abs_max_m
            ):
                depth_scale = proposed_scale
                depth_offset = proposed_offset
                status = "extent_fit"
            else:
                status = "extent_fit_rejected_by_bounds"
    if status != "extent_fit":
        if isinstance(gt_far, float) and isinstance(sample_far, float):
            depth_offset = gt_far - sample_far
            status = "far_depth_translation"
        depth_scale = 1.0
    after = affine_depth_stats(sample_depth, depth_scale, depth_offset)
    if rejected and status != "extent_fit":
        after["rejected_extent_fit"] = rejected
    return depth_scale, depth_offset, status, sample_depth, after


def transform_sample_pairs_per_sample(
    source: Path,
    dest: Path,
    floor_z: float,
    origin: Point,
    depth_axis: Point,
    target_fit_points: list[Point],
    target_bbox_box: dict[str, float | None],
    args: argparse.Namespace,
    sample_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[Point], list[Point]]:
    occ_paths = collect_sample_plys(source, "occupancy", args.sample_limit, sample_ids)
    sem_paths = {
        sample_id(path): path
        for path in collect_sample_plys(source, "segmentations", args.sample_limit, sample_ids)
    }
    occ_rows: list[dict[str, Any]] = []
    sem_rows: list[dict[str, Any]] = []
    transform_rows: list[dict[str, Any]] = []
    occ_union_after_all: list[Point] = []
    sample_union_after_all: list[Point] = []

    for index, occ_src in enumerate(occ_paths):
        sid = sample_id(occ_src)
        sem_src = sem_paths.get(sid)
        occ_base = canonicalize(read_ply_points(occ_src), floor_z)
        sem_base = canonicalize(read_ply_points(sem_src), floor_z) if sem_src is not None else []
        semantic_present = bool(sem_base)
        if semantic_present:
            fit_points = sem_base
            fit_source = "target_segmentation"
        elif args.allow_occupancy_alignment_fallback:
            fit_points = occ_base
            fit_source = "occupancy_fallback_empty_target_segmentation"
        else:
            fit_points = []
            fit_source = "empty_target_segmentation"

        total_translation, sample_match = fit_sample_translation_to_gt(
            fit_points, target_fit_points, origin, depth_axis, args
        )
        occ_points = translate_vec(occ_base, total_translation)
        sem_points = translate_vec(sem_base, total_translation)
        fit_after = translate_vec(fit_points, total_translation)

        occ_rel = occ_src.relative_to(source)
        write_xyz_ply_atomic(dest / occ_rel, occ_points)
        occ_rows.append(
            {
                "path": occ_rel.as_posix(),
                "sample_id": sid,
                "sample_index": index,
                "n": len(occ_points),
                **bounds(occ_points),
            }
        )
        occ_union_after_all.extend(occ_points)
        sample_union_after_all.extend(occ_points)

        sem_rel_value = ""
        if sem_src is not None:
            sem_rel = sem_src.relative_to(source)
            sem_rel_value = sem_rel.as_posix()
            write_xyz_ply_atomic(dest / sem_rel, sem_points)
            sem_rows.append(
                {
                    "path": sem_rel.as_posix(),
                    "sample_id": sid,
                    "sample_index": index,
                    "n": len(sem_points),
                    **bounds(sem_points),
                }
            )
            sample_union_after_all.extend(sem_points)

        axes_meta = sample_match.get("axes", {}) if isinstance(sample_match.get("axes"), dict) else {}
        depth_axis_meta = axes_meta.get("depth", {}) if isinstance(axes_meta.get("depth"), dict) else {}
        depth_offset = depth_axis_meta.get("offset_m")
        depth_offset_m = float(depth_offset) if isinstance(depth_offset, float) else 0.0
        depth_translation = scale_vec(depth_axis, depth_offset_m)
        fit_bounds_before = bounds(fit_points)
        fit_bounds_after = bounds(fit_after)
        transform_rows.append(
            {
                "sample_id": sid,
                "sample_index": index,
                "occupancy_path": occ_rel.as_posix(),
                "segmentation_path": sem_rel_value,
                "fit_source": fit_source,
                "depth_reference": "GT_target_object",
                "depth_affine_status": sample_match.get("status"),
                "depth_scale": 1.0,
                "depth_offset_m": depth_offset_m,
                "depth_translation_x": depth_translation[0],
                "depth_translation_y": depth_translation[1],
                "depth_translation_z": depth_translation[2],
                "coverage_status": "not_used_sample_only_translation_metric",
                "coverage_basis": fit_source,
                "coverage_inside_before": bbox_inside_bounds(target_bbox_box, fit_bounds_before, args.sample_coverage_margin_m),
                "coverage_inside_after": bbox_inside_bounds(target_bbox_box, fit_bounds_after, args.sample_coverage_margin_m),
                "coverage_gap_before_m": aabb_gap_m(target_bbox_box, fit_bounds_before),
                "coverage_gap_after_m": aabb_gap_m(target_bbox_box, fit_bounds_after),
                "coverage_translation_x": 0.0,
                "coverage_translation_y": 0.0,
                "coverage_translation_z": 0.0,
                "total_translation_x": total_translation[0],
                "total_translation_y": total_translation[1],
                "total_translation_z": total_translation[2],
                "depth_before": depth_stats(fit_points, origin, depth_axis),
                "depth_after_affine": depth_stats(fit_after, origin, depth_axis),
                "bounds_after_depth": fit_bounds_after,
                "bounds_after_target_alignment": fit_bounds_after,
                "bounds_after_all": bounds(translate_vec(occ_base + sem_base, total_translation)),
                "sample_match": sample_match,
            }
        )
    return occ_rows, sem_rows, transform_rows, occ_union_after_all, sample_union_after_all


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=Path(
            "shared/planner_package/packages/"
            "1LXtFkjw3qL_d2a0481db3044dfbac40244bdbf9f9e1_i1_2__tv__on_image_outside_crop__obj342"
        ),
    )
    parser.add_argument("--out-root", type=Path, default=Path("shared/planner_package_depth_aligned_one"))
    parser.add_argument("--sample-limit", type=int, default=0, help="Number of samples per kind; 0 means all.")
    parser.add_argument("--sample-ids", default="", help="Comma-separated sample ids to align, e.g. sample_00,sample_17 or 0,17.")
    parser.add_argument("--sample-match-depth-stat", choices=["min", "p01", "median", "p99", "max"], default="p99")
    parser.add_argument("--sample-match-lateral-stat", choices=["min", "p01", "median", "p99", "max"], default="median")
    parser.add_argument("--sample-match-height-stat", choices=["min", "p01", "median", "p99", "max"], default="median")
    parser.add_argument("--allow-occupancy-alignment-fallback", action="store_true")
    parser.add_argument(
        "--depth-stat",
        choices=["max", "p99"],
        default="p99",
        help="Depth statistic used to match sample far depth to GT mesh far depth.",
    )
    parser.add_argument(
        "--gt-observation-depth-stat",
        choices=["max", "p99"],
        default="p99",
        help="Depth statistic used to match rebuilt GT observation far depth to GT mesh far depth.",
    )
    parser.add_argument("--gt-observation-voxel-size-m", type=float, default=0.04)
    parser.add_argument("--max-gt-observation-points", type=int, default=120000)
    parser.add_argument("--gt-observation-dilation-px", type=int, default=64)
    parser.add_argument(
        "--sample-depth-affine-mode",
        choices=["translate", "extent"],
        default="translate",
        help="translate matches only far depth; extent fits depth'=a*depth+b from near/far GT and sample extents.",
    )
    parser.add_argument("--depth-near-stat", choices=["min", "p01"], default="p01")
    parser.add_argument("--sample-depth-scale-min", type=float, default=0.20)
    parser.add_argument("--sample-depth-scale-max", type=float, default=5.00)
    parser.add_argument("--sample-depth-offset-abs-max-m", type=float, default=50.0)
    parser.add_argument("--sample-coverage-margin-m", type=float, default=0.10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.package_dir
    sample_ids = parse_sample_ids(args.sample_ids)
    dest = args.out_root / source.name
    dest.mkdir(parents=True, exist_ok=True)
    copy_context(source, dest)

    floor_points = read_ply_points(source / "GT_package/common_floor_for_samples_and_GT.ply")
    floor_z = robust_floor_z(floor_points)
    depth_axis = camera_forward_review(source)
    origin = camera_origin_review(source, floor_z)

    gt_mesh = canonicalize(
        read_first_ply_points([source / "GT_package/mesh_oriented.ply", source / "GT_observed.ply"]), floor_z
    )
    room_depth = depth_stats(gt_mesh, origin, depth_axis)
    key = args.depth_stat
    near_key = args.depth_near_stat
    target_object = canonicalize(read_ply_points(source / "GT_package/GT_target_object_point_cloud.ply"), floor_z)
    target_bbox = canonicalize(
        read_first_ply_points([source / "GT_package/GT_target_object_bbox.ply", source / "GT_target_bbox.ply"]), floor_z
    )
    target_fit_points = target_object if target_object else target_bbox
    target_fit_source = "GT_target_object_point_cloud" if target_object else "GT_target_object_bbox"
    target_bbox_box = bounds(target_bbox)
    target_depth = depth_stats(target_fit_points, origin, depth_axis)

    gt_summary = transform_gt_clouds(source, dest, floor_z)
    rebuilt_gt_obs, rebuilt_gt_obs_meta = rebuild_compact_gt_observation(
        source, floor_z, gt_mesh, depth_axis, origin, args
    )
    if rebuilt_gt_obs:
        write_xyz_ply_atomic(dest / GT_OBSERVATION_REL, rebuilt_gt_obs)
    occ_rows, sem_rows, sample_transform_rows, occ_union_after_all, sample_union_after_all = transform_sample_pairs_per_sample(
        source, dest, floor_z, origin, depth_axis, target_fit_points, target_bbox_box, args, sample_ids
    )

    summary = {
        "source_package": str(source),
        "output_package": str(dest),
        "canonical_frame": {
            "name": "ply_handoff_floor_aligned",
            "axes": "x,y are floor-plane coordinates; z is height; common floor plane is z=0",
            "floor_z_subtracted_m": floor_z,
        },
        "depth_alignment": {
            "policy": "per_sample_original_target_segmentation_sample_only_translation_to_fixed_GT_target_in_camera_floor_axes",
            "depth_axis_xyz": list(depth_axis),
            "camera_origin_xyz": list(origin),
            "selected_sample_ids": sorted(sample_ids) if sample_ids is not None else "all",
            "target_fit_source": target_fit_source,
            "sample_match_depth_stat": args.sample_match_depth_stat,
            "sample_match_lateral_stat": args.sample_match_lateral_stat,
            "sample_match_height_stat": args.sample_match_height_stat,
            "allow_occupancy_alignment_fallback": args.allow_occupancy_alignment_fallback,
            "sample_alignment_scope": "per_sample",
            "sample_coverage_margin_m": args.sample_coverage_margin_m,
            "gt_mesh_depth": room_depth,
            "gt_target_bbox_depth": target_depth,
            "sample_occupancy_depth_after_all": depth_stats(occ_union_after_all, origin, depth_axis),
            "sample_union_bounds_after_all": bounds(sample_union_after_all),
            "per_sample_transform_count": len(sample_transform_rows),
            "per_sample_status_counts": {
                status: sum(1 for row in sample_transform_rows if row.get("depth_affine_status") == status)
                for status in sorted({str(row.get("depth_affine_status")) for row in sample_transform_rows})
            },
            "per_sample_coverage_status_counts": {
                status: sum(1 for row in sample_transform_rows if row.get("coverage_status") == status)
                for status in sorted({str(row.get("coverage_status")) for row in sample_transform_rows})
            },
        },
        "gt_observation_intrinsic_rebuild": rebuilt_gt_obs_meta,
        "counts": {
            "gt_clouds": len(gt_summary["clouds"]),
            "occupancy_clouds": len(occ_rows),
            "segmentation_clouds": len(sem_rows),
        },
    }
    metadata_dir = dest / "alignment_metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "depth_alignment_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_manifest(metadata_dir / "gt_cloud_manifest.csv", gt_summary["clouds"])
    write_manifest(metadata_dir / "occupancy_cloud_manifest.csv", occ_rows)
    write_manifest(metadata_dir / "segmentation_cloud_manifest.csv", sem_rows)
    write_manifest(metadata_dir / "sample_alignment_transform_manifest.csv", sample_transform_rows)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
