#!/usr/bin/env python3
"""Audit a final benchmark package against docs/workbook.md layout."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

METADATA_FILES = [
    "transformation_point_clouds.json",
    "VLM_outputs.json",
    "point_cloud2floor_adjustments.json",
    "coordinate_system_transformations.json",
    "GT_camera.json",
    "GT_task_benchmark_details.json",
    "point_clouds.json",
    "sample_point_clouds.json",
    "object_index.json",
    "final_package_index.json",
    "stage_gate_report.json",
]

GT_WITH_OBJECT_FILES = [
    "mesh_oriented.ply",
    "GT_observation.png",
    "GT_observation_unprojected_point_cloud.ply",
    "GT_target_object_point_cloud.ply",
    "GT_target_object_bbox.ply",
    "GT_target_object_points_and_bbox.ply",
    "GT_target_object_metadata.json",
    "common_floor_for_samples_and_GT.ply",
]


def _exists(root: Path, rel: str, missing: list[str]) -> bool:
    ok = (root / rel).exists()
    if not ok:
        missing.append(rel)
    return ok


def _count(root: Path, pattern: str) -> int:
    return len(list(root.glob(pattern)))


def _read_ply_xyz(path: Path) -> list[tuple[float, float, float]]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        vertex_count = 0
        fmt = "ascii"
        props: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                return []
            line = raw.decode("ascii", errors="replace").strip()
            if line.startswith("format "):
                parts = line.split()
                fmt = parts[1] if len(parts) > 1 else fmt
            if line.startswith("element vertex "):
                in_vertex = True
                vertex_count = int(line.split()[-1])
                continue
            if line.startswith("element ") and in_vertex:
                in_vertex = False
            if in_vertex and line.startswith("property "):
                _, typ, name = line.split()[:3]
                props.append((typ, name))
            if line == "end_header":
                break
        if vertex_count <= 0:
            return []
        if fmt == "ascii":
            pts = []
            for _ in range(vertex_count):
                parts = f.readline().decode("ascii", errors="replace").split()
                if len(parts) >= 3:
                    pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
            return pts
        if fmt != "binary_little_endian":
            return []
        type_defs = {
            "char": ("b", 1),
            "int8": ("b", 1),
            "uchar": ("B", 1),
            "uint8": ("B", 1),
            "short": ("h", 2),
            "int16": ("h", 2),
            "ushort": ("H", 2),
            "uint16": ("H", 2),
            "int": ("i", 4),
            "int32": ("i", 4),
            "uint": ("I", 4),
            "uint32": ("I", 4),
            "float": ("f", 4),
            "float32": ("f", 4),
            "double": ("d", 8),
            "float64": ("d", 8),
        }
        fmt_parts = []
        stride = 0
        for typ, _name in props:
            code, size = type_defs.get(typ, ("f", 4))
            fmt_parts.append(code)
            stride += size
        if len(fmt_parts) < 3 or stride <= 0:
            return []
        row_struct = struct.Struct("<" + "".join(fmt_parts))
        pts = []
        for _ in range(vertex_count):
            row = f.read(stride)
            if len(row) != stride:
                break
            vals = row_struct.unpack(row)
            pts.append((float(vals[0]), float(vals[1]), float(vals[2])))
        return pts


def _y_bounds(path: Path) -> dict[str, float | int | None]:
    pts = _read_ply_xyz(path)
    if not pts:
        return {"n": 0, "min_y": None, "max_y": None}
    ys = [p[1] for p in pts]
    return {"n": len(pts), "min_y": min(ys), "max_y": max(ys)}


def _z_bounds(path: Path) -> dict[str, float | int | None]:
    pts = _read_ply_xyz(path)
    if not pts:
        return {"n": 0, "min_z": None, "max_z": None}
    zs = [p[2] for p in pts]
    return {"n": len(pts), "min_z": min(zs), "max_z": max(zs)}


def audit_package(package_root: Path, nsamples: int, require_gt_target: bool = True) -> dict[str, Any]:
    missing: list[str] = []

    for rel in ["metadata", "samples", "point_clouds", "GT_package"]:
        _exists(package_root, rel, missing)
    _exists(package_root, "search_volume.json", missing)
    _exists(package_root, "search_volume_belief_prism.ply", missing)
    _exists(package_root, "search_volume_belief_prism.json", missing)
    _exists(package_root, "crop.png", missing)
    _exists(package_root, "crop.ply", missing)

    for name in METADATA_FILES:
        _exists(package_root, f"metadata/{name}", missing)

    for name in GT_WITH_OBJECT_FILES:
        if require_gt_target or not name.startswith("GT_target_object"):
            _exists(package_root, f"GT_package/{name}", missing)

    for rel in [
        "point_clouds/occupancy",
        "point_clouds/segmentations",
    ]:
        _exists(package_root, rel, missing)

    counts = {
        "samples": _count(package_root, "samples/sample_*.png"),
        "segmentations": _count(package_root, "segmentations/segmentation_*.png"),
        "depths": _count(package_root, "depths/depth_*.png"),
        "point_clouds_rgb": _count(package_root, "point_clouds/rgb/sample_*.ply"),
        "point_clouds_occupancy": _count(package_root, "point_clouds/occupancy/sample_*.ply"),
        "point_clouds_segmentations": _count(package_root, "point_clouds/segmentations/sample_*.ply"),
        "untransformed_occupancy": _count(package_root, "untransformed_clouds/occupancy/sample_*.ply"),
        "untransformed_segmentations": _count(package_root, "untransformed_clouds/segmentations/sample_*.ply"),
        "verification_sample_clouds": _count(package_root, "verification_3D/sample_*_search_volume_check.ply"),
        "npz_files": _count(package_root, "**/*.npz"),
    }
    expected_counts = {
        key: nsamples
        for key in [
            "samples",
            "point_clouds_occupancy",
            "point_clouds_segmentations",
        ]
    }
    expected_counts["point_clouds_rgb"] = 0
    expected_counts["segmentations"] = 0
    expected_counts["depths"] = 0
    expected_counts["untransformed_occupancy"] = 0
    expected_counts["untransformed_segmentations"] = 0
    expected_counts["verification_sample_clouds"] = 0
    count_mismatches = {
        key: {"expected": expected, "actual": counts.get(key)}
        for key, expected in expected_counts.items()
        if counts.get(key) != expected
    }
    if counts["npz_files"] != 0:
        count_mismatches["npz_files"] = {"expected": 0, "actual": counts["npz_files"]}
    for rel in ["segmentations", "depths", "untransformed_clouds", "verification_3D", "point_clouds/rgb"]:
        if (package_root / rel).exists():
            count_mismatches[f"{rel}_directory"] = {"expected": "absent", "actual": "present"}

    coordinate_checks = {
        "crop_ply": _y_bounds(package_root / "crop.ply"),
        "gt_observation": _y_bounds(package_root / "GT_package" / "GT_observation_unprojected_point_cloud.ply"),
        "gt_target_object": _y_bounds(package_root / "GT_package" / "GT_target_object_point_cloud.ply"),
        "sample_occupancy_no_below_floor_outliers": True,
        "sample_segmentation_no_below_floor_outliers": True,
        "sample_occupancy_z_bounds": [],
        "sample_segmentation_z_bounds": [],
    }
    for pattern, key, bounds_key in [
        ("point_clouds/occupancy/sample_*.ply", "sample_occupancy_no_below_floor_outliers", "sample_occupancy_z_bounds"),
        ("point_clouds/segmentations/sample_*.ply", "sample_segmentation_no_below_floor_outliers", "sample_segmentation_z_bounds"),
    ]:
        for path in sorted(package_root.glob(pattern)):
            bounds = _z_bounds(path)
            coordinate_checks[bounds_key].append({"path": str(path.relative_to(package_root)), **bounds})
            if bounds["n"] and bounds["min_z"] is not None and bounds["min_z"] < -0.01:
                coordinate_checks[key] = False

    if not coordinate_checks["sample_occupancy_no_below_floor_outliers"]:
        count_mismatches["sample_occupancy_floor_cleanup"] = {"expected": "min_z >= -0.01 after final +90deg X handoff rotation", "actual": "below floor"}
    if not coordinate_checks["sample_segmentation_no_below_floor_outliers"]:
        count_mismatches["sample_segmentation_floor_cleanup"] = {"expected": "min_z >= -0.01 after final +90deg X handoff rotation", "actual": "below floor"}

    search_volume: dict[str, Any] = {}
    search_volume_path = package_root / "search_volume.json"
    if search_volume_path.exists():
        try:
            search_volume = json.loads(search_volume_path.read_text())
        except json.JSONDecodeError:
            missing.append("search_volume.json:invalid_json")
    polygon_xz = search_volume.get("polygon_xz")
    belief_aabb = search_volume.get("belief_aabb") or search_volume.get("aabb")
    if not isinstance(polygon_xz, list) or len(polygon_xz) < 3:
        count_mismatches["search_volume_polygon_xz"] = {"expected": ">= 3 vertices", "actual": polygon_xz}
    if not isinstance(belief_aabb, dict):
        count_mismatches["search_volume_belief_aabb"] = {"expected": "object", "actual": belief_aabb}

    stage_gate: dict[str, Any] = {}
    stage_path = package_root / "metadata" / "stage_gate_report.json"
    if stage_path.exists():
        try:
            stage_gate = json.loads(stage_path.read_text()).get("stage_gate", {})
        except json.JSONDecodeError:
            missing.append("metadata/stage_gate_report.json:invalid_json")

    return {
        "package_root": str(package_root),
        "nsamples": nsamples,
        "require_gt_target": require_gt_target,
        "pass": not missing and not count_mismatches,
        "missing": missing,
        "counts": counts,
        "count_mismatches": count_mismatches,
        "coordinate_checks": coordinate_checks,
        "stage_gate_pass": bool(stage_gate.get("pass", False)),
        "stage_gate": stage_gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit package tree against docs/workbook.md contract.")
    parser.add_argument("package_root", type=Path)
    parser.add_argument("--nsamples", type=int, default=100)
    parser.add_argument("--no-gt-target", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    report = audit_package(args.package_root, args.nsamples, require_gt_target=not args.no_gt_target)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n")
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
