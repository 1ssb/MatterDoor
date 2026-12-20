#!/usr/bin/env python3
"""Build a cleaned 3D-only bundle from one aligned planner sidecar.

The output intentionally contains only aligned 3D point-cloud data:

- GT_mesh.ply
- GT_observed.ply
- samples/occupancy/sample_XX.ply
- samples/segmentations/sample_XX.ply

Each cloud is cleaned with the same high-level contract:
finite XYZ -> floor-band removal in canonical z-up frame -> voxel compaction ->
grid-based statistical outlier removal -> optional point cap.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from build_one_package_depth_aligned_sidecar import (  # noqa: E402
    Point,
    depth_stats,
    read_json,
    read_ply_points,
    stable_subsample_points,
    voxel_downsample_points,
    write_xyz_ply_atomic,
)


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


def merge_bounds(rows: list[dict[str, Any]], kinds: set[str]) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "min_x": None,
        "min_y": None,
        "min_z": None,
        "max_x": None,
        "max_y": None,
        "max_z": None,
    }
    for row in rows:
        if row.get("kind") not in kinds:
            continue
        if not all(isinstance(row.get(key), int | float) for key in out):
            continue
        for key in out:
            value = float(row[key])
            current = out[key]
            if key.startswith("min_"):
                out[key] = value if current is None else min(current, value)
            else:
                out[key] = value if current is None else max(current, value)
    return out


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


def finite_points(points: list[Point]) -> list[Point]:
    return [p for p in points if all(math.isfinite(v) for v in p)]


def floor_clip(points: list[Point], floor_band_m: float) -> list[Point]:
    return [(x, y, z) for x, y, z in points if z > floor_band_m]


def grid_sor(points: list[Point], cell_size: float, neighbors: int, std_ratio: float, min_points: int) -> tuple[list[Point], dict[str, Any]]:
    stats: dict[str, Any] = {
        "policy": "voxel_neighborhood_statistical_support_filter",
        "grid_cell_size_m": float(cell_size),
        "neighbors": int(neighbors),
        "std_ratio": float(std_ratio),
        "min_points": int(min_points),
    }
    if len(points) < min_points:
        stats.update({"n_after_sor": len(points), "n_sor_removed": 0, "mean_neighbor_support": None, "support_threshold": None})
        return points, stats

    inv = 1.0 / max(cell_size, 1e-4)
    point_cells = [(math.floor(x * inv), math.floor(y * inv), math.floor(z * inv)) for x, y, z in points]
    occupied = set(point_cells)
    shell = 1
    offsets = [
        (dx, dy, dz)
        for dx in range(-shell, shell + 1)
        for dy in range(-shell, shell + 1)
        for dz in range(-shell, shell + 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    supports: list[int] = []
    for key in point_cells:
        support = sum(1 for dx, dy, dz in offsets if (key[0] + dx, key[1] + dy, key[2] + dz) in occupied)
        supports.append(support)

    if not supports:
        stats.update({"n_after_sor": len(points), "n_sor_removed": 0, "mean_neighbor_support": None, "support_threshold": None})
        return points, stats
    mu = sum(supports) / len(supports)
    sigma = math.sqrt(sum((v - mu) ** 2 for v in supports) / len(supports))
    threshold = max(1.0, mu - std_ratio * sigma)
    cleaned = [point for point, support in zip(points, supports, strict=True) if support >= threshold]
    stats.update(
        {
            "n_after_sor": len(cleaned),
            "n_sor_removed": len(points) - len(cleaned),
            "mean_neighbor_support": mu,
            "std_neighbor_support": sigma,
            "support_threshold": threshold,
        }
    )
    return cleaned, stats


def clean_cloud(points: list[Point], *, floor_band_m: float, voxel_size_m: float, max_points: int, args: argparse.Namespace) -> tuple[list[Point], dict[str, Any]]:
    stats: dict[str, Any] = {
        "n_input": len(points),
        "floor_band_m": float(floor_band_m),
        "voxel_size_m": float(voxel_size_m),
        "max_points": int(max_points),
    }
    pts = finite_points(points)
    stats["n_after_finite"] = len(pts)
    pts = floor_clip(pts, floor_band_m)
    stats["n_after_floor_clip"] = len(pts)
    pts = voxel_downsample_points(pts, voxel_size_m)
    stats["n_after_voxel"] = len(pts)
    pts, sor_stats = grid_sor(
        pts,
        cell_size=max(voxel_size_m * 2.5, args.sor_cell_size_m),
        neighbors=args.sor_neighbors,
        std_ratio=args.sor_std_ratio,
        min_points=args.sor_min_points,
    )
    stats.update(sor_stats)
    pts = stable_subsample_points(pts, max_points)
    stats["n_output"] = len(pts)
    stats.update(bounds(pts))
    if pts:
        zs = [p[2] for p in pts]
        stats["p01_z"] = percentile(zs, 0.01)
        stats["median_z"] = percentile(zs, 0.5)
        stats["floor_band_residual_fraction"] = sum(1 for z in zs if z <= floor_band_m) / len(zs)
    else:
        stats["p01_z"] = None
        stats["median_z"] = None
        stats["floor_band_residual_fraction"] = None
    return pts, stats


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cloud_specs(source: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "kind": "GT_mesh",
            "source": source / "GT_package/mesh_oriented.ply",
            "dest": Path("GT_mesh.ply"),
            "floor_band_m": args.gt_mesh_floor_band_m,
            "voxel_size_m": args.gt_mesh_voxel_size_m,
            "max_points": args.max_gt_mesh_points,
        },
        {
            "kind": "GT_observed",
            "source": source / "GT_package/GT_observation_unprojected_point_cloud.ply",
            "dest": Path("GT_observed.ply"),
            "floor_band_m": args.gt_observed_floor_band_m,
            "voxel_size_m": args.gt_observed_voxel_size_m,
            "max_points": args.max_gt_observed_points,
        },
        {
            "kind": "search_volume",
            "source": source / "search_volume_belief_prism.ply",
            "dest": Path("search_volume_belief_prism.ply"),
            "floor_band_m": -1.0,
            "voxel_size_m": 0.0,
            "max_points": 100000,
        },
        {
            "kind": "GT_target_bbox",
            "source": source / "GT_package/GT_target_object_bbox.ply",
            "dest": Path("GT_target_object_bbox.ply"),
            "floor_band_m": -1.0,
            "voxel_size_m": 0.0,
            "max_points": 100000,
        },
    ]
    for path in sorted((source / "point_clouds/occupancy").glob("sample_*.ply")):
        specs.append(
            {
                "kind": "sample_occupancy",
                "source": path,
                "dest": Path("samples/occupancy") / path.name,
                "floor_band_m": args.sample_floor_band_m,
                "voxel_size_m": args.sample_voxel_size_m,
                "max_points": args.max_sample_points,
            }
        )
    for path in sorted((source / "point_clouds/segmentations").glob("sample_*.ply")):
        specs.append(
            {
                "kind": "sample_segmentation",
                "source": path,
                "dest": Path("samples/segmentations") / path.name,
                "floor_band_m": args.segmentation_floor_band_m,
                "voxel_size_m": args.segmentation_voxel_size_m,
                "max_points": args.max_segmentation_points,
            }
        )
    return specs


def parse_depth_alignment(source: Path) -> tuple[Point, Point]:
    summary = read_json(source / "alignment_metadata/depth_alignment_summary.json")
    alignment = summary.get("depth_alignment") if isinstance(summary.get("depth_alignment"), dict) else {}
    axis = alignment.get("depth_axis_xyz")
    origin = alignment.get("camera_origin_xyz")
    if not (isinstance(axis, list) and len(axis) == 3):
        axis = [0.0, -1.0, 0.0]
    if not (isinstance(origin, list) and len(origin) == 3):
        origin = [0.0, 0.0, 0.0]
    return (float(origin[0]), float(origin[1]), float(origin[2])), (float(axis[0]), float(axis[1]), float(axis[2]))


def build_bundle(args: argparse.Namespace) -> dict[str, Any]:
    source = args.source_package
    out = args.out_root / source.name
    out.mkdir(parents=True, exist_ok=True)
    origin, depth_axis = parse_depth_alignment(source)

    rows: list[dict[str, Any]] = []
    for spec in cloud_specs(source, args):
        points = read_ply_points(spec["source"])
        cleaned, stats = clean_cloud(
            points,
            floor_band_m=float(spec["floor_band_m"]),
            voxel_size_m=float(spec["voxel_size_m"]),
            max_points=int(spec["max_points"]),
            args=args,
        )
        write_xyz_ply_atomic(out / spec["dest"], cleaned)
        depth = depth_stats(cleaned, origin, depth_axis)
        is_empty_segmentation = spec["kind"] == "sample_segmentation" and not cleaned
        is_pass = (
            (bool(cleaned) or is_empty_segmentation)
            and stats.get("floor_band_residual_fraction") in {0, 0.0, None}
        )
        row = {
            "kind": spec["kind"],
            "source": str(spec["source"]),
            "dest": str(spec["dest"]),
            **stats,
            "depth_min": depth.get("min"),
            "depth_p99": depth.get("p99"),
            "depth_max": depth.get("max"),
            "pass": is_pass,
            "warning": "empty_segmentation_cloud" if is_empty_segmentation else "",
        }
        rows.append(row)

    all_sample_union_bounds = merge_bounds(rows, {"sample_occupancy", "sample_segmentation"})
    sample_union_bounds = merge_bounds(rows, {"sample_segmentation"})
    target_bbox_bounds = bounds(read_ply_points(source / "GT_package/GT_target_object_bbox.ply"))
    target_bbox_inside_sample_union = bbox_inside_bounds(target_bbox_bounds, sample_union_bounds, args.bbox_union_margin_m)
    target_bbox_sample_union_gap_m = aabb_gap_m(target_bbox_bounds, sample_union_bounds)
    coverage_failure = target_bbox_inside_sample_union is not True

    verification = {
        "source_package": str(source),
        "output_package": str(out),
        "coordinate_frame": "aligned_ply_handoff_frame: x,y floor-plane coordinates; z height; floor plane z=0",
        "cleaning_policy": "finite -> z floor-band removal -> voxel compaction -> grid statistical outlier removal -> cap",
        "expected_counts": {
            "sample_occupancy": 100,
            "sample_segmentation": 100,
            "gt_named_clouds": ["GT_mesh.ply", "GT_observed.ply", "GT_target_object_bbox.ply"],
        },
        "actual_counts": {
            "sample_occupancy": sum(1 for row in rows if row["kind"] == "sample_occupancy"),
            "sample_segmentation": sum(1 for row in rows if row["kind"] == "sample_segmentation"),
            "gt_named_clouds": sum(1 for row in rows if row["kind"] in {"GT_mesh", "GT_observed", "GT_target_bbox"}),
        },
        "sample_union_policy": "target containment uses sample_segmentation bounds only; occupancy is diagnostic background support",
        "sample_union_bounds": sample_union_bounds,
        "all_sample_union_bounds": all_sample_union_bounds,
        "target_bbox_bounds": target_bbox_bounds,
        "target_bbox_inside_sample_union": target_bbox_inside_sample_union,
        "target_bbox_sample_union_gap_m": target_bbox_sample_union_gap_m,
        "target_bbox_union_margin_m": args.bbox_union_margin_m,
        "target_bbox_coverage_failure": coverage_failure,
        "failures": [row for row in rows if not row["pass"]],
    }
    verification["pass"] = (
        verification["actual_counts"]["sample_occupancy"] == 100
        and verification["actual_counts"]["sample_segmentation"] == 100
        and verification["actual_counts"]["gt_named_clouds"] == 3
        and not verification["failures"]
        and not coverage_failure
    )

    meta = out / "verification"
    meta.mkdir(parents=True, exist_ok=True)
    write_csv(meta / "clean_3d_manifest.csv", rows)
    (meta / "verification_summary.json").write_text(json.dumps(verification, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "README.md").write_text(
        "# Clean 3D-only aligned bundle\n\n"
        "Coordinate frame: x,y are floor-plane coordinates, z is height, and the floor plane is z=0.\n\n"
        "Contents:\n"
        "- GT_mesh.ply\n"
        "- GT_observed.ply\n"
        "- search_volume_belief_prism.ply\n"
        "- GT_target_object_bbox.ply\n"
        "- samples/occupancy/sample_00.ply ... sample_99.ply\n"
        "- samples/segmentations/sample_00.ply ... sample_99.ply\n"
        "- verification/clean_3d_manifest.csv\n"
        "- verification/verification_summary.json\n",
        encoding="utf-8",
    )
    return verification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-package",
        type=Path,
        default=Path(
            "shared/planner_package_depth_aligned_one_max/"
            "1LXtFkjw3qL_d2a0481db3044dfbac40244bdbf9f9e1_i1_2__tv__on_image_outside_crop__obj342"
        ),
    )
    parser.add_argument("--out-root", type=Path, default=Path("shared/clean_3d_only_aligned_one_max"))
    parser.add_argument("--gt-mesh-floor-band-m", type=float, default=0.05)
    parser.add_argument("--gt-observed-floor-band-m", type=float, default=0.05)
    parser.add_argument("--sample-floor-band-m", type=float, default=0.05)
    parser.add_argument("--segmentation-floor-band-m", type=float, default=0.02)
    parser.add_argument("--gt-mesh-voxel-size-m", type=float, default=0.035)
    parser.add_argument("--gt-observed-voxel-size-m", type=float, default=0.04)
    parser.add_argument("--sample-voxel-size-m", type=float, default=0.05)
    parser.add_argument("--segmentation-voxel-size-m", type=float, default=0.04)
    parser.add_argument("--max-gt-mesh-points", type=int, default=180000)
    parser.add_argument("--max-gt-observed-points", type=int, default=120000)
    parser.add_argument("--max-sample-points", type=int, default=30000)
    parser.add_argument("--max-segmentation-points", type=int, default=20000)
    parser.add_argument("--sor-cell-size-m", type=float, default=0.12)
    parser.add_argument("--sor-neighbors", type=int, default=8)
    parser.add_argument("--sor-std-ratio", type=float, default=2.2)
    parser.add_argument("--sor-min-points", type=int, default=80)
    parser.add_argument("--bbox-union-margin-m", type=float, default=0.10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_bundle(args)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
