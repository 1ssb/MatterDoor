#!/usr/bin/env python3
"""Render top-down BEV heatmaps for final planner packages.

The renderer is sidecar-only: it reads cleaned planner packages and writes SVG
diagnostics under a separate output root. It does not mutate package contents.
Each BEV overlays:

- GT_mesh density in gray;
- GT_observed density in blue;
- sample occupancy density in orange/red;
- target object bbox as a green rectangle;
- search volume footprint as a purple outline.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import struct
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


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_ply_header(f: Any) -> tuple[str, int, list[tuple[str, ...]], list[dict[str, Any]]]:
    if f.readline().strip() != b"ply":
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
            count = int(parts[2]) if parts[2].isdigit() else 0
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


def read_ply_points(path: Path, max_points: int = 0) -> list[Point]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        fmt, vertex_count, vertex_props, _elements = read_ply_header(f)
        if not fmt or vertex_count <= 0:
            return []
        if fmt == "ascii":
            return read_ascii_points(f, vertex_count, vertex_props, max_points)
        if fmt == "binary_little_endian":
            return read_binary_points(f, vertex_count, vertex_props, max_points)
    return []


def keep_index(idx: int, count: int, max_points: int) -> bool:
    if max_points <= 0 or count <= max_points:
        return True
    step = max(1, math.ceil(count / max_points))
    return idx % step == 0


def read_ascii_points(f: Any, vertex_count: int, vertex_props: list[tuple[str, ...]], max_points: int) -> list[Point]:
    names = [prop[2] for prop in vertex_props if len(prop) >= 3 and prop[0] == "scalar"]
    try:
        x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
    except ValueError:
        return []
    needed = max(x_idx, y_idx, z_idx)
    points: list[Point] = []
    for idx in range(vertex_count):
        raw = f.readline()
        if not raw:
            break
        if not keep_index(idx, vertex_count, max_points):
            continue
        fields = raw.decode("ascii", errors="replace").split()
        if len(fields) <= needed:
            continue
        try:
            point = (float(fields[x_idx]), float(fields[y_idx]), float(fields[z_idx]))
        except ValueError:
            continue
        if all(math.isfinite(value) for value in point):
            points.append(point)
    return points[:max_points] if max_points > 0 else points


def read_binary_points(f: Any, vertex_count: int, vertex_props: list[tuple[str, ...]], max_points: int) -> list[Point]:
    layout = scalar_layout(vertex_props)
    if layout is None:
        return []
    struct_fmt, stride, names = layout
    try:
        x_idx, y_idx, z_idx = names.index("x"), names.index("y"), names.index("z")
    except ValueError:
        return []
    row_struct = struct.Struct(struct_fmt)
    points: list[Point] = []
    for idx in range(vertex_count):
        row = f.read(stride)
        if len(row) != stride:
            break
        if not keep_index(idx, vertex_count, max_points):
            continue
        values = row_struct.unpack(row)
        point = (float(values[x_idx]), float(values[y_idx]), float(values[z_idx]))
        if all(math.isfinite(value) for value in point):
            points.append(point)
    return points[:max_points] if max_points > 0 else points


def bounds_xy(point_sets: list[list[Point]], pad_ratio: float = 0.04) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for points in point_sets:
        xs.extend(point[0] for point in points)
        ys.extend(point[1] for point in points)
    if not xs or not ys:
        return -1.0, -1.0, 1.0, 1.0
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    pad = span * pad_ratio
    return min_x - pad, min_y - pad, max_x + pad, max_y + pad


def grid_density(
    points: list[Point],
    bounds: tuple[float, float, float, float],
    cells: int,
) -> list[list[int]]:
    min_x, min_y, max_x, max_y = bounds
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    grid = [[0 for _ in range(cells)] for _ in range(cells)]
    for x, y, _z in points:
        ix = min(cells - 1, max(0, int((x - min_x) / span_x * cells)))
        iy = min(cells - 1, max(0, int((y - min_y) / span_y * cells)))
        grid[cells - 1 - iy][ix] += 1
    return grid


def max_grid(grid: list[list[int]]) -> int:
    return max((max(row) for row in grid), default=0)


def svg_density_layer(grid: list[list[int]], color: tuple[int, int, int], opacity: float, cell_px: float) -> str:
    max_value = max_grid(grid)
    if max_value <= 0:
        return ""
    r, g, b = color
    parts: list[str] = []
    for row_idx, row in enumerate(grid):
        for col_idx, value in enumerate(row):
            if value <= 0:
                continue
            alpha = opacity * math.log1p(value) / math.log1p(max_value)
            parts.append(
                f'<rect x="{col_idx * cell_px:.3f}" y="{row_idx * cell_px:.3f}" '
                f'width="{cell_px:.3f}" height="{cell_px:.3f}" '
                f'fill="rgb({r},{g},{b})" fill-opacity="{alpha:.3f}"/>'
            )
    return "\n".join(parts)


def project_xy(x: float, y: float, bounds: tuple[float, float, float, float], width: int) -> tuple[float, float]:
    min_x, min_y, max_x, max_y = bounds
    px = (x - min_x) / max(max_x - min_x, 1e-6) * width
    py = width - (y - min_y) / max(max_y - min_y, 1e-6) * width
    return px, py


def svg_polyline(points: list[Point], bounds: tuple[float, float, float, float], width: int, color: str, dash: str = "") -> str:
    if not points:
        return ""
    projected = [project_xy(x, y, bounds, width) for x, y, _z in points]
    if len(projected) >= 3:
        projected.append(projected[0])
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in projected)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"{dash_attr}/>'



def centroid(points: list[Point]) -> Point | None:
    if not points:
        return None
    n = float(len(points))
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n, sum(p[2] for p in points) / n)


def nice_grid_step(span_m: float, target_lines: int = 10) -> float:
    raw = max(span_m / max(target_lines, 1), 1e-6)
    exponent = math.floor(math.log10(raw))
    base = raw / (10**exponent)
    if base <= 1.0:
        nice = 1.0
    elif base <= 2.0:
        nice = 2.0
    elif base <= 5.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * (10**exponent)


def svg_metric_grid(bounds: tuple[float, float, float, float], width: int) -> str:
    min_x, min_y, max_x, max_y = bounds
    step = nice_grid_step(max(max_x - min_x, max_y - min_y))
    start_x = math.floor(min_x / step) * step
    start_y = math.floor(min_y / step) * step
    parts: list[str] = []
    x = start_x
    while x <= max_x + step * 0.5:
        px0, py0 = project_xy(x, min_y, bounds, width)
        px1, py1 = project_xy(x, max_y, bounds, width)
        opacity = 0.45 if abs(x) < step * 0.25 else 0.16
        color = "#f9fafb" if abs(x) < step * 0.25 else "#cbd5e1"
        parts.append(f'<line x1="{px0:.2f}" y1="{py0:.2f}" x2="{px1:.2f}" y2="{py1:.2f}" stroke="{color}" stroke-opacity="{opacity}" stroke-width="1"/>')
        parts.append(f'<text x="{px0 + 3:.2f}" y="{width - 6:.2f}" fill="#cbd5e1" fill-opacity="0.65" font-size="11" font-family="monospace">x={x:.1f}m</text>')
        x += step
    y = start_y
    while y <= max_y + step * 0.5:
        px0, py0 = project_xy(min_x, y, bounds, width)
        px1, py1 = project_xy(max_x, y, bounds, width)
        opacity = 0.45 if abs(y) < step * 0.25 else 0.16
        color = "#f9fafb" if abs(y) < step * 0.25 else "#cbd5e1"
        parts.append(f'<line x1="{px0:.2f}" y1="{py0:.2f}" x2="{px1:.2f}" y2="{py1:.2f}" stroke="{color}" stroke-opacity="{opacity}" stroke-width="1"/>')
        parts.append(f'<text x="6" y="{py0 - 3:.2f}" fill="#cbd5e1" fill-opacity="0.65" font-size="11" font-family="monospace">y={y:.1f}m</text>')
        y += step
    parts.append(f'<text x="14" y="{width - 18}" fill="#e5e7eb" font-size="13" font-family="monospace">grid={step:g}m</text>')
    return "\n".join(parts)


def svg_star(point: Point | None, bounds: tuple[float, float, float, float], width: int, color: str, label: str) -> str:
    if point is None:
        return ""
    px, py = project_xy(point[0], point[1], bounds, width)
    r_outer = 13.0
    r_inner = 5.5
    vertices = []
    for idx in range(10):
        angle = -math.pi / 2 + idx * math.pi / 5
        radius = r_outer if idx % 2 == 0 else r_inner
        vertices.append((px + math.cos(angle) * radius, py + math.sin(angle) * radius))
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in vertices)
    safe_label = html.escape(label)
    return (
        f'<polygon points="{coords}" fill="{color}" stroke="#111827" stroke-width="2"/>'
        f'<text x="{px + 15:.2f}" y="{py - 10:.2f}" fill="{color}" font-size="14" font-family="monospace">{safe_label}</text>'
    )

def svg_bbox(points: list[Point], bounds: tuple[float, float, float, float], width: int) -> str:
    if not points:
        return ""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x0, y0 = project_xy(min(xs), max(ys), bounds, width)
    x1, y1 = project_xy(max(xs), min(ys), bounds, width)
    return (
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{x1 - x0:.2f}" height="{y1 - y0:.2f}" '
        'fill="none" stroke="#00ff8a" stroke-width="4"/>'
    )


def write_package_bev(package_dir: Path, aligned_dir: Path, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    gt_mesh = read_ply_points(package_dir / "GT_mesh.ply", args.max_points_per_cloud)
    gt_observed = read_ply_points(package_dir / "GT_observed.ply", args.max_points_per_cloud)
    target_bbox = read_ply_points(aligned_dir / "GT_package/GT_target_object_bbox.ply", 0)
    search_volume = read_ply_points(package_dir / "search_volume_belief_prism.ply", 0)

    sample_points: list[Point] = []
    for sample in sorted((package_dir / "samples/occupancy").glob("sample_*.ply"))[: args.max_samples]:
        sample_points.extend(read_ply_points(sample, args.max_points_per_sample))

    all_bounds = bounds_xy([gt_mesh, gt_observed, target_bbox, search_volume, sample_points])
    target_center = centroid(target_bbox)
    gt_observed_center = centroid(gt_observed)
    cell_px = args.image_size / args.grid_cells
    layers = [
        svg_metric_grid(all_bounds, args.image_size),
        svg_density_layer(grid_density(gt_mesh, all_bounds, args.grid_cells), (160, 160, 160), 0.50, cell_px),
        svg_density_layer(grid_density(gt_observed, all_bounds, args.grid_cells), (40, 130, 255), 0.70, cell_px),
        svg_density_layer(grid_density(sample_points, all_bounds, args.grid_cells), (255, 90, 20), 0.75, cell_px),
        svg_polyline(search_volume, all_bounds, args.image_size, "#a855f7", "10 7"),
        svg_bbox(target_bbox, all_bounds, args.image_size),
        svg_star(target_center, all_bounds, args.image_size, "#facc15", "GT bbox center"),
        svg_star(gt_observed_center, all_bounds, args.image_size, "#38bdf8", "GT observed center"),
    ]
    title = html.escape(package_dir.name)
    legend = (
        '<text x="14" y="24" fill="#e5e7eb" font-size="18" font-family="monospace">'
        f"{title}</text>"
        '<text x="14" y="50" fill="#d1d5db" font-size="14" font-family="monospace">'
        "gray=GT_mesh blue=GT_observed orange=samples green=bbox yellow*=GT bbox center cyan*=GT observed purple=search volume</text>"
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{args.image_size}" height="{args.image_size}" '
        f'viewBox="0 0 {args.image_size} {args.image_size}">\n'
        '<rect width="100%" height="100%" fill="#111827"/>\n'
        + "\n".join(layer for layer in layers if layer)
        + "\n"
        + legend
        + "\n</svg>\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bev_topdown.svg"
    out_path.write_text(svg, encoding="utf-8")
    return {
        "package": package_dir.name,
        "output": str(out_path),
        "gt_mesh_points": len(gt_mesh),
        "gt_observed_points": len(gt_observed),
        "sample_points": len(sample_points),
        "bbox_points": len(target_bbox),
        "search_volume_points": len(search_volume),
    }


def package_names(args: argparse.Namespace) -> list[str]:
    if args.packages:
        return args.packages
    if args.audit_manifest and args.only_warnings:
        rows = read_csv(args.audit_manifest)
        return [row["package"] for row in rows if row.get("warnings") and row.get("package")]
    return [path.name for path in sorted(args.clean_root.iterdir()) if path.is_dir()]


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ["package"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", type=Path, default=Path("shared/packaged_final_set"))
    parser.add_argument("--aligned-root", type=Path, default=Path("shared/planner_package_depth_aligned_all_max"))
    parser.add_argument("--out-root", type=Path, default=Path("shared/packaged_final_set_bev_heatmaps"))
    parser.add_argument("--audit-manifest", type=Path, default=Path("shared/packaged_final_set_audit_manifest.csv"))
    parser.add_argument("--only-warnings", action="store_true", help="Render only packages with audit warnings.")
    parser.add_argument("--packages", nargs="*", default=[])
    parser.add_argument("--image-size", type=int, default=1200)
    parser.add_argument("--grid-cells", type=int, default=260)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--max-points-per-sample", type=int, default=25000)
    parser.add_argument("--max-points-per-cloud", type=int, default=250000)
    parser.add_argument("--manifest", type=Path, default=Path("shared/packaged_final_set_bev_heatmaps_manifest.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    names = package_names(args)
    rows: list[dict[str, Any]] = []
    print(f"[bev-heatmap] start packages={len(names)} out_root={args.out_root}", flush=True)
    for index, name in enumerate(names, 1):
        package_dir = args.clean_root / name
        aligned_dir = args.aligned_root / name
        if not package_dir.exists():
            rows.append({"package": name, "status": "missing_clean_package"})
            print(f"[bev-heatmap] {index}/{len(names)} missing_clean_package {name}", flush=True)
            continue
        row = write_package_bev(package_dir, aligned_dir, args.out_root / name, args)
        row["status"] = "ok"
        rows.append(row)
        print(f"[bev-heatmap] {index}/{len(names)} ok {name} output={row['output']}", flush=True)
    write_manifest(args.manifest, rows)
    print(f"[bev-heatmap] done manifest={args.manifest}", flush=True)
    return 0 if all(row.get("status") == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
