#!/usr/bin/env python3
"""Apply a strict statistical outlier removal pass to an ASCII PLY point cloud."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np


def parse_header(lines: list[str]) -> tuple[int, int, list[str], list[str]]:
    if not lines or lines[0].strip() != "ply":
        raise ValueError("expected ASCII PLY starting with 'ply'")
    if len(lines) < 2 or lines[1].strip() != "format ascii 1.0":
        raise ValueError("only ASCII PLY format 1.0 is supported")

    vertex_count: int | None = None
    vertex_props: list[str] = []
    in_vertex = False
    end_idx: int | None = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("element "):
            parts = stripped.split()
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
            elif parts[1] != "vertex" and int(parts[2]) > 0:
                raise ValueError(f"cannot preserve non-vertex element after filtering: {stripped}")
        elif in_vertex and stripped.startswith("property "):
            parts = stripped.split()
            vertex_props.append(parts[-1])
        elif stripped == "end_header":
            end_idx = idx
            break

    if vertex_count is None or end_idx is None:
        raise ValueError("missing vertex element or end_header")
    for required in ("x", "y", "z"):
        if required not in vertex_props:
            raise ValueError(f"missing vertex property {required!r}")
    return vertex_count, end_idx, vertex_props, lines[: end_idx + 1]


def read_ascii_ply(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    vertex_count, end_idx, vertex_props, header = parse_header(lines)
    raw_rows = lines[end_idx + 1 : end_idx + 1 + vertex_count]
    if len(raw_rows) != vertex_count:
        raise ValueError(f"expected {vertex_count} vertex rows, found {len(raw_rows)}")

    x_idx = vertex_props.index("x")
    y_idx = vertex_props.index("y")
    z_idx = vertex_props.index("z")
    xyz = np.empty((vertex_count, 3), dtype=np.float64)
    for idx, row in enumerate(raw_rows):
        parts = row.split()
        if len(parts) < len(vertex_props):
            raise ValueError(f"vertex row {idx} has too few columns")
        xyz[idx] = (float(parts[x_idx]), float(parts[y_idx]), float(parts[z_idx]))
    return header, raw_rows, xyz


def write_ascii_ply(path: Path, header: list[str], rows: list[str]) -> None:
    out_header: list[str] = []
    for line in header:
        if line.startswith("element vertex "):
            out_header.append(f"element vertex {len(rows)}")
        else:
            out_header.append(line)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(out_header + rows) + "\n", encoding="utf-8")
    tmp.replace(path)


def kth_mean_distances(xyz: np.ndarray, k: int, chunk_size: int) -> np.ndarray:
    n_points = xyz.shape[0]
    if n_points <= 1:
        return np.zeros(n_points, dtype=np.float64)
    k = min(k, n_points - 1)
    means = np.empty(n_points, dtype=np.float64)
    for start in range(0, n_points, chunk_size):
        stop = min(start + chunk_size, n_points)
        chunk = xyz[start:stop]
        diff = chunk[:, None, :] - xyz[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)
        local_idx = np.arange(stop - start)
        dist2[local_idx, start + local_idx] = np.inf
        nearest = np.partition(dist2, kth=k - 1, axis=1)[:, :k]
        means[start:stop] = np.sqrt(nearest).mean(axis=1)
    return means


def build_keep_mask(scores: np.ndarray, std_ratio: float, max_keep_quantile: float | None) -> tuple[np.ndarray, dict[str, float]]:
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median)))
    robust_sigma = 1.4826 * mad
    mean = float(np.mean(scores))
    std = float(np.std(scores))

    robust_threshold = median + std_ratio * robust_sigma
    standard_threshold = mean + std_ratio * std
    threshold = min(robust_threshold, standard_threshold)
    if max_keep_quantile is not None:
        threshold = min(threshold, float(np.quantile(scores, max_keep_quantile)))

    keep = scores <= threshold
    stats = {
        "median_knn_mean_m": median,
        "mad_knn_mean_m": mad,
        "robust_sigma_m": robust_sigma,
        "mean_knn_mean_m": mean,
        "std_knn_mean_m": std,
        "threshold_m": float(threshold),
    }
    return keep, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=24)
    parser.add_argument("--std-ratio", type=float, default=0.20)
    parser.add_argument("--max-keep-quantile", type=float, default=0.90)
    parser.add_argument("--min-keep-fraction", type=float, default=0.35)
    parser.add_argument("--chunk-size", type=int, default=1024)
    args = parser.parse_args()

    if args.neighbors < 2:
        raise SystemExit("--neighbors must be at least 2")
    if not 0.0 < args.min_keep_fraction <= 1.0:
        raise SystemExit("--min-keep-fraction must be in (0, 1]")
    if args.max_keep_quantile is not None and not 0.0 < args.max_keep_quantile <= 1.0:
        raise SystemExit("--max-keep-quantile must be in (0, 1]")

    header, rows, xyz = read_ascii_ply(args.input)
    scores = kth_mean_distances(xyz, args.neighbors, args.chunk_size)
    keep, stats = build_keep_mask(scores, args.std_ratio, args.max_keep_quantile)

    min_keep = max(1, int(math.ceil(len(rows) * args.min_keep_fraction)))
    if int(keep.sum()) < min_keep:
        order = np.argsort(scores)
        keep = np.zeros(len(rows), dtype=bool)
        keep[order[:min_keep]] = True
        stats["threshold_m"] = float(scores[order[min_keep - 1]])
        stats["min_keep_floor_applied"] = 1.0
    else:
        stats["min_keep_floor_applied"] = 0.0

    kept_rows = [row for row, keep_row in zip(rows, keep, strict=True) if keep_row]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_ascii_ply(args.output, header, kept_rows)

    print({
        "input": str(args.input),
        "output": str(args.output),
        "neighbors": args.neighbors,
        "std_ratio": args.std_ratio,
        "max_keep_quantile": args.max_keep_quantile,
        "n_input": len(rows),
        "n_output": len(kept_rows),
        "n_removed": len(rows) - len(kept_rows),
        **stats,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
