#!/usr/bin/env python3
"""Export selected final-318 samples as RGB point clouds on demand.

This is intentionally a recovery/export tool, not part of the benchmark
package contract. Final shared packages keep RGB sample PNGs and slim XYZ
clouds, while high-volume RGB point clouds are generated only for selected
paper figures.

This version exports in the native expanded-camera frame:

- no floor-frame transform
- no review-handoff rotation
- no voxel/downsample cleanup
- optional statistical outlier cleanup only when --clean is passed
- text-contaminated samples are detected before any lift and skipped/failed

The script recovers task/sample metadata from the final package and camera
intrinsics/depth from the matching planner intermediate package.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARED_PACKAGES = ROOT / "shared" / "packages"
DEFAULT_INTERMEDIATE_ROOT = (
    ROOT / "outputs" / "full_benchmark_intermediates" / "planner_packages" / "with_object"
)


@dataclass(frozen=True)
class RuntimeDeps:
    np: Any
    Image: Any


def _deps() -> RuntimeDeps:
    try:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "This tool needs numpy and Pillow. Run it from the pipeline flux "
            "environment, e.g. `conda activate flux`."
        ) from exc
    return RuntimeDeps(np=np, Image=Image)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read JSON: {path}") from exc


def _resolve_package_dir(task_id: str, package_root: Path) -> Path:
    direct = package_root / task_id
    if direct.exists():
        return direct
    raise SystemExit(f"Package not found for task_id={task_id}: {direct}")


def _resolve_intermediate_dir(task_id: str, intermediate_root: Path) -> Path:
    direct = intermediate_root / task_id
    if direct.exists():
        return direct.resolve()
    raise SystemExit(
        "Planner intermediate package is required for native camera-frame RGB lifting. "
        f"Missing: {direct}"
    )


def _sample_records(package_dir: Path) -> list[dict[str, Any]]:
    meta = _load_json(package_dir / "metadata" / "point_clouds.json")
    samples = meta.get("samples")
    if not isinstance(samples, list):
        raise SystemExit(f"No sample records in {package_dir / 'metadata' / 'point_clouds.json'}")
    return [row for row in samples if isinstance(row, dict)]


def _parse_sample_spec(spec: str) -> list[int]:
    out: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            start, end = int(a), int(b)
            if end < start:
                raise SystemExit(f"Bad sample range: {chunk}")
            out.extend(range(start, end + 1))
        else:
            out.append(int(chunk))
    return sorted(set(out))


def _select_samples(records: list[dict[str, Any]], sample_spec: str | None, seed_spec: str | None) -> list[dict[str, Any]]:
    by_index = {int(row.get("index")): row for row in records if row.get("index") is not None}
    by_seed = {int(row.get("seed")): row for row in records if row.get("seed") is not None}
    selected: list[dict[str, Any]] = []
    if sample_spec:
        for idx in _parse_sample_spec(sample_spec):
            if idx not in by_index:
                raise SystemExit(f"Sample index {idx} not found in package metadata.")
            selected.append(by_index[idx])
    if seed_spec:
        for seed in _parse_sample_spec(seed_spec):
            if seed not in by_seed:
                raise SystemExit(f"Seed {seed} not found in package metadata.")
            selected.append(by_seed[seed])
    if not selected:
        raise SystemExit("Specify --sample or --seed.")
    seen: set[tuple[int, int]] = set()
    unique: list[dict[str, Any]] = []
    for row in selected:
        key = (int(row.get("index")), int(row.get("seed")))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def _load_intrinsics(intermediate_dir: Path, package_dir: Path) -> tuple[list[list[float]], dict[str, Any], str]:
    expanded = intermediate_dir / "metadata" / "camera_expanded.json"
    if expanded.exists():
        doc = _load_json(expanded)
        K = doc.get("K_expanded")
        if _is_matrix3(K):
            return K, doc, str(expanded)

    package_json = intermediate_dir / "metrics" / "package.json"
    if package_json.exists():
        doc = _load_json(package_json)
        intr = doc.get("intrinsics") if isinstance(doc.get("intrinsics"), dict) else {}
        K = intr.get("K_canvas")
        if _is_matrix3(K):
            return K, intr, str(package_json)

    gt_cam = package_dir / "metadata" / "GT_camera.json"
    if gt_cam.exists():
        doc = _load_json(gt_cam)
        K = doc.get("K_crop")
        if _is_matrix3(K):
            raise SystemExit(
                "Only crop intrinsics were found in the final package. Native sample lifting "
                "needs expanded-canvas intrinsics from planner intermediates. Checked: "
                f"{expanded} and {package_json}"
            )

    raise SystemExit(f"Could not recover expanded-canvas intrinsics for {package_dir.name}.")


def _is_matrix3(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(row, list) and len(row) == 3 for row in value)
    )


def _sample_image_path(package_dir: Path, intermediate_dir: Path, row: dict[str, Any]) -> Path:
    rel = row.get("image")
    if isinstance(rel, str) and (package_dir / rel).exists():
        return package_dir / rel
    seed = int(row["seed"])
    stem = f"s{seed:04d}"
    for cand in [
        intermediate_dir / "observations" / "gen" / f"{stem}.png",
        intermediate_dir / "observations" / "gen" / f"{stem}.jpg",
    ]:
        if cand.exists():
            return cand
    raise SystemExit(f"Could not find sample image for index={row.get('index')} seed={seed}.")


def _depth_path(intermediate_dir: Path, row: dict[str, Any]) -> Path:
    seed = int(row["seed"])
    stem = f"s{seed:04d}"
    path = intermediate_dir / "observations" / "depth" / f"{stem}_depth.npy"
    if path.exists():
        return path
    raise SystemExit(f"Could not find sample depth for index={row.get('index')} seed={seed}: {path}")


def _text_report(image_path: Path, deps: RuntimeDeps, *, edge_threshold: float, min_ocr_chars: int) -> dict[str, Any]:
    np = deps.np
    Image = deps.Image
    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    max_dim = 640
    scale = min(1.0, max_dim / max(original_size))
    if scale < 1.0:
        image = image.resize((max(1, int(original_size[0] * scale)), max(1, int(original_size[1] * scale))))
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    gy[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge = gx + gy
    edge_mask = edge > 0.35

    h, w = gray.shape
    band_h = max(8, h // 32)
    suspicious_bands = 0
    max_band_density = 0.0
    for y0 in range(0, h, band_h):
        band = edge_mask[y0 : min(h, y0 + band_h)]
        if band.size == 0:
            continue
        density = float(band.mean())
        max_band_density = max(max_band_density, density)
        if density >= edge_threshold:
            suspicious_bands += 1

    ocr_text = ""
    ocr_available = False
    try:
        import pytesseract  # type: ignore

        ocr_available = True
        ocr_text = pytesseract.image_to_string(image, config="--psm 6") or ""
    except Exception:
        ocr_available = False
        ocr_text = ""
    ocr_alnum = "".join(ch for ch in ocr_text if ch.isalnum())

    heuristic_text_like = suspicious_bands >= 2 or max_band_density >= max(edge_threshold * 1.6, 0.18)
    ocr_text_like = len(ocr_alnum) >= min_ocr_chars
    return {
        "image": str(image_path),
        "original_size_wh": list(original_size),
        "detector": "pytesseract+edge_heuristic" if ocr_available else "edge_heuristic",
        "text_detected": bool(ocr_text_like or heuristic_text_like),
        "ocr_available": bool(ocr_available),
        "ocr_alnum_chars": int(len(ocr_alnum)),
        "ocr_text_preview": ocr_text.strip()[:120],
        "edge_threshold": float(edge_threshold),
        "suspicious_edge_bands": int(suspicious_bands),
        "max_edge_band_density": float(max_band_density),
        "heuristic_text_like": bool(heuristic_text_like),
        "ocr_text_like": bool(ocr_text_like),
    }


def _load_rgb(image_path: Path, deps: RuntimeDeps) -> Any:
    image = deps.Image.open(image_path).convert("RGB")
    return deps.np.asarray(image, dtype=deps.np.uint8)


def _lift_depth_to_camera_rgb(
    rgb: Any,
    depth: Any,
    K: Any,
    deps: RuntimeDeps,
    *,
    min_depth: float,
    max_depth: float,
) -> tuple[Any, Any, dict[str, Any]]:
    np = deps.np
    if depth.ndim != 2:
        raise SystemExit(f"Depth must be 2D, got shape={depth.shape}")
    h, w = depth.shape
    if rgb.shape[:2] != (h, w):
        raise SystemExit(f"RGB/depth shape mismatch: rgb={rgb.shape[:2]} depth={(h, w)}")

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    valid = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    rows, cols = np.where(valid)
    z = depth[rows, cols].astype(np.float32)
    x = (cols.astype(np.float32) - cx) * z / fx
    y = (rows.astype(np.float32) - cy) * z / fy
    points = np.column_stack([x, y, z]).astype(np.float32)
    colors = rgb[rows, cols].astype(np.uint8)

    stats = {
        "frame": "expanded_opencv_camera",
        "policy": "raw_depth_unprojected_with_K_canvas_no_floor_transform_no_cleanup",
        "n_input_pixels": int(depth.size),
        "n_valid_depth_pixels": int(len(points)),
        "n_output_points": int(len(points)),
        "min_depth_m": float(min_depth),
        "max_depth_m": float(max_depth),
    }
    return points, colors, stats


def _write_rgb_ply(path: Path, points: Any, colors: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(points, colors, strict=True):
            f.write(f"{float(x):.6f} {float(y):.6f} {float(z):.6f} {int(r)} {int(g)} {int(b)}\n")


def _clean_statistical_outliers(
    points: Any,
    colors: Any,
    deps: RuntimeDeps,
    *,
    neighbors: int,
    std_ratio: float,
) -> tuple[Any, Any, dict[str, Any]]:
    np = deps.np
    stats: dict[str, Any] = {
        "policy": "statistical_outlier_removal",
        "neighbors": int(neighbors),
        "std_ratio": float(std_ratio),
        "n_input": int(len(points)),
    }
    if len(points) == 0:
        stats.update({"n_output": 0, "n_removed": 0, "threshold_mean_distance_m": None})
        return points, colors, stats
    if len(points) <= max(2, neighbors):
        stats.update({"n_output": int(len(points)), "n_removed": 0, "threshold_mean_distance_m": None})
        return points, colors, stats
    try:
        from scipy.spatial import cKDTree  # type: ignore
    except ImportError as exc:
        raise SystemExit("--clean requires scipy. Run from the pipeline flux environment.") from exc

    k = min(int(neighbors) + 1, len(points))
    distances, _ = cKDTree(points).query(points, k=k)
    neighbor_distances = distances[:, 1:] if distances.ndim == 2 else distances.reshape(-1, 1)
    mean_distances = neighbor_distances.mean(axis=1)
    finite = np.isfinite(mean_distances)
    if not finite.any():
        stats.update({"n_output": 0, "n_removed": int(len(points)), "threshold_mean_distance_m": None})
        return points[:0], colors[:0], stats
    mu = float(mean_distances[finite].mean())
    sigma = float(mean_distances[finite].std())
    threshold = mu + float(std_ratio) * sigma
    keep = finite & (mean_distances <= threshold)
    out_points = points[keep]
    out_colors = colors[keep]
    stats.update(
        {
            "mean_neighbor_distance_m": mu,
            "std_neighbor_distance_m": sigma,
            "threshold_mean_distance_m": threshold,
            "n_output": int(len(out_points)),
            "n_removed": int(len(points) - len(out_points)),
        }
    )
    return out_points, out_colors, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export selected final benchmark samples as native camera-frame RGB point clouds."
    )
    parser.add_argument("--task-id", required=True, help="Final-318 task_id.")
    parser.add_argument("--sample", help="Sample index, comma-list, or range, e.g. 0, 3,7,9, or 10-14.")
    parser.add_argument("--seed", help="Seed value, comma-list, or range. Alternative to --sample.")
    parser.add_argument("--package-root", type=Path, default=DEFAULT_SHARED_PACKAGES)
    parser.add_argument("--intermediate-root", type=Path, default=DEFAULT_INTERMEDIATE_ROOT)
    parser.add_argument("--min-depth", type=float, default=0.1)
    parser.add_argument("--max-depth", type=float, default=50.0)
    parser.add_argument("--clean", action="store_true", help="Apply optional statistical outlier cleanup.")
    parser.add_argument("--clean-neighbors", type=int, default=20)
    parser.add_argument("--clean-std-ratio", type=float, default=2.0)
    parser.add_argument("--edge-text-threshold", type=float, default=0.12)
    parser.add_argument("--min-ocr-chars", type=int, default=4)
    parser.add_argument(
        "--on-text",
        choices=["fail", "skip", "allow"],
        default="fail",
        help="What to do when text is detected before lifting.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Resolve inputs and run text gate without writing PLYs.")
    args = parser.parse_args()

    deps = _deps()
    np = deps.np
    package_dir = _resolve_package_dir(args.task_id, args.package_root)
    intermediate_dir = _resolve_intermediate_dir(args.task_id, args.intermediate_root)
    records = _sample_records(package_dir)
    selected = _select_samples(records, args.sample, args.seed)
    K_list, intr_doc, intr_source = _load_intrinsics(intermediate_dir, package_dir)
    K = np.asarray(K_list, dtype=np.float64)

    rgb_dir = package_dir / "point_clouds" / "rgb"
    manifest: dict[str, Any] = {
        "task_id": args.task_id,
        "package_dir": str(package_dir),
        "intermediate_dir": str(intermediate_dir),
        "intrinsics_source": intr_source,
        "intrinsics": intr_doc,
        "coordinate_frame": "expanded_opencv_camera",
        "policy": "no_floor_transform_text_gated_before_lift_optional_statistical_clean",
        "clean_enabled": bool(args.clean),
        "destination": str(rgb_dir),
        "samples": [],
    }

    n_written = 0
    n_skipped_text = 0
    for row in selected:
        index = int(row["index"])
        seed = int(row["seed"])
        image_path = _sample_image_path(package_dir, intermediate_dir, row)
        text = _text_report(
            image_path,
            deps,
            edge_threshold=args.edge_text_threshold,
            min_ocr_chars=args.min_ocr_chars,
        )
        out_ply = rgb_dir / f"sample_{index:02d}.ply"
        out_json = rgb_dir / f"sample_{index:02d}.json"
        record: dict[str, Any] = {
            "index": index,
            "seed": seed,
            "sample_image": str(image_path),
            "output_ply": str(out_ply),
            "output_metadata": str(out_json),
            "text_gate": text,
        }
        if text["text_detected"] and args.on_text != "allow":
            record["status"] = "skipped_text_detected" if args.on_text == "skip" else "failed_text_detected"
            manifest["samples"].append(record)
            n_skipped_text += 1
            if args.on_text == "fail":
                rgb_dir.mkdir(parents=True, exist_ok=True)
                (rgb_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                raise SystemExit(
                    f"Text detected in sample_{index:02d} seed={seed}; refusing to lift. "
                    "Use --on-text skip or --on-text allow to override."
                )
            continue

        if args.dry_run:
            record["status"] = "dry_run_ok"
            manifest["samples"].append(record)
            continue

        depth = np.load(_depth_path(intermediate_dir, row)).astype(np.float32)
        rgb = _load_rgb(image_path, deps)
        points, colors, stats = _lift_depth_to_camera_rgb(
            rgb,
            depth,
            K,
            deps,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
        )
        if args.clean:
            points, colors, clean_stats = _clean_statistical_outliers(
                points,
                colors,
                deps,
                neighbors=args.clean_neighbors,
                std_ratio=args.clean_std_ratio,
            )
            stats["cleaning"] = clean_stats
        _write_rgb_ply(out_ply, points, colors)
        record["status"] = "written"
        record["lift_stats"] = stats
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        manifest["samples"].append(record)
        n_written += 1

    if not args.dry_run:
        rgb_dir.mkdir(parents=True, exist_ok=True)
        (rgb_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "task_id": args.task_id,
                "selected": len(selected),
                "written": n_written,
                "skipped_text": n_skipped_text,
                "output_dir": str(rgb_dir),
                "dry_run": bool(args.dry_run),
            },
            indent=2,
        ),
        flush=True,
    )
    if n_written == 0 and not args.dry_run and n_skipped_text == len(selected):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
