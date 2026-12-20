#!/usr/bin/env python3
"""Build final318 projected 2D metrics from frozen package point clouds.

The final handoff intentionally omits generated segmentation masks and depth
maps. This script therefore evaluates the 2D evidence that is still present in
the frozen package: target-object 3D segmentation clouds projected back into
the generated canvas camera. It does not claim pixel-mask IoU.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path, fallback: Any = None) -> Any:
    if not path.exists():
        return fallback
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_ply_xyz(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"PLY header ended unexpectedly: {path}")
            text = line.decode("ascii", errors="replace").strip()
            header.append(text)
            if text == "end_header":
                break

        fmt = next((h for h in header if h.startswith("format ")), "")
        vertex_line = next((h for h in header if h.startswith("element vertex ")), None)
        if vertex_line is None:
            raise ValueError(f"PLY has no vertex element: {path}")
        n_vertices = int(vertex_line.split()[2])
        if n_vertices == 0:
            return np.empty((0, 3), dtype=np.float64)

        props: list[tuple[str, str]] = []
        in_vertex = False
        for h in header:
            if h.startswith("element vertex "):
                in_vertex = True
                continue
            if h.startswith("element ") and in_vertex:
                break
            if in_vertex and h.startswith("property "):
                _, typ, name = h.split()[:3]
                props.append((typ, name))

        if len(props) < 3 or [p[1] for p in props[:3]] != ["x", "y", "z"]:
            raise ValueError(f"PLY first three vertex properties must be x/y/z: {path}")

        if "ascii" in fmt:
            rows = []
            for _ in range(n_vertices):
                vals = f.readline().decode("ascii", errors="replace").split()
                rows.append((float(vals[0]), float(vals[1]), float(vals[2])))
            return np.asarray(rows, dtype=np.float64)

        if "binary_little_endian" not in fmt:
            raise ValueError(f"Unsupported PLY format in {path}: {fmt}")

        type_sizes = {"float": 4, "float32": 4, "double": 8, "float64": 8, "uchar": 1, "uint8": 1}
        first_type = props[0][0]
        if first_type not in ("float", "float32"):
            raise ValueError(f"PLY xyz must be float32 for binary reader: {path}")
        stride = sum(type_sizes.get(typ, 4) for typ, _ in props)
        raw = f.read(stride * n_vertices)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_vertices, stride)
        xyz = np.frombuffer(arr[:, :12].tobytes(), dtype="<f4").reshape(n_vertices, 3)
        return xyz.astype(np.float64)


def _png_size(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _review_to_floor(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return points
    return np.column_stack([points[:, 0], points[:, 2], -points[:, 1]])


def _floor_to_camera(points_floor: np.ndarray, t_floor_from_camera: np.ndarray) -> np.ndarray:
    if len(points_floor) == 0:
        return np.empty((0, 3), dtype=np.float64)
    t_camera_from_floor = np.linalg.inv(t_floor_from_camera)
    homog = np.column_stack([points_floor, np.ones(len(points_floor), dtype=np.float64)])
    return (t_camera_from_floor @ homog.T).T[:, :3]


def _project(points_floor: np.ndarray, t_floor_from_camera: np.ndarray, k_canvas: np.ndarray) -> np.ndarray:
    points_camera = _floor_to_camera(points_floor, t_floor_from_camera)
    if len(points_camera) == 0:
        return np.empty((0, 2), dtype=np.float64)
    z = points_camera[:, 2]
    valid = np.isfinite(z) & (z > 1e-6)
    points_camera = points_camera[valid]
    if len(points_camera) == 0:
        return np.empty((0, 2), dtype=np.float64)
    z = points_camera[:, 2]
    u = k_canvas[0, 0] * points_camera[:, 0] / z + k_canvas[0, 2]
    v = k_canvas[1, 1] * points_camera[:, 1] / z + k_canvas[1, 2]
    return np.column_stack([u, v])


def _bbox(points_uv: np.ndarray, canvas_size: tuple[int, int]) -> list[float] | None:
    if len(points_uv) == 0:
        return None
    width, height = canvas_size
    finite = np.isfinite(points_uv).all(axis=1)
    inside = finite & (points_uv[:, 0] >= 0) & (points_uv[:, 0] < width) & (points_uv[:, 1] >= 0) & (points_uv[:, 1] < height)
    uv = points_uv[inside]
    if len(uv) == 0:
        return None
    return [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]


def _bbox_area(box: list[float] | None) -> float:
    if not box:
        return 0.0
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _bbox_iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b:
        return 0.0
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def _bbox_contains(box: list[float] | None, point: np.ndarray) -> bool:
    if not box or len(point) != 2:
        return False
    return bool(box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])


def _stats(values: list[float]) -> dict[str, float]:
    finite = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if len(finite) == 0:
        return {"mean": float("nan"), "median": float("nan"), "best": float("nan"), "p90": float("nan")}
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "best": float(np.max(finite)),
        "p90": float(np.percentile(finite, 90)),
    }


def _error_stats(values: list[float]) -> dict[str, float]:
    finite = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if len(finite) == 0:
        return {"mean": float("nan"), "median": float("nan"), "best": float("nan"), "p90": float("nan")}
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "best": float(np.min(finite)),
        "p90": float(np.percentile(finite, 90)),
    }


def _canvas_geometry(details: dict[str, Any], task_dir: Path, camera: dict[str, Any]) -> tuple[tuple[int, int], np.ndarray, float, float]:
    crop_w, crop_h = (int(v) for v in camera.get("crop_size", details.get("crop_size", [0, 0])))
    sample_size = _png_size(task_dir / "samples" / "sample_00.png")
    if sample_size is None:
        sample_size = (crop_w + 1024, crop_h)
    canvas_w, canvas_h = sample_size

    # The final benchmark generator used native symmetric horizontal expansion.
    expand_left = 512.0 if canvas_w >= crop_w + 512 else max(0.0, (canvas_w - crop_w) / 2.0)
    expand_top = 0.0
    k_crop = np.asarray(camera.get("K_crop"), dtype=np.float64)
    k_canvas = k_crop.copy()
    k_canvas[0, 2] = k_crop[0, 2] + expand_left
    k_canvas[1, 2] = k_crop[1, 2] + expand_top
    return (canvas_w, canvas_h), k_canvas, expand_left, expand_top


def _gt_bbox_canvas(details: dict[str, Any], expand_left: float, expand_top: float) -> list[float] | None:
    bbox = details.get("bbox2d")
    crop = details.get("crop_xyxy")
    if not (isinstance(bbox, list) and len(bbox) == 4 and isinstance(crop, list) and len(crop) >= 2):
        return None
    x0, y0 = float(crop[0]), float(crop[1])
    return [
        float(bbox[0]) - x0 + expand_left,
        float(bbox[1]) - y0 + expand_top,
        float(bbox[2]) - x0 + expand_left,
        float(bbox[3]) - y0 + expand_top,
    ]


def _grid_key(point: np.ndarray, canvas_size: tuple[int, int], grid: int) -> tuple[int, int] | None:
    width, height = canvas_size
    if len(point) != 2 or not np.isfinite(point).all():
        return None
    if point[0] < 0 or point[0] >= width or point[1] < 0 or point[1] >= height:
        return None
    gx = min(grid - 1, max(0, int(point[0] / width * grid)))
    gy = min(grid - 1, max(0, int(point[1] / height * grid)))
    return gx, gy


def _bbox_grid_support(box: list[float] | None, canvas_size: tuple[int, int], grid: int) -> set[tuple[int, int]]:
    if not box:
        return set()
    width, height = canvas_size
    x1 = min(width, max(0.0, box[0]))
    y1 = min(height, max(0.0, box[1]))
    x2 = min(width, max(0.0, box[2]))
    y2 = min(height, max(0.0, box[3]))
    if x2 <= x1 or y2 <= y1:
        return set()
    gx1 = min(grid - 1, max(0, int(x1 / width * grid)))
    gy1 = min(grid - 1, max(0, int(y1 / height * grid)))
    gx2 = min(grid - 1, max(0, int(math.ceil(x2 / width * grid) - 1)))
    gy2 = min(grid - 1, max(0, int(math.ceil(y2 / height * grid) - 1)))
    return {(gx, gy) for gx in range(gx1, gx2 + 1) for gy in range(gy1, gy2 + 1)}


def _uod2d_metrics(centroids: list[np.ndarray], gt_box: list[float] | None, canvas_size: tuple[int, int], grid: int) -> dict[str, Any]:
    support = _bbox_grid_support(gt_box, canvas_size, grid)
    keys = [_grid_key(c, canvas_size, grid) for c in centroids]
    keys = [k for k in keys if k is not None]
    if not support:
        return {
            "uod2d_entropy": float("nan"),
            "uod2d_cross_entropy": float("nan"),
            "uod2d_dnn": float("nan"),
            "uod2d_failure": "E",
            "uod2d_gt_bins": 0,
            "uod2d_pred_bins": len(set(keys)),
        }
    if not keys:
        return {
            "uod2d_entropy": float("nan"),
            "uod2d_cross_entropy": float("nan"),
            "uod2d_dnn": float("nan"),
            "uod2d_failure": "FN",
            "uod2d_gt_bins": len(support),
            "uod2d_pred_bins": 0,
        }

    counts: dict[tuple[int, int], int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    total = float(sum(counts.values()))
    probs = {k: v / total for k, v in counts.items()}
    n_bins = grid * grid
    entropy = -sum(p * math.log(p + 1e-12) for p in probs.values()) / math.log(n_bins)

    gt_prob = 1.0 / len(support)
    pred_eps = 1e-12
    cross_entropy = -sum(gt_prob * math.log(probs.get(k, pred_eps)) for k in support) / math.log(n_bins)

    max_prob = max(probs.values())
    pred_peaks = np.asarray([k for k, p in probs.items() if abs(p - max_prob) <= 1e-12], dtype=np.float64)
    gt_peaks = np.asarray(list(support), dtype=np.float64)
    dists = np.sqrt(((pred_peaks[:, None, :] - gt_peaks[None, :, :]) ** 2).sum(axis=2))
    dnn = float(dists.min() / math.sqrt(2 * (grid - 1) ** 2)) if len(dists) else float("nan")
    failure = "TP" if any(tuple(k) in support for k in pred_peaks.astype(int).tolist()) else "FN"
    return {
        "uod2d_entropy": float(entropy),
        "uod2d_cross_entropy": float(cross_entropy),
        "uod2d_dnn": dnn,
        "uod2d_failure": failure,
        "uod2d_gt_bins": len(support),
        "uod2d_pred_bins": len(probs),
    }


def _evaluate_task(task: dict[str, Any], with_object_root: Path, grid: int) -> dict[str, Any]:
    task_id = str(task["task_id"])
    task_dir = with_object_root / task_id
    details = _load_json(task_dir / "metadata" / "GT_task_benchmark_details.json", task) or task
    camera = _load_json(task_dir / "metadata" / "GT_camera.json", {}) or {}
    pc = _load_json(task_dir / "metadata" / "point_clouds.json", {}) or {}
    samples = pc.get("samples") if isinstance(pc.get("samples"), list) else []

    row: dict[str, Any] = {
        "task_id": task_id,
        "task_dir": str(task_dir),
        "image_id": details.get("image_id", task.get("image_id", "")),
        "object": details.get("robot_node", task.get("robot_node", "")),
        "mpcat40_name": details.get("mpcat40_name", task.get("mpcat40_name", "")),
        "scene_type": details.get("target_room_type", task.get("target_room_type", "")),
        "observation": details.get("observation", task.get("observation", "")),
        "observation_refined": details.get("observation_refined", task.get("observation_refined", "")),
        "n_samples": len(samples),
        "n_projected_samples": 0,
        "projection_detection_rate": float("nan"),
        "gt_bbox_canvas_area_px2": float("nan"),
        "gt_projected_bbox_area_px2": float("nan"),
        "bbox_iou_mean": float("nan"),
        "bbox_iou_median": float("nan"),
        "bbox_iou_best": float("nan"),
        "centroid_error_px_mean": float("nan"),
        "centroid_error_px_median": float("nan"),
        "centroid_error_px_best": float("nan"),
        "centroid_error_norm_mean": float("nan"),
        "centroid_in_gt_bbox_rate": float("nan"),
        "projection_metric_note": "projected_cloud_2d;final_masks_not_exported",
    }

    if not task_dir.exists() or not camera:
        row["projection_metric_note"] = "missing_package_or_camera_metadata"
        return row

    canvas_size, k_canvas, expand_left, expand_top = _canvas_geometry(details, task_dir, camera)
    t_floor = np.asarray(
        camera.get("final_perpendicular_projection_onto_gt_floor", {}).get("T_floor_from_camera")
        or camera.get("camera0_to_gt_floor_projected_transform", {}).get("T_gt_floor_from_camera0")
        or camera.get("T_floor_from_camera"),
        dtype=np.float64,
    )
    if t_floor.shape != (4, 4):
        row["projection_metric_note"] = "missing_floor_camera_transform"
        return row

    gt_path = task_dir / "GT_package" / "GT_target_object_point_cloud.ply"
    gt_floor = _review_to_floor(_load_ply_xyz(gt_path)) if gt_path.exists() else np.empty((0, 3), dtype=np.float64)
    gt_uv = _project(gt_floor, t_floor, k_canvas)
    gt_projected_box = _bbox(gt_uv, canvas_size)
    gt_canvas_box = _gt_bbox_canvas(details, expand_left, expand_top) or gt_projected_box
    row["gt_bbox_canvas_area_px2"] = _bbox_area(gt_canvas_box)
    row["gt_projected_bbox_area_px2"] = _bbox_area(gt_projected_box)

    gt_centroid = np.asarray([(gt_canvas_box[0] + gt_canvas_box[2]) / 2.0, (gt_canvas_box[1] + gt_canvas_box[3]) / 2.0]) if gt_canvas_box else None
    gt_diag = math.sqrt(max(1.0, _bbox_area(gt_canvas_box))) if gt_canvas_box else float("nan")

    ious: list[float] = []
    errors_px: list[float] = []
    errors_norm: list[float] = []
    centroids: list[np.ndarray] = []
    centroid_hits = 0

    for sample in samples:
        rel = sample.get("segmentation_cloud")
        if not rel:
            continue
        path = task_dir / rel
        if not path.exists():
            continue
        cloud = _load_ply_xyz(path)
        if len(cloud) == 0:
            continue
        uv = _project(_review_to_floor(cloud), t_floor, k_canvas)
        box = _bbox(uv, canvas_size)
        if box is None:
            continue
        centroid = np.asarray([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float64)
        centroids.append(centroid)
        ious.append(_bbox_iou(box, gt_canvas_box))
        if gt_centroid is not None:
            err = float(np.linalg.norm(centroid - gt_centroid))
            errors_px.append(err)
            errors_norm.append(err / gt_diag if math.isfinite(gt_diag) and gt_diag > 0 else float("nan"))
            centroid_hits += int(_bbox_contains(gt_canvas_box, centroid))

    n_projected = len(centroids)
    row["n_projected_samples"] = n_projected
    row["projection_detection_rate"] = n_projected / len(samples) if samples else float("nan")
    if ious:
        s = _stats(ious)
        row["bbox_iou_mean"] = s["mean"]
        row["bbox_iou_median"] = s["median"]
        row["bbox_iou_best"] = s["best"]
    if errors_px:
        s = _error_stats(errors_px)
        row["centroid_error_px_mean"] = s["mean"]
        row["centroid_error_px_median"] = s["median"]
        row["centroid_error_px_best"] = s["best"]
        row["centroid_error_px_p90"] = s["p90"]
        sn = _error_stats(errors_norm)
        row["centroid_error_norm_mean"] = sn["mean"]
        row["centroid_error_norm_median"] = sn["median"]
        row["centroid_error_norm_best"] = sn["best"]
    row["centroid_in_gt_bbox_rate"] = centroid_hits / n_projected if n_projected else float("nan")
    row.update(_uod2d_metrics(centroids, gt_canvas_box, canvas_size, grid))
    return row


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = []
    for row in rows:
        try:
            value = float(row.get(key, ""))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            vals.append(value)
    return sum(vals) / len(vals) if vals else float("nan")


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row.get("object", "")), str(row.get("scene_type", ""))), []).append(row)
    out = []
    for (obj, scene), group in sorted(groups.items()):
        out.append(
            {
                "object": obj,
                "scene_type": scene,
                "n_tasks": len(group),
                "projection_detection_rate": _mean(group, "projection_detection_rate"),
                "bbox_iou_mean": _mean(group, "bbox_iou_mean"),
                "bbox_iou_best": _mean(group, "bbox_iou_best"),
                "centroid_error_px_mean": _mean(group, "centroid_error_px_mean"),
                "centroid_error_norm_mean": _mean(group, "centroid_error_norm_mean"),
                "centroid_in_gt_bbox_rate": _mean(group, "centroid_in_gt_bbox_rate"),
                "uod2d_entropy": _mean(group, "uod2d_entropy"),
                "uod2d_cross_entropy": _mean(group, "uod2d_cross_entropy"),
                "uod2d_dnn": _mean(group, "uod2d_dnn"),
                "uod2d_tp_rate": sum(1 for r in group if r.get("uod2d_failure") == "TP") / len(group),
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row})
    front = ["task_id", "object", "scene_type", "observation", "n_samples", "n_projected_samples"]
    fields = [f for f in front if f in fields] + [f for f in fields if f not in front]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "NA"
        return f"{value:.4f}"
    return str(value)


def _write_markdown(path: Path, rows: list[dict[str, Any]], aggregate_rows: list[dict[str, Any]]) -> None:
    cols = [
        "object",
        "scene_type",
        "n_tasks",
        "projection_detection_rate",
        "bbox_iou_mean",
        "bbox_iou_best",
        "centroid_error_norm_mean",
        "centroid_in_gt_bbox_rate",
        "uod2d_entropy",
        "uod2d_cross_entropy",
        "uod2d_dnn",
        "uod2d_tp_rate",
    ]
    lines = [
        "# Final318 Projected 2D Metrics",
        "",
        f"- Task rows: {len(rows)}",
        "- Scope: frozen final package point clouds projected into the generated canvas camera.",
        "- Note: final segmentation masks/depth maps are intentionally not exported; these are projected-cloud 2D metrics, not mask IoU.",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in aggregate_rows:
        lines.append("| " + " | ".join(_fmt(row.get(c, "")) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build projected 2D metrics for final benchmark packages.")
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--with-object-root", type=Path, default=Path("outputs/full_benchmark/with_object"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/full_benchmark/projection2d_metrics_gt_nonempty318"))
    parser.add_argument("--grid", type=int, default=32)
    args = parser.parse_args()

    tasks = _load_jsonl(args.task_manifest)
    rows = [_evaluate_task(task, args.with_object_root, args.grid) for task in tasks]
    aggregate_rows = _aggregate(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "task_projection2d_metrics.csv", rows)
    _write_csv(args.out_dir / "object_scene_projection2d_metrics.csv", aggregate_rows)
    _write_markdown(args.out_dir / "projection2d_metrics.md", rows, aggregate_rows)
    summary = {
        "n_task_rows": len(rows),
        "n_object_scene_rows": len(aggregate_rows),
        "task_manifest": str(args.task_manifest),
        "with_object_root": str(args.with_object_root),
        "grid": args.grid,
        "metric_definition": "projected frozen target-object point clouds; final masks/depth maps are not exported",
        "outputs": {
            "task_projection2d_metrics_csv": str(args.out_dir / "task_projection2d_metrics.csv"),
            "object_scene_projection2d_metrics_csv": str(args.out_dir / "object_scene_projection2d_metrics.csv"),
            "markdown": str(args.out_dir / "projection2d_metrics.md"),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
