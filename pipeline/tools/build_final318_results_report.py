#!/usr/bin/env python3
"""Build the final318 aggregation, baseline, figures, and report section.

This script is deliberately dependency-light: it uses only the Python standard
library so the final report can be regenerated even outside the cluster
environment that produced the original metric CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import struct
from collections import Counter, defaultdict
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
START_MARKER = "<!-- FINAL318_AGGREGATION_REPORT_START -->"
END_MARKER = "<!-- FINAL318_AGGREGATION_REPORT_END -->"

OBJECT_ORDER = (
    "bed",
    "cabinet",
    "chair",
    "microwave",
    "plant",
    "refrigerator",
    "shelf",
    "sink",
    "table",
    "tv",
)
ROOM_ORDER = ("bathroom", "bedroom", "kitchen", "living_room", "living", "office")
PAPER_ROOM = {"living": "living_room"}
METHOD_ROWS = (
    "MatterDoor / ours",
    "No-object baseline",
    "Random-object-placement baseline",
    "Object-everywhere baseline",
    "Everything-everywhere baseline",
    "GT oracle ceiling",
)
UOD_CANDIDATE_FIELDS = (
    "observation_regime",
    "on_image_outside_crop",
    "outside_crop",
    "object_visible",
    "target_visible",
    "visible_in_crop",
    "target_in_crop",
    "uod",
    "is_uod",
    "observation",
    "observation_refined",
    "uod_applicable",
)
UOD_FIELD = "observation"
UOD_RULE_VALUE = "on_image_outside_crop"

THREE_D_METRICS = (
    "detection_rate",
    "chamfer_mean_m",
    "chamfer_best_m",
    "chamfer_median_m",
    "chamfer_p90_m",
    "energy_score_m",
    "search_volume_m3",
    "search_to_gt_aabb_volume_ratio",
    "gt_search_containment_fraction",
    "search_volume_gt_voxel_precision",
    "search_volume_gt_voxel_recall",
    "search_volume_gt_voxel_f1",
    "pred_target_points_in_search_fraction",
    "outside_search_hallucination_fraction",
    "observed_crop_leakage_fraction",
    "uod_entropy_3d",
    "uod_cross_entropy_3d",
    "uod_dnn_3d",
)

THREE_D_SPATIAL_KL_DIAGNOSTIC = "spatial_kl_bits"

TWO_D_METRICS = (
    "projection_detection_rate",
    "bbox_iou_best",
    "bbox_iou_mean",
    "bbox_iou_median",
    "centroid_error_norm_best",
    "centroid_error_norm_mean",
    "centroid_error_norm_median",
    "centroid_error_px_best",
    "centroid_error_px_mean",
    "centroid_error_px_median",
    "centroid_error_px_p90",
    "centroid_in_gt_bbox_rate",
    "gt_bbox_canvas_area_px2",
    "gt_projected_bbox_area_px2",
    "uod2d_entropy",
    "uod2d_cross_entropy",
    "uod2d_dnn",
)

DISCRETE_RATE_METRICS = (
    "tpr_recall",
    "fnr",
    "tnr_specificity",
    "fpr",
    "precision",
    "accuracy",
    "balanced_accuracy",
    "score_mean",
)

NONSPATIAL_KL_METRICS = (
    "gt_entropy_bits",
    "kl_gt_to_vlm_score_bits",
    "kl_gt_to_vlm_binary_bits",
    "kl_gt_to_vlm_rate_bits",
    "kl_gt_to_uniform_bits",
)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        out = float(value)
        return out
    text = str(value).strip()
    if not text:
        return None
    lowered = text.lower()
    if lowered in {"none", "null", "na", "nan"}:
        return None
    if lowered in {"inf", "+inf", "infinity", "+infinity"}:
        return float("inf")
    if lowered in {"-inf", "-infinity"}:
        return float("-inf")
    try:
        return float(text)
    except ValueError:
        return None


def _finite_float(value: Any) -> float | None:
    out = _to_float(value)
    return out if out is not None and math.isfinite(out) else None


def _to_int(value: Any) -> int:
    num = _to_float(value)
    return int(num) if num is not None and math.isfinite(num) else 0


def _to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _std(values: list[float]) -> float | None:
    return statistics.pstdev(values) if len(values) > 1 else (0.0 if values else None)


def _stat_dict(values: list[float], total_rows: int) -> dict[str, Any]:
    finite = [v for v in values if math.isfinite(v)]
    return {
        "n_rows": total_rows,
        "n_present": len(values),
        "n_finite": len(finite),
        "n_missing_or_nonfinite": total_rows - len(finite),
        "mean": _mean(finite),
        "median": _median(finite),
        "std": _std(finite),
        "min": min(finite) if finite else None,
        "p10": _percentile(finite, 10),
        "p90": _percentile(finite, 90),
        "max": max(finite) if finite else None,
    }


def _metric_summary_rows(rows: list[dict[str, Any]], metrics: tuple[str, ...], setting: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for metric in metrics:
        vals = []
        present = 0
        for row in rows:
            raw = row.get(metric)
            if raw not in (None, ""):
                present += 1
            val = _finite_float(raw)
            if val is not None:
                vals.append(val)
        rec = {"setting": setting, "metric": metric, **_stat_dict(vals, len(rows))}
        rec["n_present"] = present
        rec["n_missing_or_nonfinite"] = len(rows) - len(vals)
        out.append(rec)
    return out


def _group(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[tuple(row.get(key, "") for key in keys)].append(row)
    return buckets


def _rate(num: float, den: float) -> float | None:
    return num / den if den else None


def _is_uod_row(row: dict[str, Any]) -> bool:
    return str(row.get(UOD_FIELD, "")).strip() == UOD_RULE_VALUE


def _mean_key(rows: list[dict[str, Any]], key: str, only_finite: bool = True) -> float | None:
    vals = []
    for row in rows:
        val = _to_float(row.get(key))
        if val is None:
            continue
        if only_finite and not math.isfinite(val):
            continue
        vals.append(val)
    return _mean(vals)


def _weighted_rate(rows: list[dict[str, Any]], num_key: str, den_key: str, fallback_rate_key: str | None = None) -> float | None:
    num = sum(_to_float(row.get(num_key)) or 0.0 for row in rows)
    den = sum(_to_float(row.get(den_key)) or 0.0 for row in rows)
    if den > 0:
        return num / den
    if fallback_rate_key:
        return _mean_key(rows, fallback_rate_key)
    return None


def _aggregate_3d(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group_key, group_rows in sorted(_group(rows, keys).items(), key=lambda kv: kv[0]):
        rec = {key: group_key[i] for i, key in enumerate(keys)}
        rec.update(
            {
                "n_tasks": len(group_rows),
                "n_uod_applicable_tasks": sum(1 for row in group_rows if _to_bool(row.get("uod_applicable"))),
                "n_samples": sum(_to_int(row.get("n_samples")) for row in group_rows),
                "n_detected": sum(_to_int(row.get("n_detected")) for row in group_rows),
            }
        )
        rec["detection_rate"] = _rate(rec["n_detected"], rec["n_samples"])
        for metric in (
            "chamfer_mean_m",
            "chamfer_best_m",
            "chamfer_median_m",
            "chamfer_p90_m",
            "energy_score_m",
            "search_volume_m3",
            "search_to_gt_aabb_volume_ratio",
            "gt_search_containment_fraction",
            "search_volume_gt_voxel_precision",
            "search_volume_gt_voxel_recall",
            "search_volume_gt_voxel_f1",
            "outside_search_hallucination_fraction",
            "observed_crop_leakage_fraction",
            "uod_entropy_3d",
            "uod_cross_entropy_3d",
            "uod_dnn_3d",
        ):
            rec[metric] = _mean_key(group_rows, metric)
        containment_90 = [_to_bool(row.get("gt_search_containment_90")) for row in group_rows]
        containment_90 = [v for v in containment_90 if v is not None]
        rec["gt_search_containment_90_rate"] = _rate(sum(1 for v in containment_90 if v), len(containment_90))
        uod_rows = [row for row in group_rows if _to_bool(row.get("uod_applicable"))]
        rec["uod_tp_rate"] = _rate(sum(1 for row in uod_rows if str(row.get("uod_failure")) == "TP"), len(uod_rows))
        rec["uod_fn_rate"] = _rate(sum(1 for row in uod_rows if str(row.get("uod_failure")) == "FN"), len(uod_rows))
        out.append(rec)
    return out


def _aggregate_2d(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group_key, group_rows in sorted(_group(rows, keys).items(), key=lambda kv: kv[0]):
        rec = {key: group_key[i] for i, key in enumerate(keys)}
        rec["n_tasks"] = len(group_rows)
        rec["n_samples"] = sum(_to_int(row.get("n_samples")) for row in group_rows)
        rec["n_projected_samples"] = sum(_to_int(row.get("n_projected_samples")) for row in group_rows)
        rec["projection_detection_rate"] = _rate(rec["n_projected_samples"], rec["n_samples"])
        for metric in (
            "bbox_iou_best",
            "bbox_iou_mean",
            "bbox_iou_median",
            "centroid_error_norm_best",
            "centroid_error_norm_mean",
            "centroid_error_norm_median",
            "centroid_error_px_best",
            "centroid_error_px_mean",
            "centroid_error_px_median",
            "centroid_error_px_p90",
            "centroid_in_gt_bbox_rate",
            "uod2d_entropy",
            "uod2d_cross_entropy",
            "uod2d_dnn",
        ):
            rec[metric] = _mean_key(group_rows, metric)
        uod_rows = [row for row in group_rows if row.get("uod2d_failure")]
        rec["uod2d_tp_rate"] = _rate(sum(1 for row in uod_rows if str(row.get("uod2d_failure")) == "TP"), len(uod_rows))
        out.append(rec)
    return out


def _count_outcomes(rows: list[dict[str, Any]], pred_key: str = "vlm_predicted_positive") -> dict[str, int]:
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for row in rows:
        gt = _to_bool(row.get("gt_positive"))
        pred = _to_bool(row.get(pred_key))
        if gt is None or pred is None:
            continue
        if gt and pred:
            counts["tp"] += 1
        elif gt and not pred:
            counts["fn"] += 1
        elif not gt and pred:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
    return counts


def _rates_from_counts(counts: dict[str, int]) -> dict[str, Any]:
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    pos = tp + fn
    neg = fp + tn
    pred_pos = tp + fp
    total = pos + neg
    recall = _rate(tp, pos)
    specificity = _rate(tn, neg)
    precision = _rate(tp, pred_pos)
    return {
        "n": total,
        "gt_positive": pos,
        "gt_negative": neg,
        "predicted_positive": pred_pos,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "specificity": specificity,
        "precision": precision,
        "accuracy": _rate(tp + tn, total),
        "balanced_accuracy": (recall + specificity) / 2.0 if recall is not None and specificity is not None else None,
        "prevalence": _rate(pos, total),
    }


def _baseline_discrete_rows(vlm_object_rows: list[dict[str, Any]], method_overall: dict[str, Any]) -> list[dict[str, Any]]:
    n = len(vlm_object_rows)
    gt_pos = sum(1 for row in vlm_object_rows if _to_bool(row.get("gt_positive")))
    gt_neg = n - gt_pos
    rows = []
    rows.append(
        {
            "baseline": "MatterDoor method",
            "setting": "discrete",
            "definition": "VLM object gate, exact target positives with plausibility-adjusted precision.",
            "recall": method_overall.get("exact_tpr_recall"),
            "specificity": method_overall.get("implausible_tnr_specificity"),
            "precision": method_overall.get("plausible_precision"),
            "balanced_accuracy": method_overall.get("plausibility_adjusted_balanced_accuracy"),
            "predicted_positive_rate": _rate(method_overall.get("predicted_positive", 0), method_overall.get("n", 0)),
        }
    )
    rows.append(
        {
            "baseline": "GT oracle ceiling",
            "setting": "discrete",
            "definition": "Matterport task labels used directly; this is the non-deployable ceiling.",
            **_rates_from_counts({"tp": gt_pos, "fp": 0, "tn": gt_neg, "fn": 0}),
            "predicted_positive_rate": _rate(gt_pos, n),
        }
    )
    rows.append(
        {
            "baseline": "No-object baseline",
            "setting": "discrete",
            "definition": "Predict every object as absent.",
            **_rates_from_counts({"tp": 0, "fp": 0, "tn": gt_neg, "fn": gt_pos}),
            "predicted_positive_rate": 0.0,
        }
    )
    rows.append(
        {
            "baseline": "Object-everywhere baseline",
            "setting": "discrete",
            "definition": "Predict only the queried/target object branch as present everywhere; object-level all-positive proxy.",
            **_rates_from_counts({"tp": gt_pos, "fp": gt_neg, "tn": 0, "fn": 0}),
            "predicted_positive_rate": 1.0,
        }
    )
    rows.append(
        {
            "baseline": "Everything-everywhere baseline",
            "setting": "discrete",
            "definition": "Predict all robot object classes positive for every crop side.",
            **_rates_from_counts({"tp": gt_pos, "fp": gt_neg, "tn": 0, "fn": 0}),
            "predicted_positive_rate": 1.0,
        }
    )
    return rows


def _bbox_hit_random_baseline(
    task_rows: list[dict[str, Any]],
    out_dir: Path,
    seeds: list[int],
    draw_counts: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sample random target centers in each final search volume.

    A draw is counted as a coarse hit when its center falls inside the GT target
    object's AABB in floor frame. This is intentionally a localized-placement
    stress test, not a replacement for Chamfer or full-cloud scoring.
    """

    task_infos = []
    missing = []
    for row in task_rows:
        task_dir = ROOT / str(row.get("task_dir", ""))
        search_path = task_dir / "search_volume.json"
        gt_path = task_dir / "GT_package" / "GT_target_object_point_cloud.ply"
        if not search_path.exists() or not gt_path.exists():
            missing.append(str(row.get("task_id")))
            continue
        try:
            search = _read_json(search_path)
            polygon = [(float(x), float(z)) for x, z in search.get("polygon_xz", [])]
            ceiling = float(search.get("ceiling_m") or 0.0)
            gt_points_review = _load_ply_xyz(gt_path)
            gt_points = [_review_to_floor_point(point) for point in gt_points_review]
            if len(polygon) < 3 or ceiling <= 0 or not gt_points:
                missing.append(str(row.get("task_id")))
                continue
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            missing.append(str(row.get("task_id")))
            continue
        xs = [p[0] for p in polygon]
        zs = [p[1] for p in polygon]
        gt_x = [p[0] for p in gt_points]
        gt_y = [p[1] for p in gt_points]
        gt_z = [p[2] for p in gt_points]
        gt_min = (min(gt_x), min(gt_y), min(gt_z))
        gt_max = (max(gt_x), max(gt_y), max(gt_z))
        gt_center = (
            sum(gt_x) / len(gt_x),
            sum(gt_y) / len(gt_y),
            sum(gt_z) / len(gt_z),
        )
        search_diag = math.sqrt((max(xs) - min(xs)) ** 2 + ceiling**2 + (max(zs) - min(zs)) ** 2)
        task_infos.append(
            {
                "task_id": row.get("task_id"),
                "object": row.get("object"),
                "scene_type": row.get("scene_type"),
                "observation": row.get("observation"),
                "polygon": polygon,
                "polygon_bbox": (min(xs), max(xs), min(zs), max(zs)),
                "ceiling": ceiling,
                "gt_min": gt_min,
                "gt_max": gt_max,
                "gt_center": gt_center,
                "search_diag": search_diag,
            }
        )

    sweep_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for draws in draw_counts:
        seed_values: list[dict[str, float]] = []
        for seed in seeds:
            rng = random.Random(seed)
            hit_count = 0
            best_distances = []
            best_norm_distances = []
            for info in task_infos:
                best_hit = False
                best_distance = float("inf")
                for _ in range(draws):
                    point = _sample_point_in_volume(info, rng)
                    hit = _point_in_aabb(point, info["gt_min"], info["gt_max"])
                    best_hit = best_hit or hit
                    dist = _distance(point, info["gt_center"])
                    best_distance = min(best_distance, dist)
                hit_count += 1 if best_hit else 0
                best_distances.append(best_distance)
                best_norm_distances.append(best_distance / info["search_diag"] if info["search_diag"] else float("nan"))
            seed_row = {
                "draws_per_task": draws,
                "seed": seed,
                "n_tasks_scored": len(task_infos),
                "n_tasks_missing_random_support": len(missing),
                "aabb_hit_rate": _rate(hit_count, len(task_infos)) or 0.0,
                "mean_best_distance_m": _mean([v for v in best_distances if math.isfinite(v)]),
                "median_best_distance_m": _median([v for v in best_distances if math.isfinite(v)]),
                "mean_best_normalized_distance": _mean([v for v in best_norm_distances if math.isfinite(v)]),
                "median_best_normalized_distance": _median([v for v in best_norm_distances if math.isfinite(v)]),
            }
            sweep_rows.append(seed_row)
            seed_values.append(seed_row)

        for metric in ("aabb_hit_rate", "mean_best_distance_m", "mean_best_normalized_distance"):
            values = [_finite_float(row.get(metric)) for row in seed_values]
            finite = [v for v in values if v is not None]
            rec = {
                "draws_per_task": draws,
                "metric": metric,
                "n_seeds": len(seeds),
                "seed_min": min(seeds) if seeds else None,
                "seed_max": max(seeds) if seeds else None,
                "mean": _mean(finite),
                "std": _std(finite),
                "min": min(finite) if finite else None,
                "p10": _percentile(finite, 10),
                "median": _median(finite),
                "p90": _percentile(finite, 90),
                "max": max(finite) if finite else None,
                "n_tasks_scored": len(task_infos),
                "n_tasks_missing_random_support": len(missing),
            }
            summary_rows.append(rec)

    _write_csv(out_dir / "tables" / "baseline_random_sweep_by_seed.csv", sweep_rows)
    _write_csv(out_dir / "tables" / "baseline_random_sweep_summary.csv", summary_rows)
    _write_json(
        out_dir / "tables" / "baseline_random_sweep_config.json",
        {
            "definition": "Uniform random target-object center sampled inside each task search-volume polygon and height range; hit if any draw lands inside the GT target AABB in floor frame.",
            "seeds": seeds,
            "draws_per_task": draw_counts,
            "n_tasks_scored": len(task_infos),
            "n_tasks_missing_random_support": len(missing),
            "missing_task_ids": missing[:50],
            "missing_task_ids_truncated": len(missing) > 50,
        },
    )
    return sweep_rows, summary_rows


def _load_ply_xyz(path: Path) -> list[tuple[float, float, float]]:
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
            return []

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
            return rows

        if "binary_little_endian" not in fmt:
            raise ValueError(f"Unsupported PLY format: {fmt}")
        type_sizes = {"float": 4, "float32": 4, "double": 8, "float64": 8, "uchar": 1, "uint8": 1}
        stride = sum(type_sizes.get(typ, 4) for typ, _ in props)
        rows = []
        for _ in range(n_vertices):
            data = f.read(stride)
            if len(data) < 12:
                break
            rows.append(struct.unpack("<fff", data[:12]))
        return rows


def _review_to_floor_point(point: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = point
    return (x, z, -y)


def _point_in_aabb(
    point: tuple[float, float, float],
    mn: tuple[float, float, float],
    mx: tuple[float, float, float],
) -> bool:
    return mn[0] <= point[0] <= mx[0] and mn[1] <= point[1] <= mx[1] and mn[2] <= point[2] <= mx[2]


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _sample_point_in_volume(info: dict[str, Any], rng: random.Random) -> tuple[float, float, float]:
    xmin, xmax, zmin, zmax = info["polygon_bbox"]
    polygon = info["polygon"]
    for _ in range(1000):
        x = rng.uniform(xmin, xmax)
        z = rng.uniform(zmin, zmax)
        if _point_in_polygon((x, z), polygon):
            return (x, rng.uniform(0.0, info["ceiling"]), z)
    return (rng.uniform(xmin, xmax), rng.uniform(0.0, info["ceiling"]), rng.uniform(zmin, zmax))


def _point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    x, y = point
    inside = False
    xj, yj = polygon[-1]
    for xi, yi in polygon:
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        xj, yj = xi, yi
    return inside


def _format_num(value: Any, digits: int = 3, pct: bool = False) -> str:
    if value is None:
        return "NA"
    val = _to_float(value)
    if val is None:
        return str(value)
    if math.isnan(val):
        return "NA"
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    if pct:
        return f"{100.0 * val:.{digits}f}%"
    if abs(val) >= 1000:
        return f"{val:,.{digits}f}"
    return f"{val:.{digits}f}"


def _markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str, str]]) -> str:
    lines = []
    lines.append("| " + " | ".join(label for _, label, _ in columns) + " |")
    lines.append("| " + " | ".join("---:" if align == "right" else "---" for _, _, align in columns) + " |")
    for row in rows:
        vals = []
        for key, _, _align in columns:
            value = row.get(key)
            vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _color(value: float | None, vmin: float, vmax: float, palette: str = "blue") -> str:
    if value is None or not math.isfinite(value):
        return "#f2f2f2"
    t = 0.0 if vmax <= vmin else max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))
    if palette == "green":
        start = (247, 252, 245)
        end = (35, 139, 69)
    elif palette == "red":
        start = (255, 245, 240)
        end = (203, 24, 29)
    else:
        start = (247, 251, 255)
        end = (33, 113, 181)
    rgb = tuple(int(start[i] + t * (end[i] - start[i])) for i in range(3))
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _svg_base_style() -> str:
    return (
        "<style>"
        "svg{background:#fff}"
        "text{font-family:Arial,Helvetica,sans-serif;fill:#1f2933}"
        ".title{font-size:18px;font-weight:700}"
        ".axis{font-size:12px}"
        ".legend{font-size:12px}"
        ".tick{font-size:11px;fill:#4b5563}"
        ".cell{font-size:11px;font-weight:700}"
        "</style>"
    )


def _svg_canvas(width: int, height: int) -> str:
    return f'<rect width="{width}" height="{height}" fill="#ffffff"/>'


def _write_heatmap_svg(
    path: Path,
    title: str,
    row_labels: list[str],
    col_labels: list[str],
    values: dict[tuple[str, str], float | None],
    value_format: str = "pct",
    palette: str = "blue",
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> None:
    cell_w = 88
    cell_h = 34
    left = 126
    top = 76
    width = left + cell_w * len(col_labels) + 28
    height = top + cell_h * len(row_labels) + 52
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _svg_base_style(),
        _svg_canvas(width, height),
        f'<text x="18" y="28" class="title">{escape(title)}</text>',
    ]
    for j, col in enumerate(col_labels):
        x = left + j * cell_w + cell_w / 2
        parts.append(f'<text x="{x:.1f}" y="58" class="axis" text-anchor="middle">{escape(_short_label(col))}</text>')
    for i, row in enumerate(row_labels):
        y = top + i * cell_h
        parts.append(f'<text x="{left - 10}" y="{y + 22}" class="axis" text-anchor="end">{escape(_short_label(row))}</text>')
        for j, col in enumerate(col_labels):
            x = left + j * cell_w
            val = values.get((row, col))
            fill = _color(val, vmin, vmax, palette)
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w - 2}" height="{cell_h - 2}" fill="{fill}" stroke="#fff"/>')
            if val is None or not math.isfinite(val):
                text = "NA"
            elif value_format == "pct":
                text = f"{100 * val:.0f}%"
            else:
                text = f"{val:.2f}"
            parts.append(f'<text x="{x + cell_w / 2:.1f}" y="{y + 21}" class="cell" text-anchor="middle">{text}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _short_label(label: str) -> str:
    return str(label).replace("living_room", "living").replace("refrigerator", "fridge").replace("_", " ")


def _write_grouped_bar_svg(
    path: Path,
    title: str,
    labels: list[str],
    series: list[tuple[str, list[float | None], str]],
    y_label: str,
    y_min: float = 0.0,
    y_max: float = 1.0,
    pct: bool = True,
) -> None:
    width = max(780, 90 * len(labels) + 180)
    height = 420
    left, right, top, bottom = 76, 28, 58, 94
    plot_w = width - left - right
    plot_h = height - top - bottom
    group_w = plot_w / max(1, len(labels))
    bar_w = min(18, group_w / (len(series) + 1.4))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _svg_base_style(),
        _svg_canvas(width, height),
        f'<text x="18" y="28" class="title">{escape(title)}</text>',
        f'<text x="18" y="{top + plot_h / 2:.1f}" class="axis" transform="rotate(-90 18 {top + plot_h / 2:.1f})">{escape(y_label)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
    ]
    for tick in range(6):
        val = y_min + (y_max - y_min) * tick / 5.0
        y = top + plot_h - (val - y_min) / (y_max - y_min) * plot_h
        parts.append(f'<line x1="{left - 4}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        label = f"{val * 100:.0f}%" if pct else f"{val:.1f}"
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{label}</text>')
    for i, label in enumerate(labels):
        cx = left + group_w * (i + 0.5)
        parts.append(f'<text x="{cx:.1f}" y="{height - 32}" class="tick" text-anchor="middle" transform="rotate(-35 {cx:.1f} {height - 32})">{escape(_short_label(label))}</text>')
        start_x = cx - (len(series) * bar_w) / 2
        for s_idx, (_, vals, color) in enumerate(series):
            val = vals[i] if i < len(vals) else None
            if val is None or not math.isfinite(val):
                continue
            clipped = max(y_min, min(y_max, val))
            h = (clipped - y_min) / (y_max - y_min) * plot_h
            x = start_x + s_idx * bar_w
            y = top + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 2:.1f}" height="{h:.1f}" fill="{color}"/>')
    legend_x = left + 8
    for idx, (name, _, color) in enumerate(series):
        lx = legend_x + idx * 150
        parts.append(f'<rect x="{lx}" y="{height - 24}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="{height - 14}" class="legend">{escape(name)}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_scatter_svg(
    path: Path,
    title: str,
    points: list[tuple[float, float, str]],
    x_label: str,
    y_label: str,
) -> None:
    width, height = 620, 500
    left, right, top, bottom = 72, 34, 54, 72
    plot_w, plot_h = width - left - right, height - top - bottom
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _svg_base_style(),
        _svg_canvas(width, height),
        f'<text x="18" y="28" class="title">{escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top}" stroke="#aaa" stroke-dasharray="4 4"/>',
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 18}" class="axis" text-anchor="middle">{escape(x_label)}</text>',
        f'<text x="18" y="{top + plot_h / 2:.1f}" class="axis" transform="rotate(-90 18 {top + plot_h / 2:.1f})">{escape(y_label)}</text>',
    ]
    for tick in range(6):
        val = tick / 5.0
        x = left + val * plot_w
        y = top + plot_h - val * plot_h
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#eee"/>')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 18}" class="tick" text-anchor="middle">{val:.1f}</text>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{val:.1f}</text>')
    for x_val, y_val, label in points:
        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            continue
        x = left + max(0, min(1, x_val)) * plot_w
        y = top + plot_h - max(0, min(1, y_val)) * plot_h
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#2171b5" fill-opacity="0.55"><title>{escape(label)}</title></circle>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_random_sweep_svg(path: Path, summary_rows: list[dict[str, Any]]) -> None:
    rows = [row for row in summary_rows if row.get("metric") == "aabb_hit_rate"]
    rows = sorted(rows, key=lambda row: _to_int(row.get("draws_per_task")))
    labels = [str(row["draws_per_task"]) for row in rows]
    means = [_finite_float(row.get("mean")) for row in rows]
    lows = [_finite_float(row.get("p10")) for row in rows]
    highs = [_finite_float(row.get("p90")) for row in rows]
    width, height = 620, 390
    left, right, top, bottom = 74, 32, 54, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _svg_base_style(),
        _svg_canvas(width, height),
        '<text x="18" y="28" class="title">Uniform Heatmap Stress Sweep</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 18}" class="axis" text-anchor="middle">uniform samples per task</text>',
        f'<text x="18" y="{top + plot_h / 2:.1f}" class="axis" transform="rotate(-90 18 {top + plot_h / 2:.1f})">GT AABB hit rate</text>',
    ]
    for tick in range(6):
        val = tick / 5.0
        y = top + plot_h - val * plot_h
        parts.append(f'<line x1="{left - 4}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{val * 100:.0f}%</text>')
    if labels:
        step = plot_w / max(1, len(labels) - 1)
        points = []
        for i, label in enumerate(labels):
            x = left + i * step
            parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 20}" class="tick" text-anchor="middle">{escape(label)}</text>')
            mean = means[i]
            if mean is None:
                continue
            y = top + plot_h - mean * plot_h
            points.append((x, y))
            lo = lows[i] if lows[i] is not None else mean
            hi = highs[i] if highs[i] is not None else mean
            ylo = top + plot_h - lo * plot_h
            yhi = top + plot_h - hi * plot_h
            parts.append(f'<line x1="{x:.1f}" y1="{yhi:.1f}" x2="{x:.1f}" y2="{ylo:.1f}" stroke="#6baed6" stroke-width="3"/>')
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#08519c"/>')
        if len(points) > 1:
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            parts.append(f'<polyline points="{d}" fill="none" stroke="#08519c" stroke-width="2"/>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _pearson(pairs: list[tuple[float, float]]) -> float | None:
    pairs = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = _mean(xs) or 0.0
    my = _mean(ys) or 0.0
    num = sum((x - mx) * (y - my) for x, y in pairs)
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (denx * deny) if denx and deny else None


def _merge_task_rows(rows3d: list[dict[str, Any]], rows2d: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id_2d = {str(row["task_id"]): row for row in rows2d}
    merged = []
    for row3d in rows3d:
        row2d = by_id_2d.get(str(row3d.get("task_id")), {})
        rec = {
            "task_id": row3d.get("task_id"),
            "object": row3d.get("object"),
            "scene_type": row3d.get("scene_type"),
            "observation": row3d.get("observation"),
            "n_samples_3d": row3d.get("n_samples"),
            "n_detected_3d": row3d.get("n_detected"),
            "detection_rate_3d": row3d.get("detection_rate"),
            "projection_detection_rate_2d": row2d.get("projection_detection_rate"),
            "bbox_iou_mean_2d": row2d.get("bbox_iou_mean"),
            "centroid_in_gt_bbox_rate_2d": row2d.get("centroid_in_gt_bbox_rate"),
            "chamfer_mean_m_3d": row3d.get("chamfer_mean_m"),
            "energy_score_m_3d": row3d.get("energy_score_m"),
            "gt_search_containment_fraction_3d": row3d.get("gt_search_containment_fraction"),
            "outside_search_hallucination_fraction_3d": row3d.get("outside_search_hallucination_fraction"),
            "uod_dnn_3d": row3d.get("uod_dnn_3d"),
            "uod2d_dnn": row2d.get("uod2d_dnn"),
        }
        det3 = _finite_float(rec["detection_rate_3d"])
        det2 = _finite_float(rec["projection_detection_rate_2d"])
        rec["detection_rate_3d_minus_2d"] = det3 - det2 if det3 is not None and det2 is not None else None
        merged.append(rec)
    return merged


def _top_rows(rows: list[dict[str, Any]], key: str, reverse: bool = True, n: int = 5) -> list[dict[str, Any]]:
    scored = [(row, _finite_float(row.get(key))) for row in rows]
    scored = [(row, val) for row, val in scored if val is not None]
    scored.sort(key=lambda pair: pair[1], reverse=reverse)
    return [row for row, _ in scored[:n]]


def _generate_figures(
    out_dir: Path,
    rows3d: list[dict[str, Any]],
    rows2d: list[dict[str, Any]],
    by_object_3d: list[dict[str, Any]],
    by_object_2d: list[dict[str, Any]],
    by_room_3d: list[dict[str, Any]],
    by_room_2d: list[dict[str, Any]],
    by_observation_3d: list[dict[str, Any]],
    by_observation_2d: list[dict[str, Any]],
    kl_rows: list[dict[str, Any]],
    random_summary: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> list[dict[str, str]]:
    fig_dir = out_dir / "figures"
    manifest: list[dict[str, str]] = []

    by_obj_room_3d = _aggregate_3d(rows3d, ("object", "scene_type"))
    heat_values_3d = {
        (str(row["object"]), str(row["scene_type"])): _finite_float(row.get("detection_rate")) for row in by_obj_room_3d
    }
    room_labels = [room for room in ("bathroom", "bedroom", "kitchen", "living_room", "office") if any(str(r.get("scene_type")) == room for r in by_obj_room_3d)]
    object_labels = [obj for obj in OBJECT_ORDER if any(str(r.get("object")) == obj for r in by_obj_room_3d)]
    path = fig_dir / "heatmap_3d_detection_by_object_room.svg"
    _write_heatmap_svg(path, "3D Detection Rate by Object and Room", object_labels, room_labels, heat_values_3d, "pct", "blue")
    manifest.append({"figure": _rel(path), "role": "3D object-room detection heatmap"})

    by_obj_room_2d = _aggregate_2d(rows2d, ("object", "scene_type"))
    heat_values_2d = {
        (str(row["object"]), str(row["scene_type"])): _finite_float(row.get("projection_detection_rate")) for row in by_obj_room_2d
    }
    path = fig_dir / "heatmap_2d_projection_detection_by_object_room.svg"
    _write_heatmap_svg(path, "2D Projected Detection by Object and Room", object_labels, room_labels, heat_values_2d, "pct", "green")
    manifest.append({"figure": _rel(path), "role": "2D object-room projection heatmap"})

    object_labels = [str(row["object"]) for row in sorted(by_object_3d, key=lambda r: OBJECT_ORDER.index(str(r["object"])) if str(r["object"]) in OBJECT_ORDER else 999)]
    obj2d = {str(row["object"]): row for row in by_object_2d}
    obj3d = {str(row["object"]): row for row in by_object_3d}
    path = fig_dir / "trend_detection_by_object_2d_vs_3d.svg"
    _write_grouped_bar_svg(
        path,
        "Detection by Object: 2D Projection vs 3D",
        object_labels,
        [
            ("2D projected", [_finite_float(obj2d.get(label, {}).get("projection_detection_rate")) for label in object_labels], "#238b45"),
            ("3D target", [_finite_float(obj3d.get(label, {}).get("detection_rate")) for label in object_labels], "#2171b5"),
        ],
        "detection rate",
    )
    manifest.append({"figure": _rel(path), "role": "Object-level detection trend"})

    room_labels = [str(row["scene_type"]) for row in sorted(by_room_3d, key=lambda r: ROOM_ORDER.index(str(r["scene_type"])) if str(r["scene_type"]) in ROOM_ORDER else 999)]
    room2d = {str(row["scene_type"]): row for row in by_room_2d}
    room3d = {str(row["scene_type"]): row for row in by_room_3d}
    path = fig_dir / "trend_detection_by_room_2d_vs_3d.svg"
    _write_grouped_bar_svg(
        path,
        "Detection by Room: 2D Projection vs 3D",
        room_labels,
        [
            ("2D projected", [_finite_float(room2d.get(label, {}).get("projection_detection_rate")) for label in room_labels], "#238b45"),
            ("3D target", [_finite_float(room3d.get(label, {}).get("detection_rate")) for label in room_labels], "#2171b5"),
        ],
        "detection rate",
    )
    manifest.append({"figure": _rel(path), "role": "Room-level detection trend"})

    obs_labels = [str(row["observation"]) for row in sorted(by_observation_3d, key=lambda r: str(r["observation"]))]
    obs2d = {str(row["observation"]): row for row in by_observation_2d}
    obs3d = {str(row["observation"]): row for row in by_observation_3d}
    path = fig_dir / "trend_detection_by_observation_2d_vs_3d.svg"
    _write_grouped_bar_svg(
        path,
        "Detection by Observation Regime",
        obs_labels,
        [
            ("2D projected", [_finite_float(obs2d.get(label, {}).get("projection_detection_rate")) for label in obs_labels], "#238b45"),
            ("3D target", [_finite_float(obs3d.get(label, {}).get("detection_rate")) for label in obs_labels], "#2171b5"),
        ],
        "detection rate",
    )
    manifest.append({"figure": _rel(path), "role": "Observation-regime trend"})

    merged = _merge_task_rows(rows3d, rows2d)
    points = []
    for row in merged:
        x = _finite_float(row.get("projection_detection_rate_2d"))
        y = _finite_float(row.get("detection_rate_3d"))
        if x is not None and y is not None:
            points.append((x, y, str(row.get("task_id"))))
    path = fig_dir / "agreement_scatter_2d_projection_vs_3d_detection.svg"
    _write_scatter_svg(path, "Metric Agreement: 2D Projection vs 3D Detection", points, "2D projected detection", "3D detection")
    manifest.append({"figure": _rel(path), "role": "Task-level 2D/3D agreement scatter"})

    labels = [str(row["canonical_room"]) for row in kl_rows]
    path = fig_dir / "kl_by_room_nonspatial.svg"
    _write_grouped_bar_svg(
        path,
        "Non-Spatial KL by Room",
        labels,
        [
            ("VLM score", [_finite_float(row.get("kl_gt_to_vlm_score_bits")) for row in kl_rows], "#2171b5"),
            ("uniform", [_finite_float(row.get("kl_gt_to_uniform_bits")) for row in kl_rows], "#737373"),
        ],
        "KL bits",
        y_min=0.0,
        y_max=max(0.9, max((_finite_float(row.get("kl_gt_to_uniform_bits")) or 0.0 for row in kl_rows), default=0.9)),
        pct=False,
    )
    manifest.append({"figure": _rel(path), "role": "Non-spatial KL comparison"})

    method_row = next((row for row in baseline_rows if row.get("baseline") == "MatterDoor method" and row.get("setting") == "3D"), None)
    random_hit = next(
        (row for row in random_summary if row.get("metric") == "aabb_hit_rate" and _to_int(row.get("draws_per_task")) == 100),
        None,
    )
    baseline_labels = ["No object", "Random x100", "Method", "GT oracle", "Object everywhere", "Everything everywhere"]
    baseline_vals = [
        0.0,
        _finite_float(random_hit.get("mean")) if random_hit else None,
        _finite_float(method_row.get("detection_rate")) if method_row else None,
        1.0,
        1.0,
        1.0,
    ]
    path = fig_dir / "baseline_comparison_detection_and_localization.svg"
    _write_grouped_bar_svg(
        path,
        "Baseline Comparison: Detection/Localization Signal",
        baseline_labels,
        [("rate", baseline_vals, "#2171b5")],
        "rate",
    )
    manifest.append({"figure": _rel(path), "role": "Naive baseline comparison"})

    path = fig_dir / "baseline_random_sweep.svg"
    _write_random_sweep_svg(path, random_summary)
    manifest.append({"figure": _rel(path), "role": "Uniform heatmap variance sweep"})

    _write_csv(out_dir / "figures" / "figure_manifest.csv", manifest, ["figure", "role"])
    return manifest


def _build_baseline_rows(
    rows3d: list[dict[str, Any]],
    rows2d: list[dict[str, Any]],
    vlm_summary: dict[str, Any],
    vlm_object_rows: list[dict[str, Any]],
    random_summary: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    method_3d_detection = _weighted_rate(rows3d, "n_detected", "n_samples", "detection_rate")
    method_2d_detection = _weighted_rate(rows2d, "n_projected_samples", "n_samples", "projection_detection_rate")
    random_hit_100 = next(
        (row for row in random_summary if row.get("metric") == "aabb_hit_rate" and _to_int(row.get("draws_per_task")) == 100),
        None,
    )
    random_norm_100 = next(
        (
            row
            for row in random_summary
            if row.get("metric") == "mean_best_normalized_distance" and _to_int(row.get("draws_per_task")) == 100
        ),
        None,
    )
    baseline_rows = _baseline_discrete_rows(vlm_object_rows, vlm_summary.get("plausibility_adjusted_overall", {}))
    baseline_rows.extend(
        [
            {
                "baseline": "MatterDoor method",
                "setting": "2D",
                "definition": "Projected target-cloud evidence from final generated samples.",
                "detection_rate": method_2d_detection,
                "localization_hit_rate": _mean_key(rows2d, "centroid_in_gt_bbox_rate"),
                "mean_iou": _mean_key(rows2d, "bbox_iou_mean"),
            },
            {
                "baseline": "GT oracle ceiling",
                "setting": "2D",
                "definition": "Projected Matterport target support used directly; non-deployable upper bound.",
                "detection_rate": 1.0,
                "localization_hit_rate": 1.0,
                "mean_iou": 1.0,
            },
            {
                "baseline": "No-object baseline",
                "setting": "2D",
                "definition": "No target object projected.",
                "detection_rate": 0.0,
                "localization_hit_rate": 0.0,
                "mean_iou": 0.0,
            },
            {
                "baseline": "Object-everywhere baseline",
                "setting": "2D",
                "definition": "Target object is present across the canvas; localization is non-discriminative.",
                "detection_rate": 1.0,
                "localization_hit_rate": None,
                "mean_iou": None,
            },
            {
                "baseline": "Random-object-placement baseline",
                "setting": "2D/3D",
                "definition": "Monte Carlo estimate of a uniform spatial heatmap over the final search volume; see variance sweep.",
                "detection_rate": 1.0,
                "localization_hit_rate": random_hit_100.get("mean") if random_hit_100 else None,
                "mean_best_normalized_distance": random_norm_100.get("mean") if random_norm_100 else None,
            },
            {
                "baseline": "Everything-everywhere baseline",
                "setting": "2D",
                "definition": "Every object class is present everywhere; recall-only upper bound with maximum false-positive burden.",
                "detection_rate": 1.0,
                "localization_hit_rate": None,
                "mean_iou": None,
            },
            {
                "baseline": "MatterDoor method",
                "setting": "3D",
                "definition": "Generated target-cloud evidence and search-volume containment.",
                "detection_rate": method_3d_detection,
                "gt_search_containment_fraction": _mean_key(rows3d, "gt_search_containment_fraction"),
                "outside_search_hallucination_fraction": _mean_key(rows3d, "outside_search_hallucination_fraction"),
                "uod_tp_rate": _rate(sum(1 for row in rows3d if str(row.get("uod_failure")) == "TP"), sum(1 for row in rows3d if _to_bool(row.get("uod_applicable")))),
            },
            {
                "baseline": "GT oracle ceiling",
                "setting": "3D",
                "definition": "Matterport target-object cloud and AABB used directly; non-deployable upper bound.",
                "detection_rate": 1.0,
                "gt_search_containment_fraction": 1.0,
                "outside_search_hallucination_fraction": 0.0,
                "uod_tp_rate": 1.0,
                "energy_score_m": 0.0,
            },
            {
                "baseline": "No-object baseline",
                "setting": "3D",
                "definition": "No target object points and empty target belief.",
                "detection_rate": 0.0,
                "gt_search_containment_fraction": 0.0,
                "outside_search_hallucination_fraction": 0.0,
                "uod_tp_rate": 0.0,
            },
            {
                "baseline": "Object-everywhere baseline",
                "setting": "3D",
                "definition": "Target object support everywhere in the search volume; containment is trivial, localization is not.",
                "detection_rate": 1.0,
                "gt_search_containment_fraction": 1.0,
                "outside_search_hallucination_fraction": 1.0,
                "uod_tp_rate": 0.0,
            },
            {
                "baseline": "Everything-everywhere baseline",
                "setting": "3D",
                "definition": "All object classes everywhere in 3D; recall-only upper bound with maximum hallucination.",
                "detection_rate": 1.0,
                "gt_search_containment_fraction": 1.0,
                "outside_search_hallucination_fraction": 1.0,
                "uod_tp_rate": 0.0,
            },
        ]
    )
    return baseline_rows


def _value_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        if key in row:
            counts[str(row.get(key, ""))] += 1
    return dict(sorted(counts.items()))


def _audit_uod_definition(rows3d: list[dict[str, Any]], rows2d: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    fieldnames = set(rows3d[0].keys() if rows3d else []) | set(rows2d[0].keys() if rows2d else [])
    candidate_fields = [field for field in UOD_CANDIDATE_FIELDS if field in fieldnames]
    uod_rows = [row for row in rows3d if _is_uod_row(row)]
    non_uod_rows = [row for row in rows3d if not _is_uod_row(row)]
    uod_applicable_mismatches = [
        row.get("task_id")
        for row in rows3d
        if _to_bool(row.get("uod_applicable")) is not None and _to_bool(row.get("uod_applicable")) != _is_uod_row(row)
    ]
    uod_refined = sorted({str(row.get("observation_refined", "")) for row in uod_rows})
    non_uod_refined = sorted({str(row.get("observation_refined", "")) for row in non_uod_rows})
    invisible_verified = bool(uod_rows) and set(uod_refined) == {"on_image_outside_crop_occluded"}
    if UOD_FIELD not in candidate_fields or not invisible_verified or uod_applicable_mismatches:
        found = ", ".join(candidate_fields) if candidate_fields else "none"
        raise RuntimeError(
            "No reliable UOD/invisible-target field could be confirmed. "
            f"Candidate fields found: {found}; "
            f"uod_refined_values={uod_refined}; "
            f"uod_applicable_mismatches={len(uod_applicable_mismatches)}"
        )

    audit = {
        "definition_field": UOD_FIELD,
        "definition_rule": f"{UOD_FIELD} == {UOD_RULE_VALUE!r}",
        "means_invisible_target": invisible_verified,
        "candidate_fields_found": candidate_fields,
        "final_task_count": len(rows3d),
        "uod_task_count": len(uod_rows),
        "non_uod_task_count": len(non_uod_rows),
        "observation_counts": _value_counts(rows3d, "observation"),
        "observation_refined_counts": _value_counts(rows3d, "observation_refined"),
        "uod_observation_refined_values": uod_refined,
        "non_uod_observation_refined_values": non_uod_refined,
        "uod_applicable_mismatch_count": len(uod_applicable_mismatches),
        "uod_applicable_mismatch_examples": uod_applicable_mismatches[:10],
        "uod_style_metrics_present": [
            metric for metric in ("uod_entropy_3d", "uod_cross_entropy_3d", "uod_dnn_3d", "uod_failure") if metric in fieldnames
        ],
        "missing_primary_uod_metrics": [
            metric
            for metric in ("uod_entropy_3d", "uod_cross_entropy_3d", "uod_dnn_3d", "uod_failure")
            if metric not in fieldnames
        ],
    }
    lines = [
        "# UOD Definition Audit",
        "",
        f"- Definition field: `{audit['definition_field']}`",
        f"- Rule used: `{audit['definition_rule']}`",
        f"- UOD task count: `{audit['uod_task_count']}` of `{audit['final_task_count']}` final tasks",
        f"- Means invisible target: `{audit['means_invisible_target']}`",
        f"- Candidate fields found: `{', '.join(candidate_fields)}`",
        f"- UOD refined values: `{', '.join(uod_refined)}`",
        f"- Non-UOD refined values: `{', '.join(non_uod_refined)}`",
        f"- UOD/applicability mismatches: `{audit['uod_applicable_mismatch_count']}`",
        "",
        "The primary UOD subset is defined only because every row selected by "
        "`observation == 'on_image_outside_crop'` has "
        "`observation_refined == 'on_image_outside_crop_occluded'`, and the "
        "`uod_applicable` column agrees with that rule.",
        "",
        "These are the UOD-style metrics already included in the current aggregation: "
        + ", ".join(f"`{m}`" for m in audit["uod_style_metrics_present"])
        + ".",
    ]
    if audit["missing_primary_uod_metrics"]:
        lines.append(
            "Missing UOD-style metric fields: "
            + ", ".join(f"`{m}`" for m in audit["missing_primary_uod_metrics"])
            + "."
        )
    else:
        lines.append("No primary sparse-3D UOD metric fields are missing from the current aggregation.")
    (out_dir / "uod_definition_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return audit


def _method_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    uod_rows = [row for row in rows if _is_uod_row(row)]
    return {
        "task_count": len(rows),
        "n_uod_tasks": len(uod_rows),
        "n_samples": sum(_to_int(row.get("n_samples")) for row in rows),
        "n_detected": sum(_to_int(row.get("n_detected")) for row in rows),
        "detection_hit_rate": _weighted_rate(rows, "n_detected", "n_samples", "detection_rate"),
        "gt_containment": _mean_key(rows, "gt_search_containment_fraction"),
        "outside_hallucination": _mean_key(rows, "outside_search_hallucination_fraction"),
        "energy_score": _mean_key(rows, "energy_score_m"),
        "chamfer_distance": _mean_key(rows, "chamfer_mean_m"),
        "uod_dnn": _mean_key(uod_rows, "uod_dnn_3d") if uod_rows else None,
        "uod_3d_tp": _rate(sum(1 for row in uod_rows if str(row.get("uod_failure")) == "TP"), len(uod_rows)),
    }


def _collect_random_task_infos(task_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    task_infos: list[dict[str, Any]] = []
    missing: list[str] = []
    for row in task_rows:
        task_dir = ROOT / str(row.get("task_dir", ""))
        search_path = task_dir / "search_volume.json"
        gt_path = task_dir / "GT_package" / "GT_target_object_point_cloud.ply"
        if not search_path.exists() or not gt_path.exists():
            missing.append(str(row.get("task_id")))
            continue
        try:
            search = _read_json(search_path)
            polygon = [(float(x), float(z)) for x, z in search.get("polygon_xz", [])]
            ceiling = float(search.get("ceiling_m") or 0.0)
            gt_points_review = _load_ply_xyz(gt_path)
            gt_points = [_review_to_floor_point(point) for point in gt_points_review]
            if len(polygon) < 3 or ceiling <= 0 or not gt_points:
                missing.append(str(row.get("task_id")))
                continue
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            missing.append(str(row.get("task_id")))
            continue
        xs = [p[0] for p in polygon]
        zs = [p[1] for p in polygon]
        gt_x = [p[0] for p in gt_points]
        gt_y = [p[1] for p in gt_points]
        gt_z = [p[2] for p in gt_points]
        task_infos.append(
            {
                "task_id": row.get("task_id"),
                "object": row.get("object"),
                "scene_type": row.get("scene_type"),
                "observation": row.get("observation"),
                "polygon": polygon,
                "polygon_bbox": (min(xs), max(xs), min(zs), max(zs)),
                "ceiling": ceiling,
                "gt_min": (min(gt_x), min(gt_y), min(gt_z)),
                "gt_max": (max(gt_x), max(gt_y), max(gt_z)),
            }
        )
    return task_infos, missing


def _random_aabb_by_group(
    task_rows: list[dict[str, Any]],
    seeds: list[int],
    draws_per_task: int,
    keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    infos, missing = _collect_random_task_infos(task_rows)
    row_by_task = {str(row.get("task_id")): row for row in task_rows}
    group_infos: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for info in infos:
        source = row_by_task[str(info.get("task_id"))]
        group_key = tuple(source.get(key, "") for key in keys)
        group_infos[group_key].append(info)

    out: list[dict[str, Any]] = []
    for group_key, group_task_infos in sorted(group_infos.items(), key=lambda kv: kv[0]):
        seed_rates = []
        for seed in seeds:
            rng = random.Random(seed)
            hits = 0
            for info in group_task_infos:
                best_hit = False
                for _ in range(draws_per_task):
                    point = _sample_point_in_volume(info, rng)
                    best_hit = best_hit or _point_in_aabb(point, info["gt_min"], info["gt_max"])
                hits += 1 if best_hit else 0
            seed_rates.append(_rate(hits, len(group_task_infos)) or 0.0)
        rec = {key: group_key[i] for i, key in enumerate(keys)}
        rec.update(
            {
                "random_aabb_hit_rate": _mean(seed_rates),
                "random_aabb_hit_std": _std(seed_rates),
                "random_aabb_hit_p10": _percentile(seed_rates, 10),
                "random_aabb_hit_p90": _percentile(seed_rates, 90),
                "random_draws_per_task": draws_per_task,
                "random_n_seeds": len(seeds),
                "random_n_tasks_scored": len(group_task_infos),
                "random_n_tasks_missing_support": len(missing),
            }
        )
        out.append(rec)
    return out


def _random_lookup(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {tuple(row.get(key, "") for key in keys): row for row in rows}


def _aggregate_method_and_baselines(
    rows: list[dict[str, Any]],
    random_row: dict[str, Any] | None,
    scope: str,
) -> list[dict[str, Any]]:
    method = _method_metrics(rows)
    random_hit = random_row.get("random_aabb_hit_rate") if random_row else None
    random_std = random_row.get("random_aabb_hit_std") if random_row else None
    random_p10 = random_row.get("random_aabb_hit_p10") if random_row else None
    random_p90 = random_row.get("random_aabb_hit_p90") if random_row else None
    uod_note = "computed over UOD rows in this scope" if method["n_uod_tasks"] else "not applicable in visible/partial scope"
    return [
        {
            "method": "MatterDoor / ours",
            "scope": scope,
            **method,
            "localization_signal_aabb_hit": method["gt_containment"],
            "random_aabb_hit_std": "",
            "random_aabb_hit_p10": "",
            "random_aabb_hit_p90": "",
            "notes": f"Generated target-cloud evidence; UOD 3D TP {uod_note}.",
        },
        {
            "method": "No-object baseline",
            "scope": scope,
            "task_count": len(rows),
            "detection_hit_rate": 0.0,
            "gt_containment": 0.0,
            "outside_hallucination": 0.0,
            "energy_score": "",
            "chamfer_distance": "",
            "localization_signal_aabb_hit": 0.0,
            "uod_3d_tp": 0.0 if method["n_uod_tasks"] else "",
            "uod_dnn": "",
            "random_aabb_hit_std": "",
            "random_aabb_hit_p10": "",
            "random_aabb_hit_p90": "",
            "notes": "No target object points are emitted.",
        },
        {
            "method": "Random-object-placement baseline",
            "scope": scope,
            "task_count": len(rows),
            "detection_hit_rate": 1.0,
            "gt_containment": "",
            "outside_hallucination": "",
            "energy_score": "",
            "chamfer_distance": "",
            "localization_signal_aabb_hit": random_hit,
            "uod_3d_tp": "",
            "uod_dnn": "",
            "random_aabb_hit_std": random_std,
            "random_aabb_hit_p10": random_p10,
            "random_aabb_hit_p90": random_p90,
            "notes": "Uniform 100-sample/task spatial heatmap estimate; value is GT AABB hit rate.",
        },
        {
            "method": "Object-everywhere baseline",
            "scope": scope,
            "task_count": len(rows),
            "detection_hit_rate": 1.0,
            "gt_containment": 1.0,
            "outside_hallucination": 1.0,
            "energy_score": "",
            "chamfer_distance": "",
            "localization_signal_aabb_hit": 1.0,
            "uod_3d_tp": 0.0 if method["n_uod_tasks"] else "",
            "uod_dnn": "",
            "random_aabb_hit_std": "",
            "random_aabb_hit_p10": "",
            "random_aabb_hit_p90": "",
            "notes": "Recall-only target-object-everywhere control; not localized.",
        },
        {
            "method": "Everything-everywhere baseline",
            "scope": scope,
            "task_count": len(rows),
            "detection_hit_rate": 1.0,
            "gt_containment": 1.0,
            "outside_hallucination": 1.0,
            "energy_score": "",
            "chamfer_distance": "",
            "localization_signal_aabb_hit": 1.0,
            "uod_3d_tp": 0.0 if method["n_uod_tasks"] else "",
            "uod_dnn": "",
            "random_aabb_hit_std": "",
            "random_aabb_hit_p10": "",
            "random_aabb_hit_p90": "",
            "notes": "All classes everywhere; maximum false-positive burden.",
        },
        {
            "method": "GT oracle ceiling",
            "scope": scope,
            "task_count": len(rows),
            "detection_hit_rate": 1.0,
            "gt_containment": 1.0,
            "outside_hallucination": 0.0,
            "energy_score": 0.0,
            "chamfer_distance": 0.0,
            "localization_signal_aabb_hit": 1.0,
            "uod_3d_tp": 1.0 if method["n_uod_tasks"] else "",
            "uod_dnn": 0.0 if method["n_uod_tasks"] else "",
            "random_aabb_hit_std": "",
            "random_aabb_hit_p10": "",
            "random_aabb_hit_p90": "",
            "notes": "Non-deployable Matterport GT labels and target geometry.",
        },
    ]


def _aggregate_group_table(
    rows: list[dict[str, Any]],
    keys: tuple[str, ...],
    random_rows: list[dict[str, Any]],
    include_support_flag: bool = False,
    all_rows_for_uod_count: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    random_by_key = _random_lookup(random_rows, keys)
    uod_counts = {
        key: sum(1 for row in group_rows if _is_uod_row(row))
        for key, group_rows in _group(all_rows_for_uod_count or rows, keys).items()
    }
    out: list[dict[str, Any]] = []
    for group_key, group_rows in _group(rows, keys).items():
        metrics = _method_metrics(group_rows)
        random_row = random_by_key.get(group_key, {})
        rec = {key: group_key[i] for i, key in enumerate(keys)}
        rec.update(
            {
                "n_tasks": metrics["task_count"],
                "n_uod_tasks": uod_counts.get(group_key, metrics["n_uod_tasks"]),
                "3d_detection_hit_rate": metrics["detection_hit_rate"],
                "gt_containment": metrics["gt_containment"],
                "outside_hallucination": metrics["outside_hallucination"],
                "energy_score": metrics["energy_score"],
                "chamfer_distance": metrics["chamfer_distance"],
                "uod_dnn": metrics["uod_dnn"],
                "uod_3d_tp": metrics["uod_3d_tp"],
                "random_baseline_aabb_hit": random_row.get("random_aabb_hit_rate"),
                "random_baseline_aabb_hit_std": random_row.get("random_aabb_hit_std"),
                "random_baseline_aabb_hit_p10": random_row.get("random_aabb_hit_p10"),
                "random_baseline_aabb_hit_p90": random_row.get("random_aabb_hit_p90"),
                "no_object_hit": 0.0,
                "object_everywhere_hit": 1.0,
                "everything_everywhere_hit": 1.0,
                "gt_oracle": 1.0,
            }
        )
        if include_support_flag:
            rec["support_flag"] = "ok" if metrics["task_count"] >= 5 else "low_support"
        out.append(rec)
    return sorted(out, key=lambda row: (-int(row.get("n_tasks") or 0), tuple(str(row.get(key, "")) for key in keys)))


def _write_required_aggregate_tables(
    out_dir: Path,
    rows3d: list[dict[str, Any]],
    random_group_tables: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    uod_rows = [row for row in rows3d if _is_uod_row(row)]
    random_all = random_group_tables[("all", tuple())][0] if random_group_tables[("all", tuple())] else None
    random_uod = random_group_tables[("uod", tuple())][0] if random_group_tables[("uod", tuple())] else None

    aggregate_all = _aggregate_method_and_baselines(rows3d, random_all, "all_final318")
    aggregate_uod = _aggregate_method_and_baselines(uod_rows, random_uod, "uod_invisible_target")

    by_room_all = _aggregate_group_table(rows3d, ("scene_type",), random_group_tables[("all", ("scene_type",))])
    by_room_uod = _aggregate_group_table(uod_rows, ("scene_type",), random_group_tables[("uod", ("scene_type",))], all_rows_for_uod_count=rows3d)
    by_object_all = _aggregate_group_table(rows3d, ("object",), random_group_tables[("all", ("object",))])
    by_object_uod = _aggregate_group_table(uod_rows, ("object",), random_group_tables[("uod", ("object",))], all_rows_for_uod_count=rows3d)
    by_object_room_all = _aggregate_group_table(
        rows3d,
        ("object", "scene_type"),
        random_group_tables[("all", ("object", "scene_type"))],
        include_support_flag=True,
    )
    by_object_room_uod = _aggregate_group_table(
        uod_rows,
        ("object", "scene_type"),
        random_group_tables[("uod", ("object", "scene_type"))],
        include_support_flag=True,
        all_rows_for_uod_count=rows3d,
    )

    outputs = {
        "aggregate_all_tasks": aggregate_all,
        "aggregate_uod_tasks": aggregate_uod,
        "aggregate_by_room_all": by_room_all,
        "aggregate_by_room_uod": by_room_uod,
        "aggregate_by_object_all": by_object_all,
        "aggregate_by_object_uod": by_object_uod,
        "aggregate_by_object_room_all": by_object_room_all,
        "aggregate_by_object_room_uod": by_object_room_uod,
        "baseline_aggregate_all": [row for row in aggregate_all if row["method"] != "MatterDoor / ours"],
        "baseline_aggregate_uod": [row for row in aggregate_uod if row["method"] != "MatterDoor / ours"],
    }
    for stem, rows in outputs.items():
        _write_csv(out_dir / f"{stem}.csv", rows)
    return outputs


def _validate_final318(
    rows3d: list[dict[str, Any]],
    rows2d: list[dict[str, Any]],
    aggregate_outputs: dict[str, list[dict[str, Any]]],
    uod_audit: dict[str, Any],
) -> None:
    checks = {
        "final_task_count": len(rows3d) == 318,
        "projection_task_count": len(rows2d) == 318,
        "sample_count_100": all(_to_int(row.get("n_samples")) == 100 for row in rows3d),
        "uod_task_count_183": uod_audit["uod_task_count"] == 183,
        "object_type_count_10": len({str(row.get("object")) for row in rows3d}) == 10,
        "room_type_count_5": len({str(row.get("scene_type")) for row in rows3d}) == 5,
        "populated_object_room_count_31": len(_group(rows3d, ("object", "scene_type"))) == 31,
        "baseline_grouping_room_all": len(aggregate_outputs["aggregate_by_room_all"]) == len(_group(rows3d, ("scene_type",))),
        "baseline_grouping_object_all": len(aggregate_outputs["aggregate_by_object_all"]) == len(_group(rows3d, ("object",))),
        "baseline_grouping_object_room_all": len(aggregate_outputs["aggregate_by_object_room_all"]) == len(_group(rows3d, ("object", "scene_type"))),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError("Final318 validation failed: " + ", ".join(failed))
    forbidden = [col for row in aggregate_outputs["aggregate_all_tasks"] for col in row if "2d" in col.lower() or "projection" in col.lower()]
    if forbidden:
        raise RuntimeError("2D/projection columns leaked into main aggregate tables: " + ", ".join(sorted(set(forbidden))))


def _method_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(row for row in rows if row.get("method") == "MatterDoor / ours")


def _paper_method_label(label: Any) -> str:
    text = str(label)
    if text == "Random-object-placement baseline":
        return "Uniform spatial heatmap baseline"
    return text


def _paper_aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows shown in the paper-facing narrative.

    Constant all-negative/all-positive controls are still written to CSV by the
    aggregation code for auditability, but the readable report focuses on the
    deployable method, the uniform spatial prior, and the non-deployable GT
    oracle ceiling.
    """

    keep = {"MatterDoor / ours", "Random-object-placement baseline", "GT oracle ceiling"}
    return [row for row in rows if row.get("method") in keep]


def _gt_oracle_gap(value: Any, oracle: float, lower_is_better: bool = False) -> float | None:
    val = _finite_float(value)
    if val is None:
        return None
    return val - oracle if lower_is_better else oracle - val


def _baseline_role(method: Any) -> str:
    text = str(method)
    if text == "MatterDoor / ours":
        return "method"
    if text == "GT oracle ceiling":
        return "gt_oracle_ceiling"
    if text == "Random-object-placement baseline":
        return "uniform_spatial_heatmap_baseline"
    return "simple_degenerate_baseline"


def _baseline_definition(method: Any) -> str:
    text = str(method)
    if text == "MatterDoor / ours":
        return "Generated target-cloud evidence from the final evaluated pipeline."
    if text == "GT oracle ceiling":
        return "Non-deployable Matterport labels and target geometry; all gaps are zero by definition."
    if text == "Random-object-placement baseline":
        return "Uniform 100-sample/task spatial heatmap over each task search volume, scored by GT AABB hit."
    if text == "No-object baseline":
        return "All tasks emit no target-object support."
    if text == "Object-everywhere baseline":
        return "The queried target object is treated as present everywhere, giving recall without localization."
    if text == "Everything-everywhere baseline":
        return "Every object class is treated as present everywhere, giving recall with maximum false-positive burden."
    return ""


def _write_gt_oracle_simple_baselines(
    out_dir: Path,
    aggregate_outputs: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Emit explicit GT-oracle/simple-baseline tables.

    The main aggregate CSVs already contain these controls. These long-form
    tables make the ceiling comparison easy to consume without mining the
    reader-facing report or the wider audit tables.
    """

    top_rows: list[dict[str, Any]] = []
    for scope, rows in (
        ("all_final318", aggregate_outputs["aggregate_all_tasks"]),
        ("uod_invisible_target", aggregate_outputs["aggregate_uod_tasks"]),
    ):
        for row in rows:
            method = row.get("method")
            top_rows.append(
                {
                    "scope": scope,
                    "method": method,
                    "role": _baseline_role(method),
                    "task_count": row.get("task_count"),
                    "detection_hit_rate": row.get("detection_hit_rate"),
                    "detection_gap_to_gt_oracle": _gt_oracle_gap(row.get("detection_hit_rate"), 1.0),
                    "gt_containment": row.get("gt_containment"),
                    "gt_containment_gap_to_gt_oracle": _gt_oracle_gap(row.get("gt_containment"), 1.0),
                    "outside_hallucination": row.get("outside_hallucination"),
                    "outside_hallucination_excess_over_gt_oracle": _gt_oracle_gap(row.get("outside_hallucination"), 0.0, lower_is_better=True),
                    "energy_score": row.get("energy_score"),
                    "energy_score_excess_over_gt_oracle": _gt_oracle_gap(row.get("energy_score"), 0.0, lower_is_better=True),
                    "chamfer_distance": row.get("chamfer_distance"),
                    "chamfer_excess_over_gt_oracle": _gt_oracle_gap(row.get("chamfer_distance"), 0.0, lower_is_better=True),
                    "localization_signal_aabb_hit": row.get("localization_signal_aabb_hit"),
                    "localization_gap_to_gt_oracle": _gt_oracle_gap(row.get("localization_signal_aabb_hit"), 1.0),
                    "uod_3d_tp": row.get("uod_3d_tp"),
                    "uod_3d_tp_gap_to_gt_oracle": _gt_oracle_gap(row.get("uod_3d_tp"), 1.0),
                    "definition": _baseline_definition(method),
                }
            )

    group_rows: list[dict[str, Any]] = []
    group_specs = (
        ("all_final318", "room", ("scene_type",), aggregate_outputs["aggregate_by_room_all"]),
        ("uod_invisible_target", "room", ("scene_type",), aggregate_outputs["aggregate_by_room_uod"]),
        ("all_final318", "object", ("object",), aggregate_outputs["aggregate_by_object_all"]),
        ("uod_invisible_target", "object", ("object",), aggregate_outputs["aggregate_by_object_uod"]),
        ("all_final318", "object_room", ("object", "scene_type"), aggregate_outputs["aggregate_by_object_room_all"]),
        ("uod_invisible_target", "object_room", ("object", "scene_type"), aggregate_outputs["aggregate_by_object_room_uod"]),
    )
    baseline_specs = (
        ("MatterDoor / ours", "3d_detection_hit_rate", "gt_containment", "method"),
        ("Uniform spatial heatmap baseline", "random_baseline_aabb_hit", "random_baseline_aabb_hit", "uniform_spatial_heatmap_baseline"),
        ("No-object baseline", "no_object_hit", "no_object_hit", "simple_degenerate_baseline"),
        ("Object-everywhere baseline", "object_everywhere_hit", "object_everywhere_hit", "simple_degenerate_baseline"),
        ("Everything-everywhere baseline", "everything_everywhere_hit", "everything_everywhere_hit", "simple_degenerate_baseline"),
        ("GT oracle ceiling", "gt_oracle", "gt_oracle", "gt_oracle_ceiling"),
    )
    for scope, group_kind, keys, rows in group_specs:
        for row in rows:
            base = {
                "scope": scope,
                "group_kind": group_kind,
                "task_count": row.get("n_tasks"),
                "n_uod_tasks": row.get("n_uod_tasks"),
                "support_flag": row.get("support_flag"),
            }
            for key in keys:
                base[key] = row.get(key)
            for label, value_key, localization_key, role in baseline_specs:
                value = row.get(value_key)
                localization = row.get(localization_key)
                group_rows.append(
                    {
                        **base,
                        "method": label,
                        "role": role,
                        "3d_detection_or_hit_rate": value,
                        "3d_detection_gap_to_gt_oracle": _gt_oracle_gap(value, 1.0),
                        "localization_signal_aabb_hit": localization,
                        "localization_gap_to_gt_oracle": _gt_oracle_gap(localization, 1.0),
                        "gt_oracle": row.get("gt_oracle"),
                        "definition": _baseline_definition(
                            "Random-object-placement baseline" if label == "Uniform spatial heatmap baseline" else label
                        ),
                    }
                )

    outputs = {
        "gt_oracle_simple_baselines": top_rows,
        "gt_oracle_simple_baselines_by_group": group_rows,
    }
    for stem, rows in outputs.items():
        _write_csv(out_dir / "tables" / f"{stem}.csv", rows)
    return outputs


def _generate_primary_uod_figures(
    out_dir: Path,
    aggregate_outputs: dict[str, list[dict[str, Any]]],
    figure_manifest: list[dict[str, str]],
) -> list[dict[str, str]]:
    fig_dir = out_dir / "figures"
    uod_aggregate = _paper_aggregate_rows(aggregate_outputs["aggregate_uod_tasks"])
    labels = [_paper_method_label(row["method"]).replace(" baseline", "") for row in uod_aggregate]
    detection_vals = [_finite_float(row.get("detection_hit_rate")) for row in uod_aggregate]
    localization_vals = [_finite_float(row.get("localization_signal_aabb_hit")) for row in uod_aggregate]
    path = fig_dir / "uod_aggregate_baseline_comparison.svg"
    _write_grouped_bar_svg(
        path,
        "UOD Invisible-Target Baseline Comparison",
        labels,
        [
            ("3D hit/detection", detection_vals, "#2171b5"),
            ("localization/AABB", localization_vals, "#238b45"),
        ],
        "rate",
    )
    figure_manifest.append({"figure": _rel(path), "role": "Primary UOD aggregate baseline comparison"})

    by_object = aggregate_outputs["aggregate_by_object_uod"]
    object_labels = [str(row["object"]) for row in sorted(by_object, key=lambda row: OBJECT_ORDER.index(str(row["object"])) if str(row["object"]) in OBJECT_ORDER else 999)]
    object_by_label = {str(row["object"]): row for row in by_object}
    path = fig_dir / "uod_metric_by_object.svg"
    _write_grouped_bar_svg(
        path,
        "UOD Metrics by Object",
        object_labels,
        [
            ("3D detection", [_finite_float(object_by_label[label].get("3d_detection_hit_rate")) for label in object_labels], "#2171b5"),
            ("uniform AABB", [_finite_float(object_by_label[label].get("random_baseline_aabb_hit")) for label in object_labels], "#737373"),
        ],
        "rate",
    )
    figure_manifest.append({"figure": _rel(path), "role": "Primary UOD metric by object"})

    by_room = aggregate_outputs["aggregate_by_room_uod"]
    room_labels = [str(row["scene_type"]) for row in sorted(by_room, key=lambda row: ROOM_ORDER.index(str(row["scene_type"])) if str(row["scene_type"]) in ROOM_ORDER else 999)]
    room_by_label = {str(row["scene_type"]): row for row in by_room}
    path = fig_dir / "uod_metric_by_room.svg"
    _write_grouped_bar_svg(
        path,
        "UOD Metrics by Room",
        room_labels,
        [
            ("3D detection", [_finite_float(room_by_label[label].get("3d_detection_hit_rate")) for label in room_labels], "#2171b5"),
            ("uniform AABB", [_finite_float(room_by_label[label].get("random_baseline_aabb_hit")) for label in room_labels], "#737373"),
        ],
        "rate",
    )
    figure_manifest.append({"figure": _rel(path), "role": "Primary UOD metric by room"})

    by_object_room_uod = aggregate_outputs["aggregate_by_object_room_uod"]
    heat_values_uod = {
        (str(row["object"]), str(row["scene_type"])): _finite_float(row.get("3d_detection_hit_rate"))
        for row in by_object_room_uod
    }
    uod_rooms = [
        room
        for room in ("bathroom", "bedroom", "kitchen", "living_room", "office")
        if any(str(row.get("scene_type")) == room for row in by_object_room_uod)
    ]
    uod_objects = [obj for obj in OBJECT_ORDER if any(str(row.get("object")) == obj for row in by_object_room_uod)]
    path = fig_dir / "heatmap_uod_3d_detection_by_object_room.svg"
    _write_heatmap_svg(path, "UOD 3D Detection by Object and Room", uod_objects, uod_rooms, heat_values_uod, "pct", "blue")
    figure_manifest.append({"figure": _rel(path), "role": "Primary UOD object-room heatmap"})

    _write_csv(out_dir / "figures" / "figure_manifest.csv", figure_manifest, ["figure", "role"])
    return figure_manifest


def _figure_link(path: str, title: str, caption: str) -> str:
    if not path:
        return ""
    alt = escape(f"{title}: {caption}", quote=True)
    href = escape(path, quote=True)
    return "\n".join(
        [
            '<figure style="margin: 1.4rem 0 2rem; padding: 1rem; background: #ffffff; border: 1px solid #d8dee4; border-radius: 6px;">',
            f'  <a href="{href}"><img src="{href}" alt="{alt}" style="display: block; width: 100%; max-width: 920px; margin: 0 auto; background: #ffffff;" /></a>',
            f'  <figcaption style="margin-top: 0.75rem; color: #4b5563; font-size: 0.95em; line-height: 1.45;"><strong>{escape(title)}.</strong> {escape(caption)}</figcaption>',
            "</figure>",
        ]
    )


def _open_link(path: str, label: str | None = None) -> str:
    return f"[{label or Path(path).stem}]({path})" if path else "NA"


def _cell_metric(n: int, det3: float | None, det2: float | None) -> str:
    if n <= 0:
        return "0"
    return f"{n}; 3D {_format_num(det3, 1, True)}; 2D {_format_num(det2, 1, True)}"


def _populated_object_room_rows(
    by_object_room_3d: list[dict[str, Any]],
    by_object_room_2d: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    two_d = {(str(row["object"]), str(row["scene_type"])): row for row in by_object_room_2d}
    rows = []
    for row3d in sorted(
        by_object_room_3d,
        key=lambda row: (
            OBJECT_ORDER.index(str(row["object"])) if str(row["object"]) in OBJECT_ORDER else 999,
            ROOM_ORDER.index(str(row["scene_type"])) if str(row["scene_type"]) in ROOM_ORDER else 999,
        ),
    ):
        key = (str(row3d["object"]), str(row3d["scene_type"]))
        row2d = two_d.get(key, {})
        rows.append(
            {
                "object": key[0],
                "room": key[1],
                "tasks": int(_to_float(row3d.get("n_tasks")) or 0),
                "uod": int(_to_float(row3d.get("n_uod_applicable_tasks")) or 0),
                "det3": _format_num(row3d.get("detection_rate"), 1, True),
                "det2": _format_num(row2d.get("projection_detection_rate"), 1, True),
                "contain": _format_num(row3d.get("gt_search_containment_fraction"), 1, True),
                "energy": _format_num(row3d.get("energy_score_m"), 2),
                "chamfer": _format_num(row3d.get("chamfer_mean_m"), 2),
                "iou": _format_num(row2d.get("bbox_iou_mean"), 3),
                "center": _format_num(row2d.get("centroid_in_gt_bbox_rate"), 1, True),
                "uod_dnn": _format_num(row3d.get("uod_dnn_3d"), 3),
            }
        )
    return rows


def _object_room_matrix_rows(
    by_object_room_3d: list[dict[str, Any]],
    by_object_room_2d: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    three_d = {(str(row["object"]), str(row["scene_type"])): row for row in by_object_room_3d}
    two_d = {(str(row["object"]), str(row["scene_type"])): row for row in by_object_room_2d}
    rows = []
    for obj in OBJECT_ORDER:
        if not any(key[0] == obj for key in three_d):
            continue
        rec: dict[str, Any] = {"object": obj}
        for room in ("bathroom", "bedroom", "kitchen", "living_room", "office"):
            row3d = three_d.get((obj, room), {})
            row2d = two_d.get((obj, room), {})
            n = int(_to_float(row3d.get("n_tasks")) or 0)
            rec[room] = _cell_metric(
                n,
                _finite_float(row3d.get("detection_rate")),
                _finite_float(row2d.get("projection_detection_rate")),
            )
        rows.append(rec)
    return rows


def _build_report_block(
    out_dir: Path,
    rows3d: list[dict[str, Any]],
    rows2d: list[dict[str, Any]],
    vlm_summary: dict[str, Any],
    kl_rows: list[dict[str, Any]],
    global_rows: list[dict[str, Any]],
    by_object_3d: list[dict[str, Any]],
    by_object_2d: list[dict[str, Any]],
    by_room_3d: list[dict[str, Any]],
    by_room_2d: list[dict[str, Any]],
    by_observation_3d: list[dict[str, Any]],
    by_observation_2d: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    random_summary: list[dict[str, Any]],
    figure_manifest: list[dict[str, str]],
    merged_rows: list[dict[str, Any]],
) -> str:
    figs = {Path(row["figure"]).name: row["figure"] for row in figure_manifest}
    overall = vlm_summary.get("overall", {})
    plaus = vlm_summary.get("plausibility_adjusted_overall", {})
    baseline_top = []
    for label in ("No-object baseline", "Random-object-placement baseline", "MatterDoor method", "GT oracle ceiling", "Object-everywhere baseline", "Everything-everywhere baseline"):
        row3d = next((row for row in baseline_rows if row.get("baseline") == label and row.get("setting") == "3D"), None)
        row2d = next((row for row in baseline_rows if row.get("baseline") == label and row.get("setting") in {"2D", "2D/3D"}), None)
        rowd = next((row for row in baseline_rows if row.get("baseline") == label and row.get("setting") == "discrete"), None)
        if label == "MatterDoor method":
            loc_signal = (
                f"containment {_format_num(row3d.get('gt_search_containment_fraction') if row3d else None, 2, True)}; "
                f"outside hallucination {_format_num(row3d.get('outside_search_hallucination_fraction') if row3d else None, 2, True)}"
            )
        elif label == "GT oracle ceiling":
            loc_signal = "perfect GT labels and geometry"
        elif label == "Random-object-placement baseline":
            loc_signal = f"AABB hit {_format_num(row2d.get('localization_hit_rate') if row2d else None, 2, True)}"
        elif label == "No-object baseline":
            loc_signal = "0.00%"
        elif label == "Object-everywhere baseline":
            loc_signal = "trivial containment; not localized"
        else:
            loc_signal = "trivial containment; max FP"
        baseline_top.append(
            {
                "baseline": label,
                "discrete": "NA" if rowd is None else _format_num(rowd.get("recall"), 2, True),
                "precision": "NA" if rowd is None else _format_num(rowd.get("precision"), 2, True),
                "2d": "NA" if row2d is None else _format_num(row2d.get("detection_rate"), 2, True),
                "3d": _format_num(
                    (row3d or row2d or {}).get("detection_rate"),
                    2,
                    True,
                )
                if (row3d or row2d)
                else "NA",
                "localization": loc_signal,
            }
        )

    global_display = []
    for row in global_rows:
        global_display.append(
            {
                "setting": row["setting"],
                "metric": row["metric"],
                "value": _format_num(row["value"], row.get("digits", 3), bool(row.get("pct"))),
                "n": row["n"],
                "missing": row.get("missing", 0),
            }
        )

    random_rows = []
    for draws in sorted({_to_int(row.get("draws_per_task")) for row in random_summary}):
        hit = next((row for row in random_summary if row.get("metric") == "aabb_hit_rate" and _to_int(row.get("draws_per_task")) == draws), None)
        dist = next(
            (
                row
                for row in random_summary
                if row.get("metric") == "mean_best_normalized_distance" and _to_int(row.get("draws_per_task")) == draws
            ),
            None,
        )
        random_rows.append(
            {
                "draws": draws,
                "hit": f"{_format_num(hit.get('mean'), 2, True)} +/- {_format_num(hit.get('std'), 2, True)}" if hit else "NA",
                "p10p90": f"{_format_num(hit.get('p10'), 2, True)} to {_format_num(hit.get('p90'), 2, True)}" if hit else "NA",
                "dist": _format_num(dist.get("mean"), 3) if dist else "NA",
            }
        )

    pairs = []
    for row in merged_rows:
        x = _finite_float(row.get("projection_detection_rate_2d"))
        y = _finite_float(row.get("detection_rate_3d"))
        if x is not None and y is not None:
            pairs.append((x, y))
    corr_2d3d = _pearson(pairs)
    abs_diffs = [abs(x - y) for x, y in pairs]
    large_disagree = [row for row in merged_rows if (_finite_float(row.get("detection_rate_3d_minus_2d")) or 0.0) >= 0.10 or (_finite_float(row.get("detection_rate_3d_minus_2d")) or 0.0) <= -0.10]
    bottom_3d = sorted(by_object_3d, key=lambda row: _finite_float(row.get("detection_rate")) if _finite_float(row.get("detection_rate")) is not None else 999)[:3]
    high_energy = sorted(by_object_3d, key=lambda row: _finite_float(row.get("energy_score_m")) or -1, reverse=True)[:3]
    method_3d_det = _weighted_rate(rows3d, "n_detected", "n_samples", "detection_rate")
    method_2d_det = _weighted_rate(rows2d, "n_projected_samples", "n_samples", "projection_detection_rate")
    gt_containment = _mean_key(rows3d, "gt_search_containment_fraction")
    outside_hallucination = _mean_key(rows3d, "outside_search_hallucination_fraction")
    energy_score = _mean_key(rows3d, "energy_score_m")
    random_x100_hit = next((row.get("mean") for row in random_summary if row.get("metric") == "aabb_hit_rate" and _to_int(row.get("draws_per_task")) == 100), None)
    oracle_rows = [
        {
            "metric": "Discrete exact recall",
            "method": _format_num(overall.get("tpr_recall"), 2, True),
            "oracle": "100.00%",
            "gap": _format_num(1.0 - (_finite_float(overall.get("tpr_recall")) or 0.0), 2, True),
            "meaning": "VLM nearly never rejects a true benchmark target.",
        },
        {
            "metric": "3D target detection",
            "method": _format_num(method_3d_det, 2, True),
            "oracle": "100.00%",
            "gap": _format_num(1.0 - (method_3d_det or 0.0), 2, True),
            "meaning": "Generated target evidence is present in most samples, but not all.",
        },
        {
            "metric": "GT search containment",
            "method": _format_num(gt_containment, 2, True),
            "oracle": "100.00%",
            "gap": _format_num(1.0 - (gt_containment or 0.0), 2, True),
            "meaning": "Search volumes almost always cover the true object support.",
        },
        {
            "metric": "Outside-search hallucination",
            "method": _format_num(outside_hallucination, 2, True),
            "oracle": "0.00%",
            "gap": _format_num(outside_hallucination, 2, True),
            "meaning": "Very little generated target evidence leaks outside the search volume.",
        },
        {
            "metric": "Energy score",
            "method": _format_num(energy_score, 3) + " m",
            "oracle": "0.000 m",
            "gap": _format_num(energy_score, 3) + " m",
            "meaning": "This is the remaining 3D geometric spread/error to reduce.",
        },
        {
            "metric": "2D projected detection",
            "method": _format_num(method_2d_det, 2, True),
            "oracle": "100.00%",
            "gap": _format_num(1.0 - (method_2d_det or 0.0), 2, True),
            "meaning": "2D evidence mirrors 3D evidence; the two are not telling conflicting stories.",
        },
    ]
    by_object_room_3d = _aggregate_3d(rows3d, ("object", "scene_type"))
    by_object_room_2d = _aggregate_2d(rows2d, ("object", "scene_type"))
    object_room_matrix = _object_room_matrix_rows(by_object_room_3d, by_object_room_2d)
    object_room_details = _populated_object_room_rows(by_object_room_3d, by_object_room_2d)
    figure_rows = [
        {
            "name": "Baseline comparison",
            "link": _open_link(figs.get("baseline_comparison_detection_and_localization.svg", ""), "open"),
        },
        {"name": "Random baseline sweep", "link": _open_link(figs.get("baseline_random_sweep.svg", ""), "open")},
        {"name": "3D object-room heatmap", "link": _open_link(figs.get("heatmap_3d_detection_by_object_room.svg", ""), "open")},
        {"name": "2D object-room heatmap", "link": _open_link(figs.get("heatmap_2d_projection_detection_by_object_room.svg", ""), "open")},
        {"name": "Object trend", "link": _open_link(figs.get("trend_detection_by_object_2d_vs_3d.svg", ""), "open")},
        {"name": "Room trend", "link": _open_link(figs.get("trend_detection_by_room_2d_vs_3d.svg", ""), "open")},
        {"name": "Observation trend", "link": _open_link(figs.get("trend_detection_by_observation_2d_vs_3d.svg", ""), "open")},
        {"name": "2D/3D agreement", "link": _open_link(figs.get("agreement_scatter_2d_projection_vs_3d_detection.svg", ""), "open")},
        {"name": "Non-spatial KL", "link": _open_link(figs.get("kl_by_room_nonspatial.svg", ""), "open")},
    ]

    lines = [
        START_MARKER,
        "",
        "## Final 318 Results Aggregation",
        "",
        "This section is the reader-facing aggregation for the final 318 MatterDoor runs. It reports only populated benchmark cells and keeps discrete, 2D, and 3D metrics separate.",
        "",
        "### Figure Links",
        "",
        _markdown_table(
            figure_rows,
            [
                ("name", "Figure", "left"),
                ("link", "Link", "left"),
            ],
        ),
        "",
        "The figures are embedded near the tables they explain. Each image is shown on an explicit white canvas with a short caption so the reader can connect the visual evidence to the numeric result.",
        "",
        "### Headline Metrics",
        "",
        _markdown_table(
            global_display,
            [
                ("setting", "Setting", "left"),
                ("metric", "Metric", "left"),
                ("value", "Value", "right"),
                ("n", "Rows", "right"),
                ("missing", "Missing/nonfinite", "right"),
            ],
        ),
        "",
        "### Baseline Comparisons",
        "",
        "The table below puts the method next to four intentionally naive controls and the non-deployable GT oracle ceiling. `Random-object-placement` is a seeded stress test over uniformly sampled target centers in each final 3D search volume; the sweep is shown immediately after the top-line comparison. `Object-everywhere` and `Everything-everywhere` are recall-only controls: they can look perfect on detection/containment while carrying no useful localization signal.",
        "",
        _markdown_table(
            baseline_top,
            [
                ("baseline", "Baseline / method", "left"),
                ("discrete", "Discrete recall", "right"),
                ("precision", "Discrete precision", "right"),
                ("2d", "2D detection", "right"),
                ("3d", "3D detection", "right"),
                ("localization", "Localization signal", "right"),
            ],
        ),
        "",
        "Random-object-placement variance settings: seeds `0..19`; placements per task `1, 5, 10, 25, 100`; hit criterion is at least one sampled center inside the GT target-object AABB in floor frame. These are reported as a stress sweep, not tuned.",
        "",
        _markdown_table(
            random_rows,
            [
                ("draws", "Draws/task", "right"),
                ("hit", "AABB hit mean +/- std", "right"),
                ("p10p90", "Seed p10..p90", "right"),
                ("dist", "Mean best normalized distance", "right"),
            ],
        ),
        "",
        _figure_link(
            figs.get("baseline_comparison_detection_and_localization.svg", ""),
            "Baseline comparison",
            "MatterDoor is compared with no-object, random-placement, recall-only, and GT-oracle controls. The useful contrast is localization signal, not recall alone.",
        ),
        "",
        _figure_link(
            figs.get("baseline_random_sweep.svg", ""),
            "Random placement sweep",
            "Increasing the number of random target centers still rarely lands inside the GT object AABB, showing that the reported search prior is not explained by random placement.",
        ),
        "",
        "### GT Oracle Ceiling And Robotics Meaning",
        "",
        "All 318 retained tasks have non-empty Matterport target-object ground truth, so a non-deployable GT oracle is available as a ceiling. The oracle is not a fair method baseline; it is a sanity bound that asks how far the deployable pipeline sits from perfect labels and perfect geometry.",
        "",
        _markdown_table(
            oracle_rows,
            [
                ("metric", "Metric", "left"),
                ("method", "MatterDoor", "right"),
                ("oracle", "GT oracle", "right"),
                ("gap", "Gap to oracle", "right"),
                ("meaning", "Interpretation", "left"),
            ],
        ),
        "",
        "From a robotics perspective, the useful result is not that recall can be made trivial by filling the world with objects. The useful result is that the method keeps a high-recall 3D search region: mean GT containment is "
        + f"`{_format_num(gt_containment, 2, True)}` with outside-search hallucination `{_format_num(outside_hallucination, 2, True)}`. "
        + "The lightweight random-placement stress test is the clearest extra experiment: even with 100 random target centers per task, the mean GT AABB hit rate is only "
        + f"`{_format_num(random_x100_hit, 2, True)}`, so the localization signal is not explained by random sampling in the same search volumes.",
        "",
        "### Object-Room Coverage And Detection",
        "",
        "Each cell is `tasks; 3D detection; 2D projected detection`. The benchmark has 31 populated object-room cells out of the possible 50 room/object combinations.",
        "",
        _markdown_table(
            object_room_matrix,
            [
                ("object", "Object", "left"),
                ("bathroom", "Bathroom", "left"),
                ("bedroom", "Bedroom", "left"),
                ("kitchen", "Kitchen", "left"),
                ("living_room", "Living room", "left"),
                ("office", "Office", "left"),
            ],
        ),
        "",
        _figure_link(
            figs.get("heatmap_3d_detection_by_object_room.svg", ""),
            "3D object-room detection",
            "Populated cells reveal where generated target evidence is reliable and where the method is stressed, with sinks and several sparse categories standing out.",
        ),
        "",
        _figure_link(
            figs.get("heatmap_2d_projection_detection_by_object_room.svg", ""),
            "2D projected detection",
            "The projected-cloud view mirrors the 3D heatmap, making it a visual consistency check rather than a separate mask-quality claim.",
        ),
        "",
        "### Populated Object-Room Metrics",
        "",
        "These are the main populated benchmark cells. The 2D column is kept only as a projection-detection cross-check; the 3D columns carry the robotics localization claim.",
        "",
        _markdown_table(
            object_room_details,
            [
                ("object", "Object", "left"),
                ("room", "Room", "left"),
                ("tasks", "Tasks", "right"),
                ("uod", "UOD tasks", "right"),
                ("det3", "3D det", "right"),
                ("det2", "2D det", "right"),
                ("contain", "GT contain", "right"),
                ("energy", "Energy m", "right"),
                ("chamfer", "Chamfer m", "right"),
                ("uod_dnn", "UOD DNN", "right"),
            ],
        ),
        "",
        "### Discrete Metrics And Non-Spatial KL",
        "",
        "**Discrete.** The VLM gate has "
        + f"{int(overall.get('tp', 0))}/{int(overall.get('gt_positive', 0))} exact true positives, "
        + f"exact recall {_format_num(overall.get('tpr_recall'), 2, True)}, strict exact precision {_format_num(overall.get('precision'), 2, True)}, "
        + f"and plausibility-adjusted precision {_format_num(plaus.get('plausible_precision'), 2, True)}. Non-spatial KL is lower than uniform in every room.",
        "",
        _markdown_table(
            [
                {
                    "room": row["canonical_room"],
                    "tasks": int(_to_float(row.get("gt_task_count")) or 0),
                    "kl_vlm": _format_num(row.get("kl_gt_to_vlm_score_bits"), 3),
                    "kl_uniform": _format_num(row.get("kl_gt_to_uniform_bits"), 3),
                    "top_gt": row.get("top_gt_object"),
                    "top_vlm": row.get("top_vlm_score_object"),
                }
                for row in kl_rows
            ],
            [
                ("room", "Room", "left"),
                ("tasks", "GT tasks", "right"),
                ("kl_vlm", "KL GT->VLM bits", "right"),
                ("kl_uniform", "KL GT->uniform bits", "right"),
                ("top_gt", "Top GT", "left"),
                ("top_vlm", "Top VLM", "left"),
            ],
        ),
        "",
        _figure_link(
            figs.get("kl_by_room_nonspatial.svg", ""),
            "Non-spatial room-object KL",
            "Room-level VLM object distributions stay closer to GT than a uniform prior, supporting the semantic gate before the spatial results are considered.",
        ),
        "",
        "The KL values above are the non-spatial VLM room-object KL values. Spatial 3D KL is not used in this comparison.",
        "",
        "### Object-Level 3D Metrics",
        "",
        "Detection and energy/chamfer summarize target evidence; containment and hallucination summarize search-volume behavior; UOD metrics are reported only for `on_image_outside_crop` tasks.",
        "",
        _markdown_table(
            [
                {
                    "object": row["object"],
                    "tasks": int(row["n_tasks"]),
                    "det": _format_num(row.get("detection_rate"), 2, True),
                    "chamfer": _format_num(row.get("chamfer_mean_m"), 3),
                    "energy": _format_num(row.get("energy_score_m"), 3),
                    "contain": _format_num(row.get("gt_search_containment_fraction"), 2, True),
                    "uod": _format_num(row.get("uod_dnn_3d"), 3),
                }
                for row in sorted(by_object_3d, key=lambda r: _finite_float(r.get("detection_rate")) or -1, reverse=True)
            ],
            [
                ("object", "Object", "left"),
                ("tasks", "Tasks", "right"),
                ("det", "3D detection", "right"),
                ("chamfer", "Chamfer m", "right"),
                ("energy", "Energy m", "right"),
                ("contain", "GT containment", "right"),
                ("uod", "UOD DNN", "right"),
            ],
        ),
        "",
        "### Trends And Agreement",
        "",
        "The trend figures below should be read as agreement and failure-profile views: they show whether projected 2D evidence, 3D target evidence, room grouping, and observation regime tell the same result story.",
        "",
        _figure_link(
            figs.get("trend_detection_by_object_2d_vs_3d.svg", ""),
            "Object-level detection trend",
            "2D projected detection and 3D target detection track closely across object classes, while sinks, TVs, and refrigerators remain the clearest stress cases.",
        ),
        "",
        _figure_link(
            figs.get("trend_detection_by_room_2d_vs_3d.svg", ""),
            "Room-level detection trend",
            "Aggregating by room checks whether the result depends on a single scene type; the main 2D/3D agreement remains visible at this level.",
        ),
        "",
        _figure_link(
            figs.get("trend_detection_by_observation_2d_vs_3d.svg", ""),
            "Observation-regime detection trend",
            "The outside-crop and partial-evidence regimes are separated so UOD-style search behavior is not conflated with visible-object completion.",
        ),
        "",
        _figure_link(
            figs.get("agreement_scatter_2d_projection_vs_3d_detection.svg", ""),
            "2D and 3D agreement",
            "Task-level projected detection and 3D detection lie almost on the identity line, supporting the use of 3D metrics as the primary robotics claim.",
        ),
        "",
        "### Interpretation",
        "",
        f"- **The metrics agree on the main story.** 2D projected detection and 3D target detection are almost identical: Pearson `r={_format_num(corr_2d3d, 3)}`, mean absolute task-level difference `{_format_num(_mean(abs_diffs), 3)}`, and `{len(large_disagree)}` tasks differ by at least 10 percentage points. This supports using the 3D metrics as the primary claim.",
        f"- **The method beats naive baselines where it matters.** It reaches `{_format_num(_weighted_rate(rows3d, 'n_detected', 'n_samples'), 2, True)}` 3D target detection and `{_format_num(gt_containment, 2, True)}` GT search containment. A no-object baseline is zero, while object/everything-everywhere baselines are non-localized recall tricks. The random x100 placement sweep hits the GT AABB only `{_format_num(next((row.get('mean') for row in random_summary if row.get('metric') == 'aabb_hit_rate' and _to_int(row.get('draws_per_task')) == 100), None), 2, True)}`.",
        "- **The weak cases are specific.** Lowest 3D detection objects: "
        + ", ".join(f"{row['object']} ({_format_num(row.get('detection_rate'), 1, True)})" for row in bottom_3d)
        + ". Highest mean energy objects: "
        + ", ".join(f"{row['object']} ({_format_num(row.get('energy_score_m'), 3)} m)" for row in high_energy)
        + ".",
        "- **The main caveat is geometric quality, not semantic recall.** Detection and containment are strong; energy/chamfer show that some object classes still have spatial spread. UOD metrics apply only to the 183 `on_image_outside_crop` tasks.",
        "",
        "### Table Files",
        "",
        _markdown_table(
            [
                {"table": "Global headline metrics", "link": _open_link(_rel(out_dir / "tables" / "global_key_metrics.csv"), "open")},
                {"table": "Baseline comparisons", "link": _open_link(_rel(out_dir / "tables" / "baseline_comparisons.csv"), "open")},
                {"table": "Random sweep summary", "link": _open_link(_rel(out_dir / "tables" / "baseline_random_sweep_summary.csv"), "open")},
                {"table": "Object-room 3D summary", "link": _open_link(_rel(out_dir / "tables" / "summary_by_object_room_3d.csv"), "open")},
                {"table": "Object-room 2D summary", "link": _open_link(_rel(out_dir / "tables" / "summary_by_object_room_2d.csv"), "open")},
                {"table": "Merged task metrics", "link": _open_link(_rel(out_dir / "tables" / "merged_task_metrics_2d_3d.csv"), "open")},
                {"table": "Metric missingness", "link": _open_link(_rel(out_dir / "tables" / "metric_missingness.csv"), "open")},
            ],
            [
                ("table", "Table", "left"),
                ("link", "Link", "left"),
            ],
        ),
        "",
        END_MARKER,
    ]
    return "\n".join(lines) + "\n"


def _build_report_block(
    out_dir: Path,
    rows3d: list[dict[str, Any]],
    rows2d: list[dict[str, Any]],
    vlm_summary: dict[str, Any],
    kl_rows: list[dict[str, Any]],
    global_rows: list[dict[str, Any]],
    by_object_3d: list[dict[str, Any]],
    by_object_2d: list[dict[str, Any]],
    by_room_3d: list[dict[str, Any]],
    by_room_2d: list[dict[str, Any]],
    by_observation_3d: list[dict[str, Any]],
    by_observation_2d: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    random_summary: list[dict[str, Any]],
    figure_manifest: list[dict[str, str]],
    merged_rows: list[dict[str, Any]],
    aggregate_outputs: dict[str, list[dict[str, Any]]] | None = None,
    uod_audit: dict[str, Any] | None = None,
) -> str:
    """Build the revised UOD-first paper-facing report block.

    The older implementation remains above for provenance, but this definition
    intentionally overrides it. It keeps 2D projection material out of the main
    benchmark tables and moves it into an explicitly labelled support section.
    """

    if aggregate_outputs is None or uod_audit is None:
        raise RuntimeError("Revised report block requires aggregate_outputs and uod_audit.")

    figs = {Path(row["figure"]).name: row["figure"] for row in figure_manifest}
    all_method = _method_row(aggregate_outputs["aggregate_all_tasks"])
    uod_method = _method_row(aggregate_outputs["aggregate_uod_tasks"])
    uod_rows = [row for row in rows3d if _is_uod_row(row)]
    object_room_all = aggregate_outputs["aggregate_by_object_room_all"]
    object_room_uod = aggregate_outputs["aggregate_by_object_room_uod"]
    random_x100 = next(
        (row for row in random_summary if row.get("metric") == "aabb_hit_rate" and _to_int(row.get("draws_per_task")) == 100),
        {},
    )

    def fmt_rate(value: Any) -> str:
        return _format_num(value, 2, True)

    def fmt_metric(value: Any) -> str:
        return _format_num(value, 3)

    def agg_display(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for row in rows:
            random_note = ""
            if row.get("method") == "Random-object-placement baseline" and row.get("random_aabb_hit_std") not in ("", None):
                random_note = (
                    f"; 100-sample mean +/- std {fmt_rate(row.get('localization_signal_aabb_hit'))} +/- "
                    f"{fmt_rate(row.get('random_aabb_hit_std'))}, p10..p90 "
                    f"{fmt_rate(row.get('random_aabb_hit_p10'))}..{fmt_rate(row.get('random_aabb_hit_p90'))}"
                )
            out.append(
                {
                    "method": _paper_method_label(row.get("method")),
                    "task_count": row.get("task_count"),
                    "det": fmt_rate(row.get("detection_hit_rate")),
                    "contain": fmt_rate(row.get("gt_containment")),
                    "outside": fmt_rate(row.get("outside_hallucination")),
                    "energy": fmt_metric(row.get("energy_score")),
                    "chamfer": fmt_metric(row.get("chamfer_distance")),
                    "loc": fmt_rate(row.get("localization_signal_aabb_hit")),
                    "uod": fmt_rate(row.get("uod_3d_tp")),
                    "notes": str(row.get("notes", "")) + random_note,
                }
            )
        return out

    def group_display(rows: list[dict[str, Any]], label_key: str) -> list[dict[str, Any]]:
        out = []
        for row in rows:
            out.append(
                {
                    label_key: row.get(label_key),
                    "n": row.get("n_tasks"),
                    "uod_n": row.get("n_uod_tasks"),
                    "det": fmt_rate(row.get("3d_detection_hit_rate")),
                    "contain": fmt_rate(row.get("gt_containment")),
                    "outside": fmt_rate(row.get("outside_hallucination")),
                    "energy": fmt_metric(row.get("energy_score")),
                    "chamfer": fmt_metric(row.get("chamfer_distance")),
                    "uod_dnn": fmt_metric(row.get("uod_dnn")),
                    "uniform": fmt_rate(row.get("random_baseline_aabb_hit")),
                    "oracle": fmt_rate(row.get("gt_oracle")),
                }
            )
        return out

    def object_room_display(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for row in rows:
            out.append(
                {
                    "object": row.get("object"),
                    "room": row.get("scene_type"),
                    "n": row.get("n_tasks"),
                    "uod_n": row.get("n_uod_tasks"),
                    "det": fmt_rate(row.get("3d_detection_hit_rate")),
                    "contain": fmt_rate(row.get("gt_containment")),
                    "outside": fmt_rate(row.get("outside_hallucination")),
                    "energy": fmt_metric(row.get("energy_score")),
                    "chamfer": fmt_metric(row.get("chamfer_distance")),
                    "uod_dnn": fmt_metric(row.get("uod_dnn")),
                    "uniform": fmt_rate(row.get("random_baseline_aabb_hit")),
                    "support": row.get("support_flag"),
                }
            )
        return out

    random_rows = []
    for draws in sorted({_to_int(row.get("draws_per_task")) for row in random_summary}):
        hit = next((row for row in random_summary if row.get("metric") == "aabb_hit_rate" and _to_int(row.get("draws_per_task")) == draws), None)
        dist = next(
            (
                row
                for row in random_summary
                if row.get("metric") == "mean_best_normalized_distance" and _to_int(row.get("draws_per_task")) == draws
            ),
            None,
        )
        random_rows.append(
            {
                "draws": draws,
                "hit": f"{fmt_rate(hit.get('mean'))} +/- {fmt_rate(hit.get('std'))}" if hit else "NA",
                "p10p90": f"{fmt_rate(hit.get('p10'))} to {fmt_rate(hit.get('p90'))}" if hit else "NA",
                "dist": fmt_metric(dist.get("mean")) if dist else "NA",
            }
        )

    support_figures = [
        {"name": "2D object-room heatmap", "link": _open_link(figs.get("heatmap_2d_projection_detection_by_object_room.svg", ""), "open")},
        {"name": "2D/3D agreement scatter", "link": _open_link(figs.get("agreement_scatter_2d_projection_vs_3d_detection.svg", ""), "open")},
        {"name": "2D vs 3D trend by object", "link": _open_link(figs.get("trend_detection_by_object_2d_vs_3d.svg", ""), "open")},
        {"name": "2D vs 3D trend by room", "link": _open_link(figs.get("trend_detection_by_room_2d_vs_3d.svg", ""), "open")},
    ]

    lines = [
        START_MARKER,
        "",
        "## Final318 MatterDoor Results Aggregation",
        "",
        "The master benchmark is the full final318 set: 318 valid GT-nonempty target-object tasks over 126 unique scene crops and 49 Matterport buildings. The primary benchmark slice is the verified UOD/invisible-target subset. In this report, 2D projected detection is treated only as a support consistency check; the main robotics claim is 3D search/localization under invisible-target uncertainty.",
        "",
        "### UOD Definition Audit",
        "",
        f"Primary UOD field and rule: `{uod_audit['definition_rule']}`. This corresponds to invisible-target cases because all selected rows have `observation_refined == 'on_image_outside_crop_occluded'`; `uod_applicable` agrees with the same rule.",
        "",
        _markdown_table(
            [
                {"metric": "Final318 tasks", "value": len(rows3d)},
                {"metric": "UOD invisible-target tasks", "value": uod_audit["uod_task_count"]},
                {"metric": "Unique scene crops", "value": len({str(row.get("image_id")) for row in rows3d})},
                {"metric": "Buildings", "value": len({str(row.get("task_id", "")).split("_", 1)[0] for row in rows3d})},
                {"metric": "Object types", "value": len({str(row.get("object")) for row in rows3d})},
                {"metric": "Room types", "value": len({str(row.get("scene_type")) for row in rows3d})},
                {"metric": "Populated all-task object-room cells", "value": len(object_room_all)},
            ],
            [("metric", "Metric", "left"), ("value", "Value", "right")],
        ),
        "",
        "These are the UOD-style metrics already included in the current aggregation: "
        + ", ".join(f"`{m}`" for m in uod_audit["uod_style_metrics_present"])
        + ". Sparse 3D UOD metrics are present; 2D UOD projection quantities exist only as support checks and are not headline benchmark metrics.",
        "",
        "### Consolidation Policy",
        "",
        "Use three distinct quantities and keep them in this order: (1) the Matterport empirical room-object prior from `metrics/MP_room_label_semantics_GT_canonical.csv` and the final318 task statistics define the dataset context; (2) VLM calls define the deployable semantic gate; (3) 3D generated target-cloud evidence defines the robotics result, with 2D projection only as a consistency check.",
        "",
        "Baseline consolidation: constant all-negative/all-positive controls are audit material, not headline methods. The meaningful non-oracle spatial baseline is a uniform heatmap over each task's final search volume, reported through the same GT AABB hit criterion used by the seeded random sweep. The GT oracle is a discrete ceiling for semantic, 2D, and 3D quantities because it uses Matterport labels and target geometry directly.",
        "",
        "### Main Headline Metrics",
        "",
        _markdown_table(
            [
                {"metric": "3D target detection, all final318", "value": fmt_rate(all_method.get("detection_hit_rate"))},
                {"metric": "GT search containment, all final318", "value": fmt_rate(all_method.get("gt_containment"))},
                {"metric": "Outside-search hallucination, all final318", "value": fmt_rate(all_method.get("outside_hallucination"))},
                {"metric": "Energy score, all final318", "value": fmt_metric(all_method.get("energy_score")) + " m"},
                {"metric": "UOD 3D TP rate", "value": fmt_rate(uod_method.get("uod_3d_tp"))},
                {"metric": "UOD 3D target detection", "value": fmt_rate(uod_method.get("detection_hit_rate"))},
                {"metric": "Uniform heatmap stress, 100 samples/task", "value": f"{fmt_rate(random_x100.get('mean'))} +/- {fmt_rate(random_x100.get('std'))}"},
                {"metric": "VLM exact recall", "value": fmt_rate(vlm_summary.get("overall", {}).get("tpr_recall"))},
                {"metric": "VLM plausibility-adjusted precision", "value": fmt_rate(vlm_summary.get("plausibility_adjusted_overall", {}).get("plausible_precision"))},
            ],
            [("metric", "Metric", "left"), ("value", "Value", "right")],
        ),
        "",
        "## Primary UOD Benchmark: Invisible-Target Cases",
        "",
        "This section reports only UOD cases where the target object is not visible in the conditioning crop/observation.",
        "",
        _markdown_table(
            [
                {"metric": "UOD tasks", "value": len(uod_rows)},
                {"metric": "Rooms represented", "value": len({str(row.get("scene_type")) for row in uod_rows})},
                {"metric": "Object types represented", "value": len({str(row.get("object")) for row in uod_rows})},
                {"metric": "Populated UOD object-room cells", "value": len(object_room_uod)},
            ],
            [("metric", "Metric", "left"), ("value", "Value", "right")],
        ),
        "",
        _markdown_table(
            agg_display(_paper_aggregate_rows(aggregate_outputs["aggregate_uod_tasks"])),
            [
                ("method", "Method / baseline", "left"),
                ("task_count", "task_count", "right"),
                ("det", "3D detection / hit rate", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy score", "right"),
                ("chamfer", "chamfer distance", "right"),
                ("loc", "localization signal / AABB hit", "right"),
                ("uod", "UOD 3D TP", "right"),
                ("notes", "notes", "left"),
            ],
        ),
        "",
        _figure_link(
            figs.get("uod_aggregate_baseline_comparison.svg", ""),
            "UOD aggregate baseline comparison",
            "Invisible-target cases are compared against the uniform spatial heatmap baseline and the GT-oracle ceiling at the same UOD scope; constant controls are audit-only.",
        ),
        "",
        "## Aggregate Metrics: All Final318 Tasks",
        "",
        _markdown_table(
            agg_display(_paper_aggregate_rows(aggregate_outputs["aggregate_all_tasks"])),
            [
                ("method", "Method / baseline", "left"),
                ("task_count", "task_count", "right"),
                ("det", "3D detection / hit rate", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy score", "right"),
                ("chamfer", "chamfer distance", "right"),
                ("loc", "localization signal / AABB hit", "right"),
                ("uod", "UOD 3D TP if applicable", "right"),
                ("notes", "notes", "left"),
            ],
        ),
        "",
        "## Aggregate Metrics: UOD Invisible-Target Tasks",
        "",
        _markdown_table(
            agg_display(_paper_aggregate_rows(aggregate_outputs["aggregate_uod_tasks"])),
            [
                ("method", "Method / baseline", "left"),
                ("task_count", "task_count", "right"),
                ("det", "3D detection / hit rate", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy score", "right"),
                ("chamfer", "chamfer distance", "right"),
                ("loc", "localization signal / AABB hit", "right"),
                ("uod", "UOD 3D TP", "right"),
                ("notes", "notes", "left"),
            ],
        ),
        "",
        "## UOD Metrics by Room",
        "",
        _markdown_table(
            group_display(aggregate_outputs["aggregate_by_room_uod"], "scene_type"),
            [
                ("scene_type", "room", "left"),
                ("n", "n_tasks", "right"),
                ("uod_n", "n_uod_tasks", "right"),
                ("det", "3D detection", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy", "right"),
                ("chamfer", "chamfer", "right"),
                ("uod_dnn", "UOD DNN", "right"),
                ("uniform", "uniform AABB hit", "right"),
                ("oracle", "GT oracle", "right"),
            ],
        ),
        "",
        _figure_link(figs.get("uod_metric_by_room.svg", ""), "UOD metric by room", "UOD detection is shown by room next to the uniform spatial AABB baseline."),
        "",
        "## All-Task Metrics by Room",
        "",
        _markdown_table(
            group_display(aggregate_outputs["aggregate_by_room_all"], "scene_type"),
            [
                ("scene_type", "room", "left"),
                ("n", "n_tasks", "right"),
                ("uod_n", "n_uod_tasks", "right"),
                ("det", "3D detection", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy", "right"),
                ("chamfer", "chamfer", "right"),
                ("uod_dnn", "UOD DNN", "right"),
                ("uniform", "uniform AABB hit", "right"),
                ("oracle", "GT oracle", "right"),
            ],
        ),
        "",
        "## UOD Metrics by Object",
        "",
        _markdown_table(
            group_display(aggregate_outputs["aggregate_by_object_uod"], "object"),
            [
                ("object", "object", "left"),
                ("n", "n_tasks", "right"),
                ("uod_n", "n_uod_tasks", "right"),
                ("det", "3D detection", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy", "right"),
                ("chamfer", "chamfer", "right"),
                ("uod_dnn", "UOD DNN", "right"),
                ("uniform", "uniform AABB hit", "right"),
                ("oracle", "GT oracle", "right"),
            ],
        ),
        "",
        _figure_link(figs.get("uod_metric_by_object.svg", ""), "UOD metric by object", "UOD detection is shown by object next to the uniform spatial AABB baseline."),
        "",
        "## All-Task Metrics by Object",
        "",
        _markdown_table(
            group_display(aggregate_outputs["aggregate_by_object_all"], "object"),
            [
                ("object", "object", "left"),
                ("n", "n_tasks", "right"),
                ("uod_n", "n_uod_tasks", "right"),
                ("det", "3D detection", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy", "right"),
                ("chamfer", "chamfer", "right"),
                ("uod_dnn", "UOD DNN", "right"),
                ("uniform", "uniform AABB hit", "right"),
                ("oracle", "GT oracle", "right"),
            ],
        ),
        "",
        "## UOD Populated Object-Room Metrics",
        "",
        "Cells with fewer than 5 tasks are marked `low_support` and should not be overinterpreted.",
        "",
        _markdown_table(
            object_room_display(object_room_uod),
            [
                ("object", "object", "left"),
                ("room", "room", "left"),
                ("n", "n_tasks", "right"),
                ("uod_n", "n_uod_tasks", "right"),
                ("det", "3D detection", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy", "right"),
                ("chamfer", "chamfer", "right"),
                ("uod_dnn", "UOD DNN", "right"),
                ("uniform", "uniform AABB hit", "right"),
                ("support", "support_flag", "left"),
            ],
        ),
        "",
        _figure_link(figs.get("heatmap_uod_3d_detection_by_object_room.svg", ""), "UOD object-room heatmap", "Only invisible-target cells are shown; sparse cells are descriptive support, not broad claims."),
        "",
        "## All Populated Object-Room Metrics",
        "",
        _markdown_table(
            object_room_display(object_room_all),
            [
                ("object", "object", "left"),
                ("room", "room", "left"),
                ("n", "n_tasks", "right"),
                ("uod_n", "n_uod_tasks", "right"),
                ("det", "3D detection", "right"),
                ("contain", "GT containment", "right"),
                ("outside", "outside hallucination", "right"),
                ("energy", "energy", "right"),
                ("chamfer", "chamfer", "right"),
                ("uod_dnn", "UOD DNN", "right"),
                ("uniform", "uniform AABB hit", "right"),
                ("support", "support_flag", "left"),
            ],
        ),
        "",
        _figure_link(figs.get("heatmap_3d_detection_by_object_room.svg", ""), "All-task 3D object-room heatmap", "The populated final318 cells provide the master object-room benchmark map."),
        "",
        "## Uniform Spatial Heatmap Baseline",
        "",
        "The old random-object-placement control is interpreted here as a Monte Carlo estimate of a uniform spatial heatmap over each task's final 3D search volume. The main stress value is the 100-sample/task GT AABB hit rate; p10..p90 are across seeds.",
        "",
        _markdown_table(
            random_rows,
            [
                ("draws", "Draws/task", "right"),
                ("hit", "AABB hit mean +/- std", "right"),
                ("p10p90", "Seed p10..p90", "right"),
                ("dist", "Mean best normalized distance", "right"),
            ],
        ),
        "",
        _figure_link(figs.get("baseline_random_sweep.svg", ""), "Uniform heatmap sweep", "Increasing uniform samples per task still rarely lands inside the GT target AABB."),
        "",
        "## Discrete/VLM Gate Support",
        "",
        "**Discrete.** The VLM gate has "
        + f"{int(vlm_summary.get('overall', {}).get('tp', 0))}/{int(vlm_summary.get('overall', {}).get('gt_positive', 0))} exact true positives, "
        + f"exact recall {fmt_rate(vlm_summary.get('overall', {}).get('tpr_recall'))}, and plausibility-adjusted precision "
        + f"{fmt_rate(vlm_summary.get('plausibility_adjusted_overall', {}).get('plausible_precision'))}.",
        "",
        "The deployable semantic result should be described as VLM-calls-only. Matterport statistics provide the empirical prior and the non-deployable oracle comparison; they should not be presented as runtime semantic predictions.",
        "",
        _figure_link(figs.get("kl_by_room_nonspatial.svg", ""), "Non-spatial room-object KL", "Room-object VLM score distributions remain closer to GT than a uniform object prior."),
        "",
        "## Appendix / Support: 2D Projection Consistency Checks",
        "",
        "2D projection metrics are retained as audit/support material only. They are projected-cloud consistency checks, not claims about final 2D mask quality.",
        "",
        _markdown_table(support_figures, [("name", "Support figure", "left"), ("link", "Link", "left")]),
        "",
        _figure_link(figs.get("heatmap_2d_projection_detection_by_object_room.svg", ""), "2D object-room heatmap", "Projected target-cloud evidence mirrors the 3D map and is used only as a consistency check."),
        "",
        _figure_link(figs.get("agreement_scatter_2d_projection_vs_3d_detection.svg", ""), "2D/3D agreement scatter", "Task-level projected detection and 3D detection are compared for consistency."),
        "",
        _figure_link(figs.get("trend_detection_by_object_2d_vs_3d.svg", ""), "2D vs 3D trend by object", "Object-level 2D and 3D trends are shown as support, not as headline metrics."),
        "",
        _figure_link(figs.get("trend_detection_by_room_2d_vs_3d.svg", ""), "2D vs 3D trend by room", "Room-level 2D and 3D trends are shown as support, not as headline metrics."),
        "",
        "## Generated Files",
        "",
        _markdown_table(
            [
                {"table": name, "link": _open_link(_rel(out_dir / f"{name}.csv"), "open")}
                for name in (
                    "aggregate_all_tasks",
                    "aggregate_uod_tasks",
                    "aggregate_by_room_all",
                    "aggregate_by_room_uod",
                    "aggregate_by_object_all",
                    "aggregate_by_object_uod",
                    "aggregate_by_object_room_all",
                    "aggregate_by_object_room_uod",
                    "baseline_aggregate_all",
                    "baseline_aggregate_uod",
                )
            ]
            + [
                {"table": "tables/gt_oracle_simple_baselines", "link": _open_link(_rel(out_dir / "tables/gt_oracle_simple_baselines.csv"), "open")},
                {
                    "table": "tables/gt_oracle_simple_baselines_by_group",
                    "link": _open_link(_rel(out_dir / "tables/gt_oracle_simple_baselines_by_group.csv"), "open"),
                },
                {"table": "uod_definition_audit", "link": _open_link(_rel(out_dir / "uod_definition_audit.md"), "open")},
            ],
            [("table", "File", "left"), ("link", "Link", "left")],
        ),
        "",
        END_MARKER,
    ]
    return "\n".join(lines) + "\n"


def _update_results_md(path: Path, block: str) -> None:
    current = path.read_text(encoding="utf-8") if path.exists() else ""
    if START_MARKER in current and END_MARKER in current:
        before = current.split(START_MARKER, 1)[0].rstrip() + "\n\n"
        after = current.split(END_MARKER, 1)[1].lstrip()
        path.write_text(before + block + "\n" + after, encoding="utf-8")
        return
    insert_after = "The final metric bundle was produced"
    idx = current.find(insert_after)
    if idx >= 0:
        next_heading = current.find("\n## Executive Summary", idx)
        if next_heading >= 0:
            before = current[:next_heading].rstrip() + "\n\n"
            after = current[next_heading:].lstrip()
            path.write_text(before + block + "\n" + after, encoding="utf-8")
            return
    path.write_text(block + "\n" + current, encoding="utf-8")


def _canonical_room(room: str) -> str:
    return PAPER_ROOM.get(room, room)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-metrics-3d", type=Path, default=ROOT / "outputs/full_benchmark/metric_tables_gt_nonempty318/task_metrics.csv")
    parser.add_argument("--task-metrics-2d", type=Path, default=ROOT / "outputs/full_benchmark/projection2d_metrics_gt_nonempty318/task_projection2d_metrics.csv")
    parser.add_argument("--vlm-dir", type=Path, default=ROOT / "outputs/full_benchmark/vlm_accuracy_tables_gt_nonempty318")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/final318_aggregation")
    parser.add_argument("--results-md", type=Path, default=ROOT / "results.md")
    parser.add_argument("--random-seeds", default=",".join(str(i) for i in range(20)))
    parser.add_argument("--random-draws", default="1,5,10,25,100")
    args = parser.parse_args()

    out_dir = args.out_dir
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    rows3d = _read_csv(args.task_metrics_3d)
    rows2d = _read_csv(args.task_metrics_2d)
    for row in rows3d + rows2d:
        if "scene_type" in row:
            row["scene_type"] = _canonical_room(str(row["scene_type"]))

    uod_audit = _audit_uod_definition(rows3d, rows2d, out_dir)

    vlm_summary = _read_json(args.vlm_dir / "summary.json")
    vlm_object_rows = _read_csv(args.vlm_dir / "vlm_object_decision_rows.csv")
    vlm_accuracy_object = _read_csv(args.vlm_dir / "vlm_accuracy_by_object.csv")
    vlm_accuracy_room = _read_csv(args.vlm_dir / "vlm_accuracy_by_room.csv")
    vlm_plaus_object = _read_csv(args.vlm_dir / "vlm_plausibility_adjusted_by_object.csv")
    vlm_plaus_room_object = _read_csv(args.vlm_dir / "vlm_plausibility_adjusted_by_room_object.csv")
    kl_rows = _read_csv(args.vlm_dir / "vlm_kl_by_room.csv")
    for row in kl_rows + vlm_accuracy_room + vlm_plaus_room_object:
        if "canonical_room" in row:
            row["canonical_room"] = _canonical_room(str(row["canonical_room"]))

    by_object_3d = _aggregate_3d(rows3d, ("object",))
    by_room_3d = _aggregate_3d(rows3d, ("scene_type",))
    by_observation_3d = _aggregate_3d(rows3d, ("observation",))
    by_object_room_3d = _aggregate_3d(rows3d, ("object", "scene_type"))

    by_object_2d = _aggregate_2d(rows2d, ("object",))
    by_room_2d = _aggregate_2d(rows2d, ("scene_type",))
    by_observation_2d = _aggregate_2d(rows2d, ("observation",))
    by_object_room_2d = _aggregate_2d(rows2d, ("object", "scene_type"))

    merged_rows = _merge_task_rows(rows3d, rows2d)
    metric_summary = []
    metric_summary.extend(_metric_summary_rows(rows3d, THREE_D_METRICS + (THREE_D_SPATIAL_KL_DIAGNOSTIC,), "3D"))
    metric_summary.extend(_metric_summary_rows(rows2d, TWO_D_METRICS, "2D"))
    metric_summary.extend(_metric_summary_rows(vlm_accuracy_object, DISCRETE_RATE_METRICS, "discrete_by_object"))
    metric_summary.extend(_metric_summary_rows(kl_rows, NONSPATIAL_KL_METRICS, "discrete_nonspatial_KL_by_room"))

    seeds = [int(s.strip()) for s in args.random_seeds.split(",") if s.strip()]
    draws = [int(s.strip()) for s in args.random_draws.split(",") if s.strip()]
    _, random_summary = _bbox_hit_random_baseline(rows3d, out_dir, seeds, draws)
    random_group_tables: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
    uod_rows3d = [row for row in rows3d if _is_uod_row(row)]
    for keys in (tuple(), ("scene_type",), ("object",), ("object", "scene_type")):
        random_group_tables[("all", keys)] = _random_aabb_by_group(rows3d, seeds, 100, keys)
        random_group_tables[("uod", keys)] = _random_aabb_by_group(uod_rows3d, seeds, 100, keys)
    baseline_rows = _build_baseline_rows(rows3d, rows2d, vlm_summary, vlm_object_rows, random_summary)

    method_3d_detection = _weighted_rate(rows3d, "n_detected", "n_samples", "detection_rate")
    method_2d_detection = _weighted_rate(rows2d, "n_projected_samples", "n_samples", "projection_detection_rate")
    uod_applicable = sum(1 for row in rows3d if _to_bool(row.get("uod_applicable")))
    global_rows = [
        {"setting": "discrete", "metric": "exact recall", "value": vlm_summary["overall"]["tpr_recall"], "n": vlm_summary["overall"]["n"], "missing": 0, "pct": True, "digits": 2},
        {"setting": "discrete", "metric": "strict exact precision", "value": vlm_summary["overall"]["precision"], "n": vlm_summary["overall"]["n"], "missing": 0, "pct": True, "digits": 2},
        {"setting": "discrete", "metric": "plausibility-adjusted precision", "value": vlm_summary["plausibility_adjusted_overall"]["plausible_precision"], "n": vlm_summary["plausibility_adjusted_overall"]["n"], "missing": 0, "pct": True, "digits": 2},
        {"setting": "discrete", "metric": "mean non-spatial KL GT->VLM", "value": _mean([_finite_float(row.get("kl_gt_to_vlm_score_bits")) for row in kl_rows if _finite_float(row.get("kl_gt_to_vlm_score_bits")) is not None]), "n": len(kl_rows), "missing": 0, "pct": False, "digits": 3},
        {"setting": "2D", "metric": "projected detection rate", "value": method_2d_detection, "n": len(rows2d), "missing": 0, "pct": True, "digits": 2},
        {"setting": "3D", "metric": "target detection rate", "value": method_3d_detection, "n": len(rows3d), "missing": 0, "pct": True, "digits": 2},
        {"setting": "3D", "metric": "energy score", "value": _mean_key(rows3d, "energy_score_m"), "n": len(rows3d), "missing": sum(1 for row in rows3d if _finite_float(row.get("energy_score_m")) is None), "pct": False, "digits": 3},
        {"setting": "3D", "metric": "GT search containment", "value": _mean_key(rows3d, "gt_search_containment_fraction"), "n": len(rows3d), "missing": sum(1 for row in rows3d if _finite_float(row.get("gt_search_containment_fraction")) is None), "pct": True, "digits": 2},
        {"setting": "3D", "metric": "outside-search hallucination", "value": _mean_key(rows3d, "outside_search_hallucination_fraction"), "n": len(rows3d), "missing": sum(1 for row in rows3d if _finite_float(row.get("outside_search_hallucination_fraction")) is None), "pct": True, "digits": 2},
        {"setting": "3D", "metric": "UOD 3D TP rate", "value": _rate(sum(1 for row in rows3d if str(row.get("uod_failure")) == "TP"), uod_applicable), "n": uod_applicable, "missing": 0, "pct": True, "digits": 2},
    ]

    _write_csv(out_dir / "tables" / "merged_task_metrics_2d_3d.csv", merged_rows)
    _write_csv(out_dir / "tables" / "metric_missingness.csv", metric_summary)
    _write_csv(out_dir / "tables" / "global_key_metrics.csv", global_rows)
    _write_csv(out_dir / "tables" / "summary_by_object_3d.csv", by_object_3d)
    _write_csv(out_dir / "tables" / "summary_by_room_3d.csv", by_room_3d)
    _write_csv(out_dir / "tables" / "summary_by_observation_3d.csv", by_observation_3d)
    _write_csv(out_dir / "tables" / "summary_by_object_room_3d.csv", by_object_room_3d)
    _write_csv(out_dir / "tables" / "summary_by_object_2d.csv", by_object_2d)
    _write_csv(out_dir / "tables" / "summary_by_room_2d.csv", by_room_2d)
    _write_csv(out_dir / "tables" / "summary_by_observation_2d.csv", by_observation_2d)
    _write_csv(out_dir / "tables" / "summary_by_object_room_2d.csv", by_object_room_2d)
    _write_csv(out_dir / "tables" / "discrete_accuracy_by_object.csv", vlm_accuracy_object)
    _write_csv(out_dir / "tables" / "discrete_accuracy_by_room.csv", vlm_accuracy_room)
    _write_csv(out_dir / "tables" / "discrete_plausibility_by_object.csv", vlm_plaus_object)
    _write_csv(out_dir / "tables" / "discrete_plausibility_by_room_object.csv", vlm_plaus_room_object)
    _write_csv(out_dir / "tables" / "discrete_kl_by_room_nonspatial.csv", kl_rows)
    _write_csv(out_dir / "tables" / "baseline_comparisons.csv", baseline_rows)
    aggregate_outputs = _write_required_aggregate_tables(out_dir, rows3d, random_group_tables)
    gt_oracle_simple_outputs = _write_gt_oracle_simple_baselines(out_dir, aggregate_outputs)

    figure_manifest = _generate_figures(
        out_dir,
        rows3d,
        rows2d,
        by_object_3d,
        by_object_2d,
        by_room_3d,
        by_room_2d,
        by_observation_3d,
        by_observation_2d,
        kl_rows,
        random_summary,
        baseline_rows,
    )
    figure_manifest = _generate_primary_uod_figures(out_dir, aggregate_outputs, figure_manifest)
    _validate_final318(rows3d, rows2d, aggregate_outputs, uod_audit)

    report_block = _build_report_block(
        out_dir,
        rows3d,
        rows2d,
        vlm_summary,
        kl_rows,
        global_rows,
        by_object_3d,
        by_object_2d,
        by_room_3d,
        by_room_2d,
        by_observation_3d,
        by_observation_2d,
        baseline_rows,
        random_summary,
        figure_manifest,
        merged_rows,
        aggregate_outputs,
        uod_audit,
    )
    _update_results_md(args.results_md, report_block)
    _write_json(
        out_dir / "reproducibility_metadata.json",
        {
            "generated_at": _now(),
            "script": _rel(Path(__file__)),
            "inputs": {
                "task_metrics_3d": _rel(args.task_metrics_3d),
                "task_metrics_2d": _rel(args.task_metrics_2d),
                "vlm_dir": _rel(args.vlm_dir),
            },
            "outputs": {
                "out_dir": _rel(out_dir),
                "results_md": _rel(args.results_md),
                "gt_oracle_simple_baselines": {
                    name: _rel(out_dir / "tables" / f"{name}.csv") for name in gt_oracle_simple_outputs
                },
            },
            "random_baseline": {
                "seeds": seeds,
                "draws_per_task": draws,
            },
            "kl_policy": "Use non-spatial VLM KL from vlm_kl_by_room.csv. Do not mix 3D spatial_kl_bits into the KL comparison.",
            "uod_definition": {
                "field": uod_audit["definition_field"],
                "rule": uod_audit["definition_rule"],
                "means_invisible_target": uod_audit["means_invisible_target"],
                "uod_task_count": uod_audit["uod_task_count"],
            },
        },
    )

    all_method = _method_row(aggregate_outputs["aggregate_all_tasks"])
    uod_method = _method_row(aggregate_outputs["aggregate_uod_tasks"])
    worst_objects = sorted(
        aggregate_outputs["aggregate_by_object_uod"],
        key=lambda row: _finite_float(row.get("3d_detection_hit_rate")) if _finite_float(row.get("3d_detection_hit_rate")) is not None else 999,
    )[:3]
    worst_rooms = sorted(
        aggregate_outputs["aggregate_by_room_uod"],
        key=lambda row: _finite_float(row.get("3d_detection_hit_rate")) if _finite_float(row.get("3d_detection_hit_rate")) is not None else 999,
    )[:3]
    supported_cells = [row for row in aggregate_outputs["aggregate_by_object_room_uod"] if row.get("support_flag") == "ok"]
    worst_cells = sorted(
        supported_cells,
        key=lambda row: _finite_float(row.get("3d_detection_hit_rate")) if _finite_float(row.get("3d_detection_hit_rate")) is not None else 999,
    )[:3]
    generated_files = [
        "results/final318_aggregation/aggregate_all_tasks.csv",
        "results/final318_aggregation/aggregate_uod_tasks.csv",
        "results/final318_aggregation/aggregate_by_room_all.csv",
        "results/final318_aggregation/aggregate_by_room_uod.csv",
        "results/final318_aggregation/aggregate_by_object_all.csv",
        "results/final318_aggregation/aggregate_by_object_uod.csv",
        "results/final318_aggregation/aggregate_by_object_room_all.csv",
        "results/final318_aggregation/aggregate_by_object_room_uod.csv",
        "results/final318_aggregation/baseline_aggregate_all.csv",
        "results/final318_aggregation/baseline_aggregate_uod.csv",
        "results/final318_aggregation/tables/gt_oracle_simple_baselines.csv",
        "results/final318_aggregation/tables/gt_oracle_simple_baselines_by_group.csv",
        "results/final318_aggregation/uod_definition_audit.md",
        _rel(args.results_md),
    ]
    print("UOD definition field and rule:", uod_audit["definition_rule"])
    print("Final task count:", len(rows3d))
    print("UOD task count:", uod_audit["uod_task_count"])
    print("Whether UOD means invisible target:", uod_audit["means_invisible_target"])
    print(
        "Global all-task metrics for ours:",
        {
            "3d_detection": all_method.get("detection_hit_rate"),
            "gt_containment": all_method.get("gt_containment"),
            "outside_hallucination": all_method.get("outside_hallucination"),
            "energy": all_method.get("energy_score"),
        },
    )
    print(
        "Global UOD metrics for ours:",
        {
            "3d_detection": uod_method.get("detection_hit_rate"),
            "gt_containment": uod_method.get("gt_containment"),
            "outside_hallucination": uod_method.get("outside_hallucination"),
            "energy": uod_method.get("energy_score"),
            "uod_3d_tp": uod_method.get("uod_3d_tp"),
        },
    )
    print("Worst 3 object types on UOD metrics:", [(row.get("object"), row.get("3d_detection_hit_rate")) for row in worst_objects])
    print("Worst 3 room types on UOD metrics:", [(row.get("scene_type"), row.get("3d_detection_hit_rate")) for row in worst_rooms])
    print(
        "Worst supported UOD object-room cells:",
        [(row.get("object"), row.get("scene_type"), row.get("3d_detection_hit_rate")) for row in worst_cells],
    )
    print("Generated/updated files:", generated_files)


if __name__ == "__main__":
    _main()
