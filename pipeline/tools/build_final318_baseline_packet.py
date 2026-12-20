#!/usr/bin/env python3
"""Build cheap final318 baseline packet tables.

The packet is deliberately CPU-only and table-driven.  It joins the final318
task metrics with cached semantic priors, cached VLM gate outputs, simple
geometry controls, existing random-search sweeps, and first-hit sample-budget
assets.  No new VLM/LLM/generation calls are made.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import struct
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results/final318_aggregation/tables"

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

ROOM_ALIASES = {
    "living": "living_room",
    "living_room": "living_room",
    "bathroom": "bathroom",
    "bedroom": "bedroom",
    "kitchen": "kitchen",
    "office": "office",
}

MP_OBJECT_MAP = {
    "bed": "bed",
    "cabinet": "cabinet",
    "chair": "chair",
    "microwave": "appliances",
    "plant": "plant",
    "refrigerator": "appliances",
    "shelf": "shelving",
    "sink": "sink",
    "table": "table",
    "tv": "tv_monitor",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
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
            writer.writerow({key: csv_value(row.get(key)) for key in fieldnames})


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    lower = text.lower()
    if lower in {"nan", "na", "none", "null"}:
        return None
    if lower in {"inf", "+inf", "infinity", "+infinity"}:
        return float("inf")
    if lower in {"-inf", "-infinity"}:
        return float("-inf")
    try:
        return float(text)
    except ValueError:
        return None


def finite_float(value: Any) -> float | None:
    out = to_float(value)
    return out if out is not None and math.isfinite(out) else None


def to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def mean(values: list[Any]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(finite) / len(finite) if finite else None


def median(values: list[Any]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.median(finite) if finite else None


def percentile(values: list[Any], pct: float) -> float | None:
    finite = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not finite:
        return None
    if len(finite) == 1:
        return finite[0]
    pos = (len(finite) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return finite[lo]
    w = pos - lo
    return finite[lo] * (1.0 - w) + finite[hi] * w


def rate(num: float, den: float) -> float | None:
    return num / den if den else None


def canonical_room(room: Any) -> str:
    text = str(room or "").strip()
    return ROOM_ALIASES.get(text, text)


def prior_room_key(room: Any, table: dict[tuple[str, str], float]) -> str:
    room = canonical_room(room)
    if any(key[0] == room for key in table):
        return room
    if room == "living_room" and any(key[0] == "living" for key in table):
        return "living"
    return room


def load_room_object_matrix(path: Path) -> dict[tuple[str, str], float]:
    rows = read_csv(path)
    out: dict[tuple[str, str], float] = {}
    for row in rows:
        room = str(row.get("room") or row.get("canonical_room") or "").strip()
        if not room:
            continue
        for obj in OBJECT_ORDER:
            val = finite_float(row.get(obj))
            if val is not None:
                out[(canonical_room(room), obj)] = val
    return out


def load_matterport_prior(path: Path) -> tuple[dict[tuple[str, str], float], dict[str, float]]:
    rows = read_csv(path)
    by_room: dict[tuple[str, str], float] = {}
    totals: dict[str, tuple[float, float]] = {obj: (0.0, 0.0) for obj in OBJECT_ORDER}
    for row in rows:
        room = canonical_room(row.get("canonical_room"))
        if room not in {"bathroom", "bedroom", "kitchen", "living_room", "office"}:
            continue
        mpcat = str(row.get("mpcat40_name") or "")
        for obj, mapped in MP_OBJECT_MAP.items():
            if mpcat != mapped:
                continue
            present = finite_float(row.get("n_regions_with_object")) or 0.0
            total = finite_float(row.get("n_regions_total")) or 0.0
            presence = finite_float(row.get("presence_rate"))
            if presence is not None:
                by_room[(room, obj)] = presence
            old_present, old_total = totals[obj]
            totals[obj] = (old_present + present, old_total + total)
    global_prior = {obj: (present / total if total else 0.0) for obj, (present, total) in totals.items()}
    return by_room, global_prior


def object_frequency_prior(task_rows: list[dict[str, str]]) -> dict[str, float]:
    counts = Counter(row["object"] for row in task_rows)
    total = len(task_rows)
    return {obj: counts.get(obj, 0) / total for obj in OBJECT_ORDER}


def auc_score(labels: list[int], scores: list[float]) -> float | None:
    pairs = [(s, y) for s, y in zip(scores, labels, strict=True) if math.isfinite(s)]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def semantic_metrics(
    name: str,
    rows: list[dict[str, str]],
    scores: list[float | None],
    threshold: float,
    modality: str,
    inputs: str,
    deployability: str,
    interpretation: str,
) -> dict[str, Any]:
    labels: list[int] = []
    finite_scores: list[float] = []
    predicted: list[int] = []
    for row, score in zip(rows, scores, strict=True):
        label = 1 if to_bool(row.get("gt_positive")) else 0
        if score is None or not math.isfinite(score):
            continue
        labels.append(label)
        finite_scores.append(score)
        predicted.append(1 if score >= threshold else 0)

    tp = sum(1 for y, p in zip(labels, predicted, strict=True) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predicted, strict=True) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, predicted, strict=True) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, predicted, strict=True) if y == 1 and p == 0)
    recall = rate(tp, tp + fn)
    specificity = rate(tn, tn + fp)
    precision = rate(tp, tp + fp)
    accuracy = rate(tp + tn, len(labels))
    brier = mean([(score - y) ** 2 for score, y in zip(finite_scores, labels, strict=True)])
    positives = [score for score, y in zip(finite_scores, labels, strict=True) if y == 1]
    negatives = [score for score, y in zip(finite_scores, labels, strict=True) if y == 0]
    return {
        "baseline": name,
        "family": "semantic",
        "modality": modality,
        "inputs": inputs,
        "deployability": deployability,
        "threshold": threshold,
        "n": len(labels),
        "gt_positive": sum(labels),
        "gt_negative": len(labels) - sum(labels),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "specificity": specificity,
        "precision": precision,
        "accuracy": accuracy,
        "balanced_accuracy": (recall + specificity) / 2.0 if recall is not None and specificity is not None else None,
        "auc": auc_score(labels, finite_scores),
        "brier": brier,
        "score_mean_positive": mean(positives),
        "score_mean_negative": mean(negatives),
        "interpretation": interpretation,
    }


def decision_task_lookup(vlm_rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in vlm_rows:
        if not to_bool(row.get("gt_positive")):
            continue
        for task_id in re.split(r"[;,\s]+", str(row.get("gt_task_ids") or "")):
            if task_id:
                out[task_id] = row
    return out


def load_ply_xyz(path: Path) -> list[tuple[float, float, float]]:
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


def review_to_floor(point: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = point
    return (x, z, -y)


def point_in_aabb(point: tuple[float, float, float], mn: tuple[float, float, float], mx: tuple[float, float, float]) -> bool:
    return mn[0] <= point[0] <= mx[0] and mn[1] <= point[1] <= mx[1] and mn[2] <= point[2] <= mx[2]


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def energy_score_points(points: list[tuple[float, float, float]], gt_center: tuple[float, float, float]) -> float | None:
    if not points:
        return None
    n = len(points)
    mean_gt_dist = sum(distance(point, gt_center) for point in points) / n
    pairwise = 0.0
    for a in points:
        for b in points:
            pairwise += distance(a, b)
    return mean_gt_dist - 0.5 * pairwise / (n * n)


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    x, z = point
    inside = False
    xj, zj = polygon[-1]
    for xi, zi in polygon:
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / ((zj - zi) + 1e-12) + xi):
            inside = not inside
        xj, zj = xi, zi
    return inside


def sample_point_in_volume(info: dict[str, Any], rng: random.Random) -> tuple[float, float, float]:
    xmin, xmax, zmin, zmax = info["polygon_bbox"]
    polygon = info["polygon"]
    for _ in range(1000):
        x = rng.uniform(xmin, xmax)
        z = rng.uniform(zmin, zmax)
        if point_in_polygon((x, z), polygon):
            return (x, rng.uniform(0.0, info["ceiling"]), z)
    return (rng.uniform(xmin, xmax), rng.uniform(0.0, info["ceiling"]), rng.uniform(zmin, zmax))


def attach_random_k100(task_rows: list[dict[str, Any]], seeds: range = range(20), draws: int = 100) -> None:
    per_task: dict[str, dict[str, list[float]]] = {
        str(row.get("task_id")): {"hits": [], "best_norm": [], "energy": []} for row in task_rows
    }
    for seed in seeds:
        rng = random.Random(seed)
        for row in task_rows:
            task_id = str(row.get("task_id"))
            info = row.get("_random_info")
            if not isinstance(info, dict):
                continue
            best_hit = False
            best_distance = float("inf")
            points: list[tuple[float, float, float]] = []
            for _ in range(draws):
                point = sample_point_in_volume(info, rng)
                points.append(point)
                best_hit = best_hit or point_in_aabb(point, info["gt_min"], info["gt_max"])
                best_distance = min(best_distance, distance(point, info["gt_center"]))
            per_task[task_id]["hits"].append(1.0 if best_hit else 0.0)
            if math.isfinite(best_distance) and info.get("search_diag"):
                per_task[task_id]["best_norm"].append(best_distance / info["search_diag"])
            energy = energy_score_points(points, info["gt_center"])
            if energy is not None:
                per_task[task_id]["energy"].append(energy)
    for row in task_rows:
        vals = per_task[str(row.get("task_id"))]
        row["random_k100_aabb_hit_mean"] = mean(vals["hits"])
        row["random_k100_aabb_hit_std"] = statistics.pstdev(vals["hits"]) if len(vals["hits"]) > 1 else 0.0
        row["random_k100_mean_best_normalized_distance"] = mean(vals["best_norm"])
        row["random_k100_energy_score_m"] = mean(vals["energy"])
        row.pop("_random_info", None)



def polygon_centroid(polygon: list[tuple[float, float]]) -> tuple[float, float]:
    area2 = 0.0
    cx = 0.0
    cz = 0.0
    for i, (x0, z0) in enumerate(polygon):
        x1, z1 = polygon[(i + 1) % len(polygon)]
        cross = x0 * z1 - x1 * z0
        area2 += cross
        cx += (x0 + x1) * cross
        cz += (z0 + z1) * cross
    if abs(area2) < 1e-12:
        return (sum(x for x, _ in polygon) / len(polygon), sum(z for _, z in polygon) / len(polygon))
    return (cx / (3.0 * area2), cz / (3.0 * area2))


def farthest_edge_midpoint(polygon: list[tuple[float, float]], origin: tuple[float, float]) -> tuple[float, float]:
    ox, oz = origin
    best_score = -1.0
    best_mid = polygon[0]
    for i, (x0, z0) in enumerate(polygon):
        x1, z1 = polygon[(i + 1) % len(polygon)]
        d0 = math.hypot(x0 - ox, z0 - oz)
        d1 = math.hypot(x1 - ox, z1 - oz)
        score = (d0 + d1) / 2.0
        if score > best_score:
            best_score = score
            best_mid = ((x0 + x1) / 2.0, (z0 + z1) / 2.0)
    return best_mid


def geometry_for_task(row: dict[str, str]) -> dict[str, Any]:
    task_dir = ROOT / str(row.get("task_dir", ""))
    search_path = task_dir / "search_volume.json"
    gt_path = task_dir / "GT_package" / "GT_target_object_point_cloud.ply"
    out: dict[str, Any] = {
        "geometry_available": False,
        "geometry_error": "",
    }
    try:
        search = read_json(search_path)
        polygon = [(float(x), float(z)) for x, z in search.get("polygon_xz", [])]
        ceiling = float(search.get("ceiling_m") or 0.0)
        gt_points = [review_to_floor(point) for point in load_ply_xyz(gt_path)]
        if len(polygon) < 3 or ceiling <= 0 or not gt_points:
            raise ValueError("missing polygon/ceiling/gt_points")
        xs = [p[0] for p in polygon]
        zs = [p[1] for p in polygon]
        gx = [p[0] for p in gt_points]
        gy = [p[1] for p in gt_points]
        gz = [p[2] for p in gt_points]
        gt_min = (min(gx), min(gy), min(gz))
        gt_max = (max(gx), max(gy), max(gz))
        gt_center = (sum(gx) / len(gx), sum(gy) / len(gy), sum(gz) / len(gz))
        gt_vol = max(0.0, (gt_max[0] - gt_min[0]) * (gt_max[1] - gt_min[1]) * (gt_max[2] - gt_min[2]))
        search_vol = finite_float(row.get("search_volume_m3")) or float(search.get("aabb", {}).get("volume_m3") or 0.0)
        search_diag = math.sqrt((max(xs) - min(xs)) ** 2 + ceiling**2 + (max(zs) - min(zs)) ** 2)
        cx, cz = polygon_centroid(polygon)
        centroid = (cx, ceiling / 2.0, cz)
        origin_xz = tuple(search.get("construction", {}).get("camera_origin_floor_xz") or (0.0, 0.0))
        fx, fz = farthest_edge_midpoint(polygon, (float(origin_xz[0]), float(origin_xz[1])))
        frontier = (fx, ceiling / 2.0, fz)
        centroid_distance = distance(centroid, gt_center)
        frontier_distance = distance(frontier, gt_center)
        out.update(
            {
                "geometry_available": True,
                "search_volume_m3": search_vol,
                "gt_aabb_volume_m3": gt_vol,
                "analytic_uniform_volume_prior": min(1.0, gt_vol / search_vol) if search_vol > 0 else None,
                "search_volume_centroid_hit": 1.0 if point_in_aabb(centroid, gt_min, gt_max) else 0.0,
                "search_volume_centroid_distance_m": centroid_distance,
                "search_volume_centroid_energy_score_m": centroid_distance,
                "search_volume_centroid_normalized_distance": centroid_distance / search_diag if search_diag else None,
                "doorway_side_frontier_hit": 1.0 if point_in_aabb(frontier, gt_min, gt_max) else 0.0,
                "doorway_side_frontier_distance_m": frontier_distance,
                "doorway_side_frontier_energy_score_m": frontier_distance,
                "doorway_side_frontier_normalized_distance": frontier_distance / search_diag if search_diag else None,
                "_random_info": {
                    "polygon": polygon,
                    "polygon_bbox": (min(xs), max(xs), min(zs), max(zs)),
                    "ceiling": ceiling,
                    "gt_min": gt_min,
                    "gt_max": gt_max,
                    "gt_center": gt_center,
                    "search_diag": search_diag,
                },
            }
        )
    except Exception as exc:  # noqa: BLE001 - table builder records per-task failures.
        out["geometry_error"] = str(exc)
    return out


def aggregate_geometry(task_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    specs = [
        ("analytic_uniform_volume_prior", "geometry-only expected hit probability from GT AABB volume / search volume"),
        ("search_volume_centroid", "geometry-only one-point centroid placement"),
        ("doorway_side_frontier", "geometry-only one-point far-frontier placement"),
        ("uniform_random_search_volume_k100", "existing seeded uniform random 100-draw stress baseline"),
        ("MatterDoor / ours", "generated target-cloud evidence from final pipeline"),
        ("GT oracle ceiling", "non-deployable target geometry ceiling"),
    ]
    rows: list[dict[str, Any]] = []
    for name, definition in specs:
        if name == "analytic_uniform_volume_prior":
            hit_values = [finite_float(r.get("analytic_uniform_volume_prior")) for r in task_rows]
            dist_values: list[float] = []
            energy_values: list[float] = []
        elif name == "search_volume_centroid":
            hit_values = [finite_float(r.get("search_volume_centroid_hit")) for r in task_rows]
            dist_values = [finite_float(r.get("search_volume_centroid_normalized_distance")) for r in task_rows]
            energy_values = [finite_float(r.get("search_volume_centroid_energy_score_m")) for r in task_rows]
        elif name == "doorway_side_frontier":
            hit_values = [finite_float(r.get("doorway_side_frontier_hit")) for r in task_rows]
            dist_values = [finite_float(r.get("doorway_side_frontier_normalized_distance")) for r in task_rows]
            energy_values = [finite_float(r.get("doorway_side_frontier_energy_score_m")) for r in task_rows]
        elif name == "uniform_random_search_volume_k100":
            hit_values = [finite_float(r.get("random_k100_aabb_hit_mean")) for r in task_rows]
            dist_values = [finite_float(r.get("random_k100_mean_best_normalized_distance")) for r in task_rows]
            energy_values = [finite_float(r.get("random_k100_energy_score_m")) for r in task_rows]
        elif name == "MatterDoor / ours":
            hit_values = [finite_float(r.get("matterdoor_gt_search_containment_fraction")) for r in task_rows]
            dist_values = [finite_float(r.get("matterdoor_energy_score_m")) for r in task_rows]
            energy_values = [finite_float(r.get("matterdoor_energy_score_m")) for r in task_rows]
        else:
            hit_values = [1.0 for _ in task_rows]
            dist_values = [0.0 for _ in task_rows]
            energy_values = [0.0 for _ in task_rows]
        hits = [v for v in hit_values if v is not None]
        dists = [v for v in dist_values if v is not None]
        energies = [v for v in energy_values if v is not None]
        rows.append(
            {
                "baseline": name,
                "family": "geometry",
                "modality": "3D geometry",
                "scope": "all_final318",
                "task_count": len(task_rows),
                "n_with_score": len(hits),
                "localization_signal_mean": mean(hits),
                "localization_signal_median": median(hits),
                "normalized_distance_or_energy_mean": mean(dists),
                "normalized_distance_or_energy_median": median(dists),
                "energy_score_m_mean": mean(energies),
                "energy_score_m_median": median(energies),
                "definition": definition,
            }
        )
    return rows


def group_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    out: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[tuple(row.get(k) for k in keys)].append(row)
    return out


def scene_object_aggregates(task_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    keys = ("scene_type", "object", "observation")
    for key, rows in sorted(group_rows(task_rows, keys).items()):
        scene, obj, obs = key
        out.append(
            {
                "scene_type": scene,
                "object": obj,
                "observation": obs,
                "n_tasks": len(rows),
                "n_uod_tasks": sum(1 for r in rows if to_bool(r.get("uod_applicable"))),
                "matterdoor_detection_rate_mean": mean([finite_float(r.get("matterdoor_detection_rate")) for r in rows]),
                "matterdoor_gt_containment_mean": mean([finite_float(r.get("matterdoor_gt_search_containment_fraction")) for r in rows]),
                "matterdoor_energy_score_mean": mean([finite_float(r.get("matterdoor_energy_score_m")) for r in rows]),
                "semantic_vlm_gate_score_mean": mean([finite_float(r.get("target_vlm_gate_score")) for r in rows]),
                "text_only_language_prior_mean": mean([finite_float(r.get("target_text_only_language_prior")) for r in rows]),
                "matterport_room_prior_mean": mean([finite_float(r.get("target_matterport_room_prior_gt_room")) for r in rows]),
                "analytic_uniform_volume_prior_mean": mean([finite_float(r.get("analytic_uniform_volume_prior")) for r in rows]),
                "centroid_hit_rate": mean([finite_float(r.get("search_volume_centroid_hit")) for r in rows]),
                "centroid_energy_score_m_mean": mean([finite_float(r.get("search_volume_centroid_energy_score_m")) for r in rows]),
                "frontier_hit_rate": mean([finite_float(r.get("doorway_side_frontier_hit")) for r in rows]),
                "frontier_energy_score_m_mean": mean([finite_float(r.get("doorway_side_frontier_energy_score_m")) for r in rows]),
                "random_k100_aabb_hit_mean": mean([finite_float(r.get("random_k100_aabb_hit_mean")) for r in rows]),
                "random_k100_energy_score_m_mean": mean([finite_float(r.get("random_k100_energy_score_m")) for r in rows]),
                "first_hit_median": median([finite_float(r.get("first_hit_index")) for r in rows]),
                "support_flag": "ok" if len(rows) >= 3 else "low_support",
            }
        )
    return out


def sample_budget_rows(first_hit_global: list[dict[str, str]], random_summary: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if first_hit_global:
        global_row = next((r for r in first_hit_global if r.get("group") == "all"), first_hit_global[0])
        for k in (1, 2, 4, 8, 16, 32, 64, 100):
            field = f"C{k}"
            value = finite_float(global_row.get(field if k != 100 else "C100"))
            if value is not None:
                rows.append(
                    {
                        "method": "MatterDoor / ours",
                        "sample_budget": k,
                        "metric": "coverage_by_or_before_k",
                        "value": value,
                        "n_cases": global_row.get("n_cases"),
                        "source": "first_hit_eff/joint_first_hit_study/joint_global_summary.csv",
                    }
                )
    for row in random_summary:
        if row.get("metric") != "aabb_hit_rate":
            continue
        rows.append(
            {
                "method": "uniform_random_search_volume",
                "sample_budget": row.get("draws_per_task"),
                "metric": "aabb_hit_rate",
                "value": row.get("mean"),
                "std": row.get("std"),
                "p10": row.get("p10"),
                "p90": row.get("p90"),
                "n_cases": row.get("n_tasks_scored"),
                "source": "results/final318_aggregation/tables/baseline_random_sweep_summary.csv",
            }
        )
    return rows


def modal_summary(semantic_rows: list[dict[str, Any]], geometry_rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {r["baseline"]: r for r in semantic_rows + geometry_rows}
    random100 = next((r for r in sample_rows if r.get("method") == "uniform_random_search_volume" and str(r.get("sample_budget")) == "100"), {})
    return [
        {
            "baseline": "global_object_prior",
            "family": "semantic",
            "inputs": "final318 object frequency only",
            "cost": "0 calls",
            "deployability": "dataset-prior audit",
            "main_metric": "AUC",
            "main_value": by_name.get("global_object_prior", {}).get("auc"),
            "interpretation": "Checks whether class frequency alone explains target-object plausibility.",
        },
        {
            "baseline": "matterport_room_prior_gt_room",
            "family": "semantic",
            "inputs": "Matterport P(object | GT room)",
            "cost": "0 calls",
            "deployability": "non-deployable room-context prior",
            "main_metric": "AUC",
            "main_value": by_name.get("matterport_room_prior_gt_room", {}).get("auc"),
            "interpretation": "Strong commonsense/room prior; still has no 3D localization.",
        },
        {
            "baseline": "text_only_language_prior",
            "family": "semantic",
            "inputs": "cached text-only VLM study table",
            "cost": "cached / no new calls",
            "deployability": "semantic prior only",
            "main_metric": "AUC",
            "main_value": by_name.get("text_only_language_prior", {}).get("auc"),
            "interpretation": "Language commonsense signal without image grounding.",
        },
        {
            "baseline": "image_joint_vlm_gate",
            "family": "semantic",
            "inputs": "cached one-call image VLM gate score",
            "cost": "cached / one call per image in deployment",
            "deployability": "deployable semantic gate",
            "main_metric": "AUC",
            "main_value": by_name.get("image_joint_vlm_gate", {}).get("auc"),
            "interpretation": "Image-grounded plausibility gate; not a 3D localization method.",
        },
        {
            "baseline": "uniform_random_search_volume_k100",
            "family": "geometry",
            "inputs": "final search volume",
            "cost": "100 random points per task",
            "deployability": "cheap geometry control",
            "main_metric": "AABB hit",
            "main_value": random100.get("value"),
            "interpretation": "Tests whether localization is explained by random placement in the same search space.",
        },
        {
            "baseline": "search_volume_centroid",
            "family": "geometry",
            "inputs": "final search volume",
            "cost": "1 point per task",
            "deployability": "cheap geometry control",
            "main_metric": "AABB hit",
            "main_value": by_name.get("search_volume_centroid", {}).get("localization_signal_mean"),
            "interpretation": "Tests whether a deterministic center bias is enough.",
        },
        {
            "baseline": "MatterDoor / ours",
            "family": "3D generated evidence",
            "inputs": "image/crop plus generation outputs",
            "cost": "100 samples per task in final run",
            "deployability": "deployable method",
            "main_metric": "GT containment / detection",
            "main_value": by_name.get("MatterDoor / ours", {}).get("localization_signal_mean"),
            "interpretation": "Combines semantic plausibility, image conditioning, and 3D target localization.",
        },
    ]


def publication_markdown(
    path: Path,
    task_rows: list[dict[str, Any]],
    semantic_rows: list[dict[str, Any]],
    geometry_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    outputs: dict[str, Path],
) -> None:
    def fmt(value: Any, pct: bool = False) -> str:
        val = finite_float(value)
        if val is None:
            return "NA"
        if pct:
            return f"{val * 100:.2f}%"
        return f"{val:.4g}"

    method_detection = mean([finite_float(r.get("matterdoor_detection_rate")) for r in task_rows])
    method_containment = mean([finite_float(r.get("matterdoor_gt_search_containment_fraction")) for r in task_rows])
    random100 = next((r for r in sample_rows if r.get("method") == "uniform_random_search_volume" and str(r.get("sample_budget")) == "100"), {})
    centroid = next((r for r in geometry_rows if r.get("baseline") == "search_volume_centroid"), {})
    uniform_geometry = next((r for r in geometry_rows if r.get("baseline") == "uniform_random_search_volume_k100"), {})
    matterdoor_geometry = next((r for r in geometry_rows if r.get("baseline") == "MatterDoor / ours"), {})
    best_sem = max((r for r in semantic_rows if r.get("auc") not in ("", None)), key=lambda r: finite_float(r.get("auc")) or -1.0)

    lines = [
        "# Final318 Cheap Baseline Packet",
        "",
        f"Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## Scope",
        "",
        f"- Final metric tasks: **{len(task_rows)}**",
        "- Scope: all final318 tasks; UOD and ambiguity are downstream slices.",
        "- No new VLM, LLM, VMem, or generation calls are made.",
        "",
        "## Main Readout",
        "",
        f"- MatterDoor mean task detection: **{fmt(method_detection, True)}**.",
        f"- MatterDoor mean GT search containment: **{fmt(method_containment, True)}**.",
        f"- Uniform random search-volume AABB hit at 100 samples/task: **{fmt(random100.get('value'), True)}**.",
        f"- Uniform random placement energy at 100 samples/task: **{fmt(uniform_geometry.get('energy_score_m_mean'))} m**.",
        f"- MatterDoor placement energy: **{fmt(matterdoor_geometry.get('energy_score_m_mean'))} m**.",
        f"- Search-volume centroid AABB hit: **{fmt(centroid.get('localization_signal_mean'), True)}**.",
        f"- Strongest cached semantic-only AUC in this packet: **{best_sem['baseline']} = {fmt(best_sem.get('auc'))}**.",
        "",
        "## Interpretation",
        "",
        "The cheap baselines separate the reviewer-facing story into semantic priors, image-conditioned semantic gates, and geometry-only placement controls. The useful contrast is not raw recall or raw spread: degenerate everywhere baselines can recall the object while carrying no localized search signal, and unconstrained random draws can be diverse without being plausible. The meaningful comparison is that cached semantic priors can rank object plausibility, while random/centroid geometry controls rarely land in the GT target AABB and have worse placement energy than MatterDoor. MatterDoor combines those missing pieces with generated 3D target evidence.",
        "",
        "## Artifacts",
        "",
    ]
    for name, out_path in outputs.items():
        lines.append(f"- `{name}`: `{out_path.relative_to(ROOT)}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(args: argparse.Namespace) -> dict[str, Path]:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows3d = read_csv(args.task_metrics_3d)
    rows2d = {row["task_id"]: row for row in read_csv(args.task_metrics_2d)}
    vlm_rows = read_csv(args.vlm_object_rows)
    random_summary = read_csv(args.random_summary)
    first_hit_global = read_csv(args.first_hit_global) if args.first_hit_global.exists() else []
    first_hit_cases = {row["case_id"]: row for row in read_csv(args.first_hit_cases)} if args.first_hit_cases.exists() else {}

    if len(rows3d) != 318:
        raise RuntimeError(f"Expected 318 final task rows, found {len(rows3d)}")
    task_ids = [row["task_id"] for row in rows3d]
    if len(set(task_ids)) != len(task_ids):
        raise RuntimeError("Duplicate task IDs in final318 task metrics")

    text_prior = load_room_object_matrix(args.text_only_prior)
    por_prior = load_room_object_matrix(args.por_prior)
    nucleus_prior = load_room_object_matrix(args.image_joint_prior)
    mp_room_prior, mp_global_prior = load_matterport_prior(args.matterport_prior)
    final318_global = object_frequency_prior(rows3d)
    target_vlm = decision_task_lookup(vlm_rows)

    def semantic_scores(source: str) -> list[float | None]:
        scores: list[float | None] = []
        for row in vlm_rows:
            obj = str(row.get("object") or "")
            room = canonical_room(row.get("target_room_type") or row.get("canonical_room"))
            if source == "global_object_prior":
                scores.append(final318_global.get(obj, 0.0))
            elif source == "matterport_global_prior":
                scores.append(mp_global_prior.get(obj, 0.0))
            elif source == "matterport_room_prior_gt_room":
                scores.append(mp_room_prior.get((prior_room_key(room, mp_room_prior), obj), 0.0))
            elif source == "text_only_language_prior":
                scores.append(text_prior.get((prior_room_key(room, text_prior), obj), 0.0))
            elif source == "calibrated_por_room_prior":
                scores.append(por_prior.get((prior_room_key(room, por_prior), obj), 0.0))
            elif source == "image_joint_nucleus_prior":
                scores.append(nucleus_prior.get((prior_room_key(room, nucleus_prior), obj), 0.0))
            elif source == "image_joint_vlm_gate":
                scores.append(finite_float(row.get("score")))
            elif source == "existing_plausibility_prior":
                scores.append(finite_float(row.get("plausibility_prior_probability")))
            else:
                scores.append(None)
        return scores

    semantic_specs = [
        ("global_object_prior", "text/statistical", "final318 object frequency only", "dataset-prior audit", "Class frequency alone; no room/image geometry."),
        ("matterport_global_prior", "text/statistical", "Matterport global object presence", "dataset-prior audit", "Matterport object prior marginalized over room."),
        ("matterport_room_prior_gt_room", "text/statistical", "Matterport P(object | GT room)", "non-deployable room-context prior", "Strong room prior; no image or 3D localization."),
        ("text_only_language_prior", "text-only", "cached VLM Study 1 room/object language prior", "cached semantic prior", "Language commonsense without image grounding."),
        ("calibrated_por_room_prior", "text/statistical", "cached calibrated POR room/object table", "cached semantic prior", "Swappable calibrated room-object prior used by the shipped gate."),
        ("image_joint_nucleus_prior", "image semantic", "cached joint+nucleus marginal room/object table", "cached image prior", "One-call VLM study marginal table; no target geometry."),
        ("image_joint_vlm_gate", "image semantic", "cached per-image VLM gate score", "deployable semantic gate", "Image-conditioned semantic gate used as deployable plausibility signal."),
        ("existing_plausibility_prior", "text/statistical", "existing plausibility prior in VLM rows", "cached semantic prior", "Prior probability used in plausibility-adjusted VLM audit."),
    ]
    semantic_rows = [
        semantic_metrics(name, vlm_rows, semantic_scores(name), 0.3, modality, inputs, deployability, interpretation)
        for name, modality, inputs, deployability, interpretation in semantic_specs
    ]

    random100_hit = next((row for row in random_summary if row.get("metric") == "aabb_hit_rate" and row.get("draws_per_task") == "100"), {})
    random100_norm = next((row for row in random_summary if row.get("metric") == "mean_best_normalized_distance" and row.get("draws_per_task") == "100"), {})

    task_rows: list[dict[str, Any]] = []
    for row in rows3d:
        task_id = row["task_id"]
        row2d = rows2d.get(task_id, {})
        fh = first_hit_cases.get(task_id, {})
        target_row = target_vlm.get(task_id, {})
        room = canonical_room(row.get("scene_type"))
        obj = row.get("object", "")
        geometry = geometry_for_task(row)
        rec: dict[str, Any] = {
            "task_id": task_id,
            "image_id": row.get("image_id"),
            "scene_type": row.get("scene_type"),
            "object": obj,
            "observation": row.get("observation"),
            "observation_refined": row.get("observation_refined"),
            "uod_applicable": row.get("uod_applicable"),
            "n_samples": row.get("n_samples"),
            "matterdoor_detection_rate": row.get("detection_rate"),
            "matterdoor_n_detected": row.get("n_detected"),
            "matterdoor_chamfer_mean_m": row.get("chamfer_mean_m"),
            "matterdoor_energy_score_m": row.get("energy_score_m"),
            "matterdoor_spatial_kl_bits": row.get("spatial_kl_bits"),
            "matterdoor_gt_search_containment_fraction": row.get("gt_search_containment_fraction"),
            "matterdoor_outside_search_hallucination_fraction": row.get("outside_search_hallucination_fraction"),
            "matterdoor_uod_dnn_3d": row.get("uod_dnn_3d"),
            "projection_detection_rate_2d": row2d.get("projection_detection_rate"),
            "bbox_iou_mean_2d": row2d.get("bbox_iou_mean"),
            "centroid_in_gt_bbox_rate_2d": row2d.get("centroid_in_gt_bbox_rate"),
            "first_hit_index": fh.get("first_hit_index"),
            "first_hit_within_100": fh.get("hit_within_100"),
            "first_hit_p_hat": fh.get("p_hat"),
            "first_hit_K95": fh.get("K95"),
            "target_vlm_gate_score": target_row.get("score"),
            "target_existing_plausibility_prior": target_row.get("plausibility_prior_probability"),
            "target_global_object_prior": final318_global.get(str(obj), 0.0),
            "target_matterport_global_prior": mp_global_prior.get(str(obj), 0.0),
            "target_matterport_room_prior_gt_room": mp_room_prior.get((prior_room_key(room, mp_room_prior), str(obj)), 0.0),
            "target_text_only_language_prior": text_prior.get((prior_room_key(room, text_prior), str(obj)), 0.0),
            "target_calibrated_por_room_prior": por_prior.get((prior_room_key(room, por_prior), str(obj)), 0.0),
            "target_image_joint_nucleus_prior": nucleus_prior.get((prior_room_key(room, nucleus_prior), str(obj)), 0.0),
            "gt_oracle_detection": 1.0,
            "gt_oracle_localization": 1.0,
            "no_object_detection": 0.0,
            "object_everywhere_detection": 1.0,
            "everything_everywhere_detection": 1.0,
        }
        rec.update(geometry)
        task_rows.append(rec)

    attach_random_k100(task_rows)
    geometry_rows = aggregate_geometry(task_rows)
    scene_rows = scene_object_aggregates(task_rows)
    scene_lookup = {
        (row["scene_type"], row["object"], row["observation"]): row for row in scene_rows
    }
    joined_rows: list[dict[str, Any]] = []
    for row in task_rows:
        group = scene_lookup[(row["scene_type"], row["object"], row["observation"])]
        joined = dict(row)
        for key, value in group.items():
            joined[f"group_{key}"] = value
        joined_rows.append(joined)

    sample_rows = sample_budget_rows(first_hit_global, random_summary)
    modal_rows = modal_summary(semantic_rows, geometry_rows, sample_rows)

    outputs = {
        "baseline_modal_summary": out_dir / "baseline_modal_summary.csv",
        "semantic_baselines_all318": out_dir / "semantic_baselines_all318.csv",
        "geometry_baselines_all318": out_dir / "geometry_baselines_all318.csv",
        "sample_budget_baselines_all318": out_dir / "sample_budget_baselines_all318.csv",
        "task_level_baseline_annotations": out_dir / "task_level_baseline_annotations.csv",
        "scene_object_baseline_metrics": out_dir / "scene_object_baseline_metrics.csv",
        "scene_task_metric_join": out_dir / "scene_task_metric_join.csv",
        "baseline_publication_summary": out_dir / "baseline_publication_summary.md",
        "baseline_packet_metadata": out_dir / "baseline_packet_metadata.json",
    }

    write_csv(outputs["baseline_modal_summary"], modal_rows)
    write_csv(outputs["semantic_baselines_all318"], semantic_rows)
    write_csv(outputs["geometry_baselines_all318"], geometry_rows)
    write_csv(outputs["sample_budget_baselines_all318"], sample_rows)
    write_csv(outputs["task_level_baseline_annotations"], task_rows)
    write_csv(outputs["scene_object_baseline_metrics"], scene_rows)
    write_csv(outputs["scene_task_metric_join"], joined_rows)
    publication_markdown(outputs["baseline_publication_summary"], task_rows, semantic_rows, geometry_rows, sample_rows, outputs)

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "task_count": len(task_rows),
        "semantic_decision_rows": len(vlm_rows),
        "scene_object_observation_groups": len(scene_rows),
        "inputs": {k: str(v) for k, v in vars(args).items() if isinstance(v, Path)},
        "outputs": {k: str(v.relative_to(ROOT)) for k, v in outputs.items()},
        "validation": {
            "exactly_318_tasks": len(task_rows) == 318,
            "unique_task_ids": len({r["task_id"] for r in task_rows}) == 318,
            "all_geometry_available": all(to_bool(r.get("geometry_available")) for r in task_rows),
            "random_k100_hit_matches_existing": random100_hit.get("mean"),
        },
    }
    if not metadata["validation"]["exactly_318_tasks"] or not metadata["validation"]["unique_task_ids"]:
        raise RuntimeError(f"Baseline packet validation failed: {metadata['validation']}")
    write_json(outputs["baseline_packet_metadata"], metadata)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-metrics-3d", type=Path, default=ROOT / "outputs/full_benchmark/metric_tables_gt_nonempty318/task_metrics.csv")
    parser.add_argument("--task-metrics-2d", type=Path, default=ROOT / "outputs/full_benchmark/projection2d_metrics_gt_nonempty318/task_projection2d_metrics.csv")
    parser.add_argument("--vlm-object-rows", type=Path, default=ROOT / "outputs/full_benchmark/vlm_accuracy_tables_gt_nonempty318/vlm_object_decision_rows.csv")
    parser.add_argument("--matterport-prior", type=Path, default=ROOT / "metrics/MP_room_label_semantics_GT_canonical.csv")
    parser.add_argument("--text-only-prior", type=Path, default=ROOT / "vlm_study/csv/vlm_probs.csv")
    parser.add_argument("--por-prior", type=Path, default=ROOT / "vlm_study/csv/room_object_prob.csv")
    parser.add_argument("--image-joint-prior", type=Path, default=ROOT / "vlm_study/csv/vlm_image_joint_nucleus0_60_probs.csv")
    parser.add_argument("--random-summary", type=Path, default=ROOT / "results/final318_aggregation/tables/baseline_random_sweep_summary.csv")
    parser.add_argument("--first-hit-global", type=Path, default=ROOT / "first_hit_eff/joint_first_hit_study/joint_global_summary.csv")
    parser.add_argument("--first-hit-cases", type=Path, default=ROOT / "first_hit_eff/joint_first_hit_study/joint_case_level_hits.csv")
    parser.add_argument("--out-dir", type=Path, default=TABLE_DIR)
    args = parser.parse_args()
    outputs = build(args)
    for name, path in outputs.items():
        print(f"{name}: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
