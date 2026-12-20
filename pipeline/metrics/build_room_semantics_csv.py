#!/usr/bin/env python3
"""Build raw and canonical room-semantics CSVs from benchmark annotations.

This reconstructs the commonsense room-object prior tables from the local
benchmark artifacts instead of relying on a stale checked-in snapshot:

  1. Raw room labels come from `benchmark/data/transforms/*.json`, which keeps
     fine-grained labels like `tv_room`, `familyroom`, and `meetingroom`.
  2. Object membership comes from the full-room house annotations in
     `benchmark/data/houses/*.json`.

The result is a raw `MP_room_label_semantics_GT.csv` plus a canonical
`MP_room_label_semantics_GT_canonical.csv` compatible with `metrics/kl_div.py`
and `src.taxonomy.hypernym_room_prior()`. It also emits a room-group table
`MP_room_group_semantics_GT.csv` so broad groups like `living_space` remain
distinct from fine-grained raw rooms such as `tv_room`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from metrics.kl_div import MPCAT40_LEAVES
from src.taxonomy import (
    MPCAT40_TO_HYPERNYM,
    ROOM_GROUP_TO_CANONICAL,
    ROOMS,
    normalize_raw_room_label,
    normalize_room,
)

DEFAULT_TRANSFORMS = _REPO / "benchmark" / "data" / "transforms"
DEFAULT_HOUSES = _REPO / "benchmark" / "data" / "houses"
DEFAULT_CHAIN_ANNOTATIONS = _REPO / "benchmark" / "data" / "annotations" / "chain_annotations.jsonl"
RAW_OUT = _HERE / "MP_room_label_semantics_GT.csv"
CANONICAL_OUT = _HERE / "MP_room_label_semantics_GT_canonical.csv"
GROUP_OUT = _HERE / "MP_room_group_semantics_GT.csv"

OUT_FIELDS = [
    "room_label",
    "mpcat40_name",
    "hypernym",
    "extended_group",
    "n_regions_total",
    "n_regions_with_object",
    "presence_rate",
    "total_instances",
    "mean_instances_per_region",
    "std_instances_per_region",
]

CANONICAL_OUT_FIELDS = [
    "canonical_room",
    "mpcat40_name",
    "hypernym",
    "extended_group",
    "n_regions_total",
    "n_regions_with_object",
    "presence_rate",
    "total_instances",
    "mean_instances_per_region",
    "std_instances_per_region",
]

GROUP_OUT_FIELDS = [
    "room_group",
    "mpcat40_name",
    "hypernym",
    "extended_group",
    "n_regions_total",
    "n_regions_with_object",
    "presence_rate",
    "total_instances",
    "mean_instances_per_region",
    "std_instances_per_region",
]


# Coarse 9-way grouping used by metrics/kl_div.py at the "extended" level.
LEAF_TO_EXTENDED_GROUP = {
    "appliances": "appliances_media_and_energy",
    "lighting": "appliances_media_and_energy",
    "tv_monitor": "appliances_media_and_energy",
    "clothes": "decor_and_personal_items",
    "mirror": "decor_and_personal_items",
    "picture": "decor_and_personal_items",
    "plant": "decor_and_personal_items",
    "blinds": "openings_and_boundaries",
    "curtain": "openings_and_boundaries",
    "door": "openings_and_boundaries",
    "railing": "openings_and_boundaries",
    "window": "openings_and_boundaries",
    "misc": "residual_or_low_specificity",
    "objects": "residual_or_low_specificity",
    "void": "residual_or_low_specificity",
    "bed": "seating_and_lounging",
    "chair": "seating_and_lounging",
    "cushion": "seating_and_lounging",
    "seating": "seating_and_lounging",
    "sofa": "seating_and_lounging",
    "stool": "seating_and_lounging",
    "fireplace": "specialized_equipment",
    "gym_equipment": "specialized_equipment",
    "cabinet": "support_and_storage",
    "chest_of_drawers": "support_and_storage",
    "counter": "support_and_storage",
    "furniture": "support_and_storage",
    "shelving": "support_and_storage",
    "table": "support_and_storage",
    "beam": "structural_shell",
    "ceiling": "structural_shell",
    "column": "structural_shell",
    "floor": "structural_shell",
    "stairs": "structural_shell",
    "wall": "structural_shell",
    "bathtub": "wet_area_and_sanitation",
    "shower": "wet_area_and_sanitation",
    "sink": "wet_area_and_sanitation",
    "toilet": "wet_area_and_sanitation",
}


def _load_region_room_labels(transforms_dir: Path) -> dict[tuple[str, int], str]:
    """Return unique (building, region_id) -> raw room label from transforms."""
    out: dict[tuple[str, int], str] = {}
    for path in sorted(transforms_dir.glob("*.json")):
        tx = json.loads(path.read_text())
        target_room = tx.get("target_room") or {}
        building_id = tx.get("building_id")
        region_id = target_room.get("id")
        raw_label = normalize_raw_room_label(target_room.get("label"))
        if not building_id or region_id is None or not raw_label:
            continue
        key = (str(building_id), int(region_id))
        prev = out.get(key)
        if prev is not None and prev != raw_label:
            raise ValueError(
                f"Conflicting raw room labels for {key}: {prev!r} vs {raw_label!r}"
            )
        out[key] = raw_label
    return out


def _load_transform_index(
    transforms_dir: Path,
) -> dict[str, tuple[str, int]]:
    """Return image_id -> (building_id, target_region_id)."""
    out: dict[str, tuple[str, int]] = {}
    for path in sorted(transforms_dir.glob("*.json")):
        tx = json.loads(path.read_text())
        target_room = tx.get("target_room") or {}
        building_id = tx.get("building_id")
        region_id = target_room.get("id")
        if not building_id or region_id is None:
            continue
        out[path.stem] = (str(building_id), int(region_id))
    return out


def _load_region_room_groups(
    chain_annotations_path: Path,
    transforms_dir: Path,
) -> dict[tuple[str, int], str]:
    """Return unique (building, region_id) -> room-group label from chains."""
    if not chain_annotations_path.exists():
        return {}
    transform_index = _load_transform_index(transforms_dir)
    out: dict[tuple[str, int], str] = {}
    with chain_annotations_path.open() as f:
        for line in f:
            row = json.loads(line)
            group = normalize_raw_room_label(row.get("gt_room_group"))
            if not group:
                continue
            image_id = row.get("image_id")
            if image_id not in transform_index:
                continue
            key = transform_index[image_id]
            prev = out.get(key)
            if prev is not None and prev != group:
                raise ValueError(
                    f"Conflicting room groups for {key}: {prev!r} vs {group!r}"
                )
            out[key] = group
    return out


def _load_house_objects(houses_dir: Path, building_id: str) -> list[dict]:
    return json.loads((houses_dir / f"{building_id}.json").read_text())["objects"]


def _rows_from_regions(
    region_labels: dict[tuple[str, int], str],
    houses_dir: Path,
    label_field: str,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Build semantics CSV rows from unique labeled regions."""
    house_cache: dict[str, list[dict]] = {}

    def house_objects(building_id: str) -> list[dict]:
        if building_id not in house_cache:
            house_cache[building_id] = _load_house_objects(houses_dir, building_id)
        return house_cache[building_id]

    room_regions: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key, raw_room in region_labels.items():
        room_regions[raw_room].append(key)

    rows: list[dict[str, str]] = []
    room_sizes: dict[str, int] = {}
    for label in sorted(room_regions):
        keys = sorted(set(room_regions[label]))
        room_sizes[label] = len(keys)
        per_leaf_counts = {leaf: [] for leaf in MPCAT40_LEAVES}

        for building_id, region_id in keys:
            counts = Counter(
                obj.get("mpcat40_name")
                for obj in house_objects(building_id)
                if obj.get("region_id") == region_id
            )
            for leaf in MPCAT40_LEAVES:
                per_leaf_counts[leaf].append(int(counts.get(leaf, 0)))

        for leaf in MPCAT40_LEAVES:
            counts = per_leaf_counts[leaf]
            n_total = len(counts)
            n_with = sum(1 for c in counts if c > 0)
            total_inst = sum(counts)
            mean = total_inst / n_total if n_total else 0.0
            ex2 = sum(c * c for c in counts) / n_total if n_total else 0.0
            std = math.sqrt(max(0.0, ex2 - mean * mean))
            rows.append({
                label_field: label,
                "mpcat40_name": leaf,
                "hypernym": MPCAT40_TO_HYPERNYM.get(leaf, ""),
                "extended_group": LEAF_TO_EXTENDED_GROUP.get(leaf, ""),
                "n_regions_total": str(n_total),
                "n_regions_with_object": str(n_with),
                "presence_rate": f"{(n_with / n_total) if n_total else 0.0:.6f}",
                "total_instances": str(total_inst),
                "mean_instances_per_region": f"{mean:.6f}",
                "std_instances_per_region": f"{std:.6f}",
            })
    return rows, room_sizes


def _canonical_rows_from_raw(raw_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Collapse raw-room rows into the canonical 6-room taxonomy."""
    room_size: dict[str, int] = {}
    for row in raw_rows:
        room_size.setdefault(row["room_label"], int(row["n_regions_total"]))

    canonical_size: dict[str, int] = defaultdict(int)
    for raw_room, n in room_size.items():
        canonical_size[normalize_room(raw_room)] += n

    agg: dict[tuple[str, str], dict[str, float | str | int]] = defaultdict(lambda: {
        "hypernym": "",
        "extended_group": "",
        "n_regions_with_object": 0,
        "total_instances": 0,
        "sum_nEx2": 0.0,
    })

    for row in raw_rows:
        raw_room = row["room_label"]
        leaf = row["mpcat40_name"]
        canon = normalize_room(raw_room)
        key = (canon, leaf)
        entry = agg[key]
        if row.get("hypernym"):
            entry["hypernym"] = row["hypernym"]
        if row.get("extended_group"):
            entry["extended_group"] = row["extended_group"]
        n_k = int(row["n_regions_total"])
        mu_k = float(row["mean_instances_per_region"])
        sd_k = float(row["std_instances_per_region"])
        entry["n_regions_with_object"] += int(row["n_regions_with_object"])
        entry["total_instances"] += int(row["total_instances"])
        entry["sum_nEx2"] += n_k * (sd_k * sd_k + mu_k * mu_k)

    out: list[dict[str, str]] = []
    for canon in ROOMS:
        leaves = sorted({leaf for (room, leaf) in agg if room == canon})
        for leaf in leaves:
            entry = agg[(canon, leaf)]
            n_total = canonical_size[canon]
            n_with = int(entry["n_regions_with_object"])
            total_inst = int(entry["total_instances"])
            mean = total_inst / n_total if n_total else 0.0
            pooled_ex2 = float(entry["sum_nEx2"]) / n_total if n_total else 0.0
            std = math.sqrt(max(0.0, pooled_ex2 - mean * mean))
            out.append({
                "canonical_room": canon,
                "mpcat40_name": leaf,
                "hypernym": str(entry["hypernym"]),
                "extended_group": str(entry["extended_group"]),
                "n_regions_total": str(n_total),
                "n_regions_with_object": str(n_with),
                "presence_rate": f"{(n_with / n_total) if n_total else 0.0:.6f}",
                "total_instances": str(total_inst),
                "mean_instances_per_region": f"{mean:.6f}",
                "std_instances_per_region": f"{std:.6f}",
            })
    return out


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transforms-dir", type=Path, default=DEFAULT_TRANSFORMS)
    ap.add_argument("--houses-dir", type=Path, default=DEFAULT_HOUSES)
    ap.add_argument("--chain-annotations", type=Path, default=DEFAULT_CHAIN_ANNOTATIONS)
    ap.add_argument("--raw-out", type=Path, default=RAW_OUT)
    ap.add_argument("--canonical-out", type=Path, default=CANONICAL_OUT)
    ap.add_argument("--group-out", type=Path, default=GROUP_OUT)
    args = ap.parse_args()

    region_labels = _load_region_room_labels(args.transforms_dir)
    raw_rows, room_sizes = _rows_from_regions(region_labels, args.houses_dir, "room_label")
    canonical_rows = _canonical_rows_from_raw(raw_rows)
    group_labels = _load_region_room_groups(args.chain_annotations, args.transforms_dir)
    group_rows, group_sizes = _rows_from_regions(group_labels, args.houses_dir, "room_group")

    _write_csv(args.raw_out, OUT_FIELDS, raw_rows)
    _write_csv(args.canonical_out, CANONICAL_OUT_FIELDS, canonical_rows)
    if group_rows:
        _write_csv(args.group_out, GROUP_OUT_FIELDS, group_rows)

    print(f"Wrote raw room semantics CSV:       {args.raw_out}")
    print(f"Wrote canonical room semantics CSV: {args.canonical_out}")
    if group_rows:
        print(f"Wrote room-group semantics CSV:     {args.group_out}")
    print("\nUnique raw-room regions mined from transforms:")
    for room, n in sorted(room_sizes.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {room:<15} {n}")
    if group_rows:
        print("\nUnique room-group regions mined from chain annotations:")
        for group, n in sorted(group_sizes.items(), key=lambda kv: (-kv[1], kv[0])):
            canon = ROOM_GROUP_TO_CANONICAL.get(group, "?")
            print(f"  {group:<15} {n:>3} -> canonical {canon}")

    # A short commonsense audit for sparse/high-signal rooms.
    audit_rooms = ("tv_room", "familyroom", "lounge", "meetingroom", "bedroom")
    leaf_lookup = {
        (row["room_label"], row["mpcat40_name"]): float(row["presence_rate"])
        for row in raw_rows
    }
    print("\nCommonsense audit (presence_rate):")
    for room in audit_rooms:
        if room not in room_sizes:
            continue
        tv = leaf_lookup.get((room, "tv_monitor"), 0.0)
        bed = leaf_lookup.get((room, "bed"), 0.0)
        sink = leaf_lookup.get((room, "sink"), 0.0)
        table = leaf_lookup.get((room, "table"), 0.0)
        chair = leaf_lookup.get((room, "chair"), 0.0)
        print(
            f"  {room:<12} "
            f"tv_monitor={tv:.3f} bed={bed:.3f} sink={sink:.3f} "
            f"chair={chair:.3f} table={table:.3f}"
        )
    if group_rows:
        group_lookup = {
            (row["room_group"], row["mpcat40_name"]): float(row["presence_rate"])
            for row in group_rows
        }
        print("\nRoom-group audit (presence_rate):")
        for group in sorted(group_sizes):
            tv = group_lookup.get((group, "tv_monitor"), 0.0)
            bed = group_lookup.get((group, "bed"), 0.0)
            sink = group_lookup.get((group, "sink"), 0.0)
            chair = group_lookup.get((group, "chair"), 0.0)
            table = group_lookup.get((group, "table"), 0.0)
            print(
                f"  {group:<12} "
                f"tv_monitor={tv:.3f} bed={bed:.3f} sink={sink:.3f} "
                f"chair={chair:.3f} table={table:.3f}"
            )


if __name__ == "__main__":
    main()
