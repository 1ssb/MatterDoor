#!/usr/bin/env python3
"""Collapse raw MP3D room priors into the canonical 6-room taxonomy.

Reads:   metrics/MP_room_label_semantics_GT.csv      (raw, 30 MP3D rooms)
Writes:  metrics/MP_room_label_semantics_GT_canonical.csv  (6 canonical rooms)

Aggregation rules (per (canonical_room, mpcat40_name) row):
  n_regions_total        = Σ n_regions_total       over member raw rooms
  n_regions_with_object  = Σ n_regions_with_object over member raw rooms
  presence_rate          = n_regions_with_object / n_regions_total   (re-derived)
  total_instances        = Σ total_instances
  mean_instances_per_reg = total_instances / n_regions_total          (re-derived)
  std_instances_per_reg  = sqrt( E[X^2] - mean^2 ),
                           with pooled E[X^2] = Σ n_k (σ_k^2 + μ_k^2) / Σ n_k

Towel rows are dropped (towel is no longer in the hypernym taxonomy).

Run:
    python metrics/build_canonical_csv.py
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)

from src.taxonomy import HYPERNYMS, MP3D_ROOM_TO_ROOM, ROOMS  # noqa: E402

RAW_CSV = os.path.join(_HERE, "MP_room_label_semantics_GT.csv")
OUT_CSV = os.path.join(_HERE, "MP_room_label_semantics_GT_canonical.csv")

OUT_FIELDS = [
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


def main() -> int:
    # Load raw rows
    with open(RAW_CSV, newline="") as f:
        raw = list(csv.DictReader(f))

    # Per-room region count: constant per raw room, so take from any row
    room_size: dict[str, int] = {}
    for row in raw:
        room_size[row["room_label"]] = int(row["n_regions_total"])

    # Warn about raw rooms missing from the canonical map
    unknown = sorted(r for r in room_size if r not in MP3D_ROOM_TO_ROOM)
    if unknown:
        print(f"WARN: unmapped raw rooms (→ other_rooms): {unknown}", file=sys.stderr)

    # Canonical room size = Σ raw-room sizes in that canonical bucket
    canonical_size: dict[str, int] = defaultdict(int)
    for raw_room, n in room_size.items():
        canon = MP3D_ROOM_TO_ROOM.get(raw_room, "other_rooms")
        canonical_size[canon] += n

    # Aggregate per (canonical_room, mpcat40_name)
    agg: dict[tuple[str, str], dict] = defaultdict(lambda: {
        "hypernym": "",
        "extended_group": "",
        "n_regions_with_object": 0,
        "total_instances": 0,
        "sum_nEx2": 0.0,  # Σ n_k * (σ_k^2 + μ_k^2)  for pooled std
    })

    for row in raw:
        raw_room = row["room_label"]
        mpcat = row["mpcat40_name"]
        # Drop towel — not in current taxonomy
        if row.get("hypernym", "") == "towel" or mpcat == "towel":
            continue
        canon = MP3D_ROOM_TO_ROOM.get(raw_room, "other_rooms")
        key = (canon, mpcat)
        entry = agg[key]
        # Propagate hypernym + extended_group (constant per leaf)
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

    # Emit
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        w.writeheader()
        # Stable row order: canonical room order, then alphabetical leaf
        for canon in ROOMS:
            leaves = sorted({mpcat for (r, mpcat) in agg if r == canon})
            for mpcat in leaves:
                entry = agg[(canon, mpcat)]
                n_total = canonical_size[canon]
                n_with = entry["n_regions_with_object"]
                total_inst = entry["total_instances"]
                mean = total_inst / n_total if n_total else 0.0
                pooled_Ex2 = entry["sum_nEx2"] / n_total if n_total else 0.0
                var = max(0.0, pooled_Ex2 - mean * mean)
                std = math.sqrt(var)
                presence = n_with / n_total if n_total else 0.0
                w.writerow({
                    "canonical_room":            canon,
                    "mpcat40_name":              mpcat,
                    "hypernym":                  entry["hypernym"],
                    "extended_group":            entry["extended_group"],
                    "n_regions_total":           n_total,
                    "n_regions_with_object":     n_with,
                    "presence_rate":             f"{presence:.6f}",
                    "total_instances":           total_inst,
                    "mean_instances_per_region": f"{mean:.6f}",
                    "std_instances_per_region":  f"{std:.6f}",
                })

    print(f"Wrote {OUT_CSV}")
    print("Canonical room sizes (n_regions_total):")
    for r in ROOMS:
        print(f"  {r:<10} {canonical_size[r]}")
    print(f"HYPERNYMS: {len(HYPERNYMS)} ({', '.join(HYPERNYMS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
