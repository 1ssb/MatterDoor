#!/usr/bin/env python3
"""KL divergence at three granularity levels against Matterport3D empirical priors.

Levels:
  1. leaf       — P(mpcat40_name  | canonical_room), 40 categories
  2. hypernym   — P(hypernym      | canonical_room),  9 categories
  3. extended   — P(extended_group| canonical_room),  9 super-groups

Source of truth for the category lists: `src/taxonomy.py`.  This module
loads the raw/canonical CSVs produced by `metrics/build_room_semantics_csv.py`.
For per-raw-room audits, pass `use_raw=True` to `GTRoomPriors`.

Usage:
    from metrics.kl_div import GTRoomPriors

    gt = GTRoomPriors()                          # canonical (6 rooms)
    dist = gt.distribution("kitchen", level="hypernym")
    kl   = gt.kl("kitchen", predicted_dict, level="hypernym")
    kl_u = gt.kl_vs_uniform("kitchen", level="hypernym")

    gt_raw = GTRoomPriors(use_raw=True)          # raw (30 MP3D rooms)
"""

from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict

# Make repo root importable when this file is run directly
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.taxonomy import HYPERNYMS  # noqa: E402

# ── Canonical category lists ─────────────────────────────────────────────
# 9 hypernym categories (source of truth: src/taxonomy.HYPERNYMS)
HYPERNYM_CATEGORIES: list[str] = list(HYPERNYMS)

# 9 extended super-groups (schema constant in the MP3D CSV)
EXTENDED_GROUPS = sorted(
    [
        "appliances_media_and_energy",
        "decor_and_personal_items",
        "openings_and_boundaries",
        "residual_or_low_specificity",
        "seating_and_lounging",
        "specialized_equipment",
        "structural_shell",
        "support_and_storage",
        "wet_area_and_sanitation",
    ]
)

# 40 present mpcat40 leaves (was 41 — dropped "towel").  Matches columns in
# both the raw CSV (minus towel rows) and the canonical CSV.
MPCAT40_LEAVES = sorted(
    [
        "appliances",
        "bathtub",
        "beam",
        "bed",
        "blinds",
        "board_panel",
        "cabinet",
        "ceiling",
        "chair",
        "chest_of_drawers",
        "clothes",
        "column",
        "counter",
        "curtain",
        "cushion",
        "door",
        "fireplace",
        "floor",
        "furniture",
        "gym_equipment",
        "lighting",
        "mirror",
        "misc",
        "objects",
        "picture",
        "plant",
        "railing",
        "seating",
        "shelving",
        "shower",
        "sink",
        "sofa",
        "stairs",
        "stool",
        "table",
        "toilet",
        "tv_monitor",
        "void",
        "wall",
        "window",
    ]
)

_LEVEL_KEYS = {
    "leaf": ("mpcat40_name", MPCAT40_LEAVES),
    "hypernym": ("hypernym", HYPERNYM_CATEGORIES),
    "extended": ("extended_group", EXTENDED_GROUPS),
}

RAW_CSV = os.path.join(_HERE, "MP_room_label_semantics_GT.csv")
CANONICAL_CSV = os.path.join(_HERE, "MP_room_label_semantics_GT_canonical.csv")


def _kl_div(p, q, epsilon=1e-12):
    """D_KL(P || Q) in bits.  Both p and q are same-length lists of floats."""
    total = 0.0
    for pi, qi in zip(p, q, strict=True):
        pi = max(pi, epsilon)
        qi = max(qi, epsilon)
        total += pi * math.log2(pi / qi)
    return total


def _normalise(vec, alpha=0.0):
    """Normalise a list to sum to 1, with optional Laplace smoothing."""
    n = len(vec)
    smoothed = [v + alpha for v in vec]
    s = sum(smoothed)
    if s == 0:
        return [1.0 / n] * n
    return [v / s for v in smoothed]


class GTRoomPriors:
    """Empirical P(object | room) priors from Matterport3D.

    By default loads the canonical CSV (6 rooms: bathroom, bedroom, kitchen,
    living, office, other_rooms).  Pass ``use_raw=True`` to load the raw 30-room
    CSV for per-raw-room audits.
    """

    def __init__(
        self,
        csv_path: str | None = None,
        use_raw: bool = False,
    ):
        if csv_path is None:
            csv_path = RAW_CSV if use_raw else CANONICAL_CSV
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"{csv_path} not found. Run `python metrics/build_room_semantics_csv.py` first.")
        self._room_col = "room_label" if use_raw else "canonical_room"

        self._rows = []
        self._room_labels: set[str] = set()
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                row["presence_rate"] = float(row["presence_rate"])
                row["mean_instances_per_region"] = float(row["mean_instances_per_region"])
                row["n_regions_total"] = int(row["n_regions_total"])
                row["n_regions_with_object"] = int(row["n_regions_with_object"])
                row["total_instances"] = int(row["total_instances"])
                self._rows.append(row)
                self._room_labels.add(row[self._room_col])

        # Leaf presence: (room, mpcat40_name) -> rate
        self._leaf_presence: dict[tuple[str, str], float] = {}
        for row in self._rows:
            self._leaf_presence[(row[self._room_col], row["mpcat40_name"])] = row["presence_rate"]

        # Group presence via inclusion-exclusion:
        #   P(any leaf present | room) = 1 - Π(1 - p_leaf)
        room_hyp_leaves: dict = defaultdict(lambda: defaultdict(list))
        room_ext_leaves: dict = defaultdict(lambda: defaultdict(list))
        for row in self._rows:
            room = row[self._room_col]
            hyp = row.get("hypernym", "") or ""
            ext = row.get("extended_group", "") or ""
            if hyp:
                room_hyp_leaves[room][hyp].append(row["presence_rate"])
            if ext:
                room_ext_leaves[room][ext].append(row["presence_rate"])

        self._hypernym_presence: dict[tuple[str, str], float] = {}
        self._extended_presence: dict[tuple[str, str], float] = {}
        for room in self._room_labels:
            for hyp in HYPERNYM_CATEGORIES:
                rates = room_hyp_leaves.get(room, {}).get(hyp, [])
                prod_absent = 1.0
                for r in rates:
                    prod_absent *= 1.0 - r
                self._hypernym_presence[(room, hyp)] = 1.0 - prod_absent
            for ext in EXTENDED_GROUPS:
                rates = room_ext_leaves.get(room, {}).get(ext, [])
                prod_absent = 1.0
                for r in rates:
                    prod_absent *= 1.0 - r
                self._extended_presence[(room, ext)] = 1.0 - prod_absent

    @property
    def room_labels(self) -> list[str]:
        return sorted(self._room_labels)

    def presence_rate(self, room_label: str, category: str, level: str = "leaf") -> float:
        """Empirical P(category present | room) at the specified level."""
        if level == "leaf":
            return self._leaf_presence.get((room_label, category), 0.0)
        if level == "hypernym":
            return self._hypernym_presence.get((room_label, category), 0.0)
        if level == "extended":
            return self._extended_presence.get((room_label, category), 0.0)
        raise ValueError(f"Unknown level: {level}")

    def distribution(
        self,
        room_label: str,
        level: str = "hypernym",
        alpha: float = 0.0,
    ) -> dict[str, float]:
        """Normalised empirical P(category | room).  Sums to 1."""
        _, cats = _LEVEL_KEYS[level]
        raw = [self.presence_rate(room_label, c, level) for c in cats]
        normed = _normalise(raw, alpha=alpha)
        return dict(zip(cats, normed, strict=True))

    def kl(
        self,
        room_label: str,
        predicted: dict[str, float],
        level: str = "hypernym",
        alpha: float = 1e-6,
    ) -> float:
        """D_KL(empirical || predicted) in bits."""
        _, cats = _LEVEL_KEYS[level]
        p_raw = [self.presence_rate(room_label, c, level) for c in cats]
        q_raw = [predicted.get(c, 0.0) for c in cats]
        p = _normalise(p_raw, alpha=alpha)
        q = _normalise(q_raw, alpha=alpha)
        return _kl_div(p, q)

    def kl_vs_uniform(
        self,
        room_label: str,
        level: str = "hypernym",
        alpha: float = 1e-6,
    ) -> float:
        """D_KL(empirical || uniform) in bits."""
        _, cats = _LEVEL_KEYS[level]
        uniform = {c: 1.0 / len(cats) for c in cats}
        return self.kl(room_label, uniform, level=level, alpha=alpha)

    def report_all(self, level: str = "hypernym", alpha: float = 1e-6) -> list[dict]:
        """KL vs uniform for every room, sorted descending."""
        results = []
        for room in self.room_labels:
            dist = self.distribution(room, level=level, alpha=alpha)
            kl_u = self.kl_vs_uniform(room, level=level, alpha=alpha)
            top = max(dist, key=dist.get)
            results.append(
                {
                    "room_label": room,
                    "kl_vs_uniform": round(kl_u, 6),
                    "top_category": top,
                    "top_probability": round(dist[top], 4),
                }
            )
        results.sort(key=lambda x: x["kl_vs_uniform"], reverse=True)
        return results


# ── CLI demo ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="Use raw 30-room CSV instead of canonical 6-room.")
    args = ap.parse_args()

    gt = GTRoomPriors(use_raw=args.raw)
    tag = "raw (30 MP3D rooms)" if args.raw else "canonical (6 rooms)"
    print(f"Loaded priors for {len(gt.room_labels)} rooms — {tag}\n")

    for level in ("leaf", "hypernym", "extended"):
        _, cats = _LEVEL_KEYS[level]
        print("=" * 72)
        print(f"Level: {level}  ({len(cats)} categories)")
        print("=" * 72)
        report = gt.report_all(level=level)
        print(f"{'Room':<18} {'KL vs Uniform':>14}  {'Top category':<30} {'P(top)':>6}")
        print("-" * 72)
        for r in report:
            print(
                f"{r['room_label']:<18} {r['kl_vs_uniform']:>14.4f}  "
                f"{r['top_category']:<30} {r['top_probability']:>6.3f}"
            )
        print()
