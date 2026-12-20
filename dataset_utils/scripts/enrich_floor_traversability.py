#!/usr/bin/env python3
"""Enrich packaged metadata with floor traversability analysis.

For each packaged image, adds to metadata.json:

  floor_traversability:
    camera_floor_z         — floor height in camera's region (world Z)
    target_floor_z         — floor height in target region (world Z)
    height_diff_m          — target minus camera (positive = step up)
    same_level             — |diff| < 0.15m
    has_step               — 0.15m <= |diff| < 0.5m
    different_level        — |diff| >= 0.5m
    floor_in_crop_frac     — fraction of crop pixels labeled as floor
    floor_bottom_strip_frac — floor fraction in bottom 50px of crop (threshold area)
    floor_continuous       — floor pixels connect camera side to target side
    traversability_score   — 0-1 composite score

Usage:
    conda run -n flux-fill-outpaint python scripts/enrich_floor_traversability.py
"""

import json
import numpy as np
from pathlib import Path
from collections import Counter

CACHE_DIR = Path("data/matterport_cache")
PACKAGED_DIR = Path("data/packaged")

MPCAT40_FLOOR = 2


def parse_region_floors(house_path: Path) -> dict[int, float]:
    """Parse .house → region_id → floor_z (bbox_min.z)."""
    floors = {}
    with open(house_path) as f:
        for line in f:
            if line.startswith("R "):
                parts = line.strip().split()
                if len(parts) >= 14:
                    rid = int(parts[1])
                    floors[rid] = float(parts[11])  # bbox_min z
    return floors


def check_floor_connectivity(label_map, crop_xyxy):
    """Check if floor pixels form connected path through the crop.

    Tests whether floor pixels in the bottom half of the crop span
    from left edge to right edge (indicating continuous walkable surface).
    """
    x0, y0, x1, y1 = crop_xyxy
    crop = label_map[y0:y1, x0:x1]
    h, w = crop.shape

    if h == 0 or w == 0:
        return False

    # Bottom half of crop — the threshold area
    bottom = crop[h // 2:, :]
    floor_mask = (bottom == MPCAT40_FLOOR)

    if floor_mask.sum() < 10:
        return False

    # Check: for each row in bottom half, is there at least some floor?
    # A connected floor means most rows have floor pixels
    rows_with_floor = floor_mask.any(axis=1).sum()
    row_coverage = rows_with_floor / max(1, floor_mask.shape[0])

    # Also check horizontal span: floor should extend across most of the width
    cols_with_floor = floor_mask.any(axis=0).sum()
    col_coverage = cols_with_floor / max(1, floor_mask.shape[1])

    return row_coverage > 0.5 and col_coverage > 0.3


def compute_traversability_score(
    height_diff: float,
    floor_in_crop_frac: float,
    floor_bottom_frac: float,
    floor_continuous: bool,
    navigable: bool,
) -> float:
    """Composite traversability score (0-1).

    Components:
    - Level alignment (0.3): penalise steps and level changes
    - Floor visibility (0.3): floor pixels in crop and at threshold
    - Floor continuity (0.2): connected floor through doorway
    - Navigation (0.2): path exists in region adjacency graph
    """
    # Level alignment: 1.0 if same level, 0.5 if step, 0.0 if different level
    abs_diff = abs(height_diff)
    if abs_diff < 0.15:
        level_score = 1.0
    elif abs_diff < 0.5:
        level_score = 0.5
    else:
        level_score = 0.0

    # Floor visibility: combine crop fraction and bottom strip
    vis_score = 0.3 * min(1.0, floor_in_crop_frac * 3) + 0.7 * min(1.0, floor_bottom_frac)

    return round(
        0.3 * level_score +
        0.3 * vis_score +
        0.2 * (1.0 if floor_continuous else 0.0) +
        0.2 * (1.0 if navigable else 0.0),
        3,
    )


def main():
    pkg_dirs = sorted(d for d in PACKAGED_DIR.iterdir()
                      if d.is_dir() and (d / "metadata.json").exists())

    print(f"Enriching {len(pkg_dirs)} packaged images with floor traversability ...")

    # Cache region floors per building
    building_floors: dict[str, dict[int, float]] = {}
    stats = Counter()

    for i, d in enumerate(pkg_dirs):
        meta = json.loads((d / "metadata.json").read_text())
        bid = meta["building_id"]

        # Load region floors
        if bid not in building_floors:
            hp = CACHE_DIR / bid / "house" / f"{bid}.house"
            building_floors[bid] = parse_region_floors(hp) if hp.exists() else {}

        region_floors = building_floors[bid]
        cam_rid = meta["region"]["region_id"]
        target_rid = meta["target_room"].get("id", -1)

        cam_floor_z = region_floors.get(cam_rid)
        target_floor_z = region_floors.get(target_rid)

        # Load label map for floor analysis
        lm_path = d / "semantics" / "label_map.npy"
        crop_xyxy = meta["crop"]["annotation_crop_xyxy"]
        x0, y0, x1, y1 = crop_xyxy

        floor_in_crop_frac = 0.0
        floor_bottom_frac = 0.0
        floor_continuous = False

        if lm_path.exists():
            lm = np.load(str(lm_path))
            crop_region = lm[y0:y1, x0:x1]

            if crop_region.size > 0:
                floor_in_crop_frac = float((crop_region == MPCAT40_FLOOR).sum() / crop_region.size)

            # Bottom strip (last 50 rows or 10% of crop height)
            strip_h = max(50, (y1 - y0) // 10)
            bottom = crop_region[max(0, crop_region.shape[0] - strip_h):, :]
            if bottom.size > 0:
                floor_bottom_frac = float((bottom == MPCAT40_FLOOR).sum() / bottom.size)

            floor_continuous = check_floor_connectivity(lm, crop_xyxy)

        # Height diff
        height_diff = 0.0
        has_both_floors = cam_floor_z is not None and target_floor_z is not None
        if has_both_floors:
            height_diff = target_floor_z - cam_floor_z

        navigable = meta["navigation"]["navigable"]

        traversability = {
            "camera_floor_z": float(cam_floor_z) if cam_floor_z is not None else None,
            "target_floor_z": float(target_floor_z) if target_floor_z is not None else None,
            "height_diff_m": round(float(height_diff), 4) if has_both_floors else None,
            "same_level": bool(abs(height_diff) < 0.15) if has_both_floors else None,
            "has_step": bool(0.15 <= abs(height_diff) < 0.5) if has_both_floors else None,
            "different_level": bool(abs(height_diff) >= 0.5) if has_both_floors else None,
            "floor_in_crop_frac": round(float(floor_in_crop_frac), 4),
            "floor_bottom_strip_frac": round(float(floor_bottom_frac), 4),
            "floor_continuous": bool(floor_continuous),
            "traversability_score": compute_traversability_score(
                height_diff, floor_in_crop_frac, floor_bottom_frac,
                floor_continuous, navigable,
            ),
        }

        meta["floor_traversability"] = traversability
        (d / "metadata.json").write_text(json.dumps(meta, indent=2))

        # Stats
        if traversability["traversability_score"] >= 0.7:
            stats["high_traversability"] += 1
        elif traversability["traversability_score"] >= 0.4:
            stats["medium_traversability"] += 1
        else:
            stats["low_traversability"] += 1

        if traversability.get("same_level"):
            stats["same_level"] += 1
        if traversability.get("has_step"):
            stats["has_step"] += 1
        if traversability.get("different_level"):
            stats["different_level"] += 1
        if floor_continuous:
            stats["floor_continuous"] += 1

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pkg_dirs)} ...")

    print(f"\nDone. Stats:")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")

    # Update corpus summary
    summary_path = PACKAGED_DIR / "corpus_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        summary = {}
    summary["floor_traversability"] = dict(stats)
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
