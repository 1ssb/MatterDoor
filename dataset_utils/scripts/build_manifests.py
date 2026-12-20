#!/usr/bin/env python3
"""
Build structured JSON manifests from downloaded Matterport cache.

Reads accepted_images.json + matterport_cache/ to produce:
  data/manifests/index.json          — top-level index of all buildings
  data/manifests/{building_id}.json  — per-building manifest with inline
                                       intrinsics, poses, house structure,
                                       and per-image records

All paths in the manifests are relative to the crop_selector/data/ directory.

Usage:
    python3 scripts/build_manifests.py
    python3 scripts/build_manifests.py --building 17DRP5sb8fy   # single building
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = DATA_DIR / "matterport_cache"
IMAGE_DIR = DATA_DIR / "images"
MANIFEST_DIR = DATA_DIR / "manifests"

# ---------------------------------------------------------------------------
# Intrinsics / pose / house parsers (pure-python, no numpy)
# ---------------------------------------------------------------------------

def parse_intrinsics(path: Path) -> dict:
    """Parse Matterport intrinsics txt → dict with w, h, fx, fy, cx, cy, k1..k3."""
    text = path.read_text().strip()
    vals = text.split()
    if len(vals) < 6:
        raise ValueError(f"Bad intrinsics ({len(vals)} values): {path}")
    result = {
        "width": int(float(vals[0])),
        "height": int(float(vals[1])),
        "fx": float(vals[2]),
        "fy": float(vals[3]),
        "cx": float(vals[4]),
        "cy": float(vals[5]),
    }
    # Distortion coefficients (line 2 or rest of vals)
    if len(vals) >= 11:
        result["k1"] = float(vals[6])
        result["k2"] = float(vals[7])
        result["p1"] = float(vals[8])
        result["p2"] = float(vals[9])
        result["k3"] = float(vals[10])
    return result


def parse_pose(path: Path) -> list[list[float]]:
    """Parse Matterport pose txt → 4×4 list-of-lists (camera-to-world SE(3))."""
    rows = []
    for line in path.read_text().strip().splitlines():
        vals = line.strip().split()
        if vals:
            rows.append([float(v) for v in vals])
    if len(rows) == 3:
        rows.append([0.0, 0.0, 0.0, 1.0])
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ValueError(f"Bad pose ({len(rows)} rows): {path}")
    return rows


def parse_house(path: Path) -> dict:
    """Parse Matterport .house ASCII → dict with levels, regions, panoramas, categories."""
    levels = []
    regions = []
    panoramas = []
    categories = {}

    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]

        if kind == "L":
            levels.append({
                "id": int(parts[1]),
            })
        elif kind == "R":
            regions.append({
                "id": int(parts[1]),
                "level_id": int(parts[2]),
                "label": parts[5],
                "center": [float(parts[6]), float(parts[7]), float(parts[8])],
                "bbox_min": [float(parts[9]), float(parts[10]), float(parts[11])],
                "bbox_max": [float(parts[12]), float(parts[13]), float(parts[14])],
            })
        elif kind == "P":
            panoramas.append({
                "viewpoint_uuid": parts[1],
                "index": int(parts[2]),
                "region_index": int(parts[3]),
                "level_index": int(parts[4]),
                "position": [float(parts[5]), float(parts[6]), float(parts[7])],
            })
        elif kind == "C":
            idx = int(parts[1])
            categories[str(idx)] = {
                "mapping_index": int(parts[2]),
                "raw_label": parts[3].replace("#", " "),
                "mpcat40_index": int(parts[4]),
                "mpcat40_name": parts[5].replace("#", " "),
            }

    return {
        "levels": levels,
        "regions": regions,
        "panoramas": panoramas,
        "categories": categories,
    }


def parse_panorama_to_region(path: Path) -> dict[str, dict]:
    """Parse panorama_to_region.txt → {viewpoint_uuid: {index, region_index, label}}."""
    result = {}
    for line in path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            result[parts[1]] = {
                "index": int(parts[0]),
                "region_index": int(parts[2]),
                "label": parts[3],
            }
    return result


# ---------------------------------------------------------------------------
# Building manifest generation
# ---------------------------------------------------------------------------

def rel(p: Path) -> str:
    """Path relative to data/."""
    return str(p.relative_to(DATA_DIR))


def build_building_manifest(building_id: str, images: list[dict]) -> dict:
    """Build a manifest for one building."""
    bdir = CACHE_DIR / building_id
    house_path = bdir / "house" / f"{building_id}.house"
    ply_path = bdir / "house" / f"{building_id}.ply"
    p2r_path = bdir / "house" / "panorama_to_region.txt"

    # Parse house structure
    house_data = parse_house(house_path) if house_path.exists() else {}

    # panorama_to_region.txt (quick lookup)
    p2r = parse_panorama_to_region(p2r_path) if p2r_path.exists() else {}

    # Also build a lookup from house panoramas
    pano_lookup = {}
    for p in house_data.get("panoramas", []):
        pano_lookup[p["viewpoint_uuid"]] = p

    # Build image records
    image_records = []
    for img in sorted(images, key=lambda x: x["image"]):
        vp = img["viewpoint"]
        pose_idx = img["pose_index"]

        # File paths
        rgb_path = IMAGE_DIR / img["image"]
        depth_path = bdir / "depth" / f"{vp}_d1_{pose_idx}.png"
        intrinsics_path = bdir / "intrinsics" / f"{vp}_intrinsics_1.txt"
        pose_path = bdir / "poses" / f"{vp}_pose_1_{pose_idx}.txt"

        # Parse numeric data inline
        intrinsics = parse_intrinsics(intrinsics_path) if intrinsics_path.exists() else None
        pose_c2w = parse_pose(pose_path) if pose_path.exists() else None

        # Region info from panorama_to_region or house panoramas
        region_index = None
        region_label = None
        panorama_position = None

        p2r_entry = p2r.get(vp)
        if p2r_entry:
            region_index = p2r_entry["region_index"]
            region_label = p2r_entry["label"]

        pano_entry = pano_lookup.get(vp)
        if pano_entry:
            panorama_position = pano_entry["position"]
            if region_index is None:
                region_index = pano_entry["region_index"]

        # Warnings for missing files
        missing = []
        if not rgb_path.exists():
            missing.append("rgb")
        if not depth_path.exists():
            missing.append("depth")
        if intrinsics is None:
            missing.append("intrinsics")
        if pose_c2w is None:
            missing.append("pose")

        rec = {
            "filename": img["image"],
            "viewpoint": vp,
            "pose_index": pose_idx,
            "predicted_room": img.get("predicted_room"),
            "rgb_path": rel(rgb_path),
            "depth_path": rel(depth_path) if depth_path.exists() else None,
            "intrinsics": intrinsics,
            "pose_c2w": pose_c2w,
            "region_index": region_index,
            "region_label": region_label,
            "panorama_position": panorama_position,
        }
        if missing:
            rec["_missing"] = missing
        image_records.append(rec)

    manifest = {
        "building_id": building_id,
        "num_images": len(image_records),
        "house": {
            "num_levels": len(house_data.get("levels", [])),
            "num_regions": len(house_data.get("regions", [])),
            "num_panoramas": len(house_data.get("panoramas", [])),
            "levels": house_data.get("levels", []),
            "regions": house_data.get("regions", []),
            "panoramas": house_data.get("panoramas", []),
            "categories": house_data.get("categories", {}),
            "house_path": rel(house_path) if house_path.exists() else None,
            "mesh_path": rel(ply_path) if ply_path.exists() else None,
        },
        "images": image_records,
    }
    return manifest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build JSON manifests from Matterport cache")
    parser.add_argument("--building", help="Process a single building")
    args = parser.parse_args()

    # Load accepted_images.json
    meta_path = DATA_DIR / "metadata" / "accepted_images.json"
    if not meta_path.exists():
        print(f"ERROR: {meta_path} not found", file=sys.stderr)
        sys.exit(1)
    meta = json.loads(meta_path.read_text())
    all_images = meta["images"]
    print(f"Loaded {len(all_images)} accepted images")

    # Group by building
    by_building: dict[str, list[dict]] = defaultdict(list)
    for img in all_images:
        by_building[img["building_id"]].append(img)

    buildings_to_process = sorted(by_building.keys())
    if args.building:
        if args.building not in by_building:
            print(f"ERROR: building {args.building} not found in accepted images", file=sys.stderr)
            sys.exit(1)
        buildings_to_process = [args.building]

    print(f"Processing {len(buildings_to_process)} buildings")
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_missing = 0
    index_entries = {}

    for i, bid in enumerate(buildings_to_process, 1):
        images = by_building[bid]
        print(f"  [{i:2d}/{len(buildings_to_process)}] {bid} ({len(images)} images)", end="")

        manifest = build_building_manifest(bid, images)

        # Count missing
        n_missing = sum(1 for img in manifest["images"] if "_missing" in img)
        total_missing += n_missing
        total_images += manifest["num_images"]

        suffix = f" ({n_missing} missing)" if n_missing else ""
        print(suffix)

        # Write per-building manifest
        out_path = MANIFEST_DIR / f"{bid}.json"
        out_path.write_text(json.dumps(manifest, indent=2) + "\n")

        # Room type summary
        room_counts = defaultdict(int)
        for img in manifest["images"]:
            room = img.get("predicted_room") or "unknown"
            room_counts[room] += 1

        index_entries[bid] = {
            "manifest": f"{bid}.json",
            "num_images": manifest["num_images"],
            "room_types": dict(room_counts),
            "num_levels": manifest["house"]["num_levels"],
            "num_regions": manifest["house"]["num_regions"],
        }

    # Write top-level index
    index = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "total_images": total_images,
        "total_buildings": len(buildings_to_process),
        "total_missing_files": total_missing,
        "buildings": index_entries,
    }
    index_path = MANIFEST_DIR / "index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n")

    print(f"\nDone: {total_images} images across {len(buildings_to_process)} buildings")
    if total_missing:
        print(f"  WARNING: {total_missing} images have missing files — check _missing fields")
    print(f"  Index:     {index_path}")
    print(f"  Manifests: {MANIFEST_DIR}/{{building_id}}.json")


if __name__ == "__main__":
    main()
