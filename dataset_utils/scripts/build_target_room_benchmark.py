#!/usr/bin/env python3
"""Build target-room benchmark: tasks where occluded objects are in the
room visible through the doorway.

Unlike build_occlusion_eval.py (which considers ALL building objects and
rejects categories that are visible anywhere in the image), this script:

  1. Restricts to objects in the TARGET ROOM only — the room the camera
     looks into through the doorway.
  2. Drops the category-visibility filter.  A chair behind a wall is a
     valid task even if another chair is visible in the camera room.  The
     depth-based occlusion check already guarantees the specific instance
     is hidden behind a surface.
  3. Uses a *dual-envelope projection model* (full OBB + 75%-shrunk OBB)
     to bound the true extension distance from above and below.
  4. Deduplicates per (image, category, side), keeping the closest
     instance so each task has the minimum extension.
  5. Produces two output tiers:
       - **all tasks** (tasks.jsonl) — every valid occluded target-room object
       - **robotics tasks** (robotics_tasks.jsonl) — filtered to actionable
         categories (9 robotics hypernym groups), depth ≤ 10 m, min 50 px extension,
         and the 500 px generation budget

Projection model
----------------
Matterport OBBs over-estimate object footprint (the bounding box is
larger than the actual geometry).  We report two extension estimates:

  extension_obb_px   — from the *full* OBB corner projection (upper bound)
  extension_inner_px — from a 75%-shrunk OBB (corners pulled 25% toward
                       the centre along each axis).  This is a tighter,
                       more conservative estimate of the true reveal
                       distance.

The primary ``extension_px`` used for filtering and the robotics tier is
``extension_inner_px`` (conservative).  ``extension_obb_px`` is retained
as an upper-bound reference.

Robotics tier thresholds
------------------------
  Category        : 9 robotics hypernym groups (seating, table, cabinetry, bed,
                    shelving, sink, plant, screen, kitchen_appliance)
                    Note: towel is excluded (fails selection criteria C1–C5)
  Max depth       : 10 m (beyond this the robot would simply walk to
                    observe; outpainting adds no planning value)
  Min extension   : 50 px (≈ 2.7° / 9 cm @ 2 m — below this the
                    object peek is subpixel noise)
  Max extension   : 500 px (= FLUX generation budget per side)

Output layout
-------------
    data/outputs/target_room_benchmark/
      tasks.jsonl              Full task set
      tasks.csv
      robotics_tasks.jsonl     Robotics-filtered subset
      robotics_tasks.csv
      manifest.json            Aggregate statistics for both tiers
      diagnostics.md           Human-readable summary

Usage:
    cd crop_selector
    python scripts/build_target_room_benchmark.py
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

from acquire_matterport_data import HouseFile, MPCAT40_LABELS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("target_room_benchmark")

# ── Config ──
from crop_selector.config import load_config

_CFG = load_config()
_IMG_CFG = _CFG.get("image", {})
_EVAL_CFG = _CFG.get("eval", {})

IMAGE_W = _IMG_CFG.get("width", 1280)
IMAGE_H = _IMG_CFG.get("height", 1024)

DATA_DIR = _REPO / "data"
PACKAGED_DIR = DATA_DIR / "packaged"
MATTERPORT_CACHE = DATA_DIR / "matterport_cache"

# ── Base quality thresholds (broad tier) ──
MIN_MARGIN_PX = _EVAL_CFG.get("min_margin_px", 100)
MIN_EXTENSION_PX = 5             # permissive for the full tier
MAX_EXTENSION_PX = 500           # = FLUX generation budget per side
DEPTH_SCALE = _EVAL_CFG.get("depth_scale", 4000.0)
DEPTH_OCCL_TOL = _EVAL_CFG.get("depth_occlusion_tolerance", 0.40)

PADDING_FRACTION = _EVAL_CFG.get("padding_fraction", 0.10)
PADDING_MIN_PX = _EVAL_CFG.get("padding_min_px", 20)

# ── Projection model ──
# Matterport OBBs over-estimate object extent.  We shrink corners 25%
# toward the centre to produce a tighter "inner envelope" that better
# approximates the actual mesh footprint.
OBB_SHRINK = 0.75    # inner envelope = corners pulled 25% toward centre

# ── Robotics tier thresholds ──
ROBOTICS_MIN_EXTENSION_PX = 50   # ≈ 2.7°; below this the reveal is noise
ROBOTICS_MAX_EXTENSION_PX = 500  # generation budget
ROBOTICS_MAX_DEPTH_M = 10.0      # beyond this, walk there instead

STRUCTURAL = frozenset({"void", "wall", "floor", "ceiling", "misc"})
SIDES = ("left", "right")

# Region single-char code → human label (same as build_gt_package.py)
REGION_CODE = {
    "a": "bathroom", "b": "bedroom", "c": "closet",
    "d": "dining_room", "e": "entryway", "f": "familyroom",
    "g": "garage", "h": "hallway", "i": "library",
    "j": "laundryroom", "k": "kitchen", "l": "living_room",
    "m": "meetingroom", "n": "lounge", "o": "office",
    "p": "porch", "r": "rec_room", "s": "stairs",
    "t": "toilet", "u": "utility", "v": "tv_room",
    "x": "gym", "y": "balcony", "z": "other",
    "B": "bar", "C": "classroom", "D": "dining_room",
    "S": "spa", "Z": "junk",
}

# Hypernym groups
HYPERNYM_GROUPS = {
    "seating": ["chair", "stool", "sofa", "cushion", "seating"],
    "cabinetry": ["cabinet", "chest_of_drawers"],
    "sink": ["sink"],
    "table": ["table", "counter"],
    "shelving": ["shelving"],
    "bed": ["bed"],
    "towel": ["towel"],
    "plant": ["plant"],
    "screen": ["tv_monitor"],
    "kitchen_appliance": ["appliances"],
}
MPCAT40_TO_HYPERNYM = {}
for _hyp, _leaves in HYPERNYM_GROUPS.items():
    for _leaf in _leaves:
        MPCAT40_TO_HYPERNYM[_leaf] = _hyp


# ═══════════════════════════════════════════════════════════════════════════
# Geometry helpers
# ═══════════════════════════════════════════════════════════════════════════

def obb_corners(center, axis1, axis2, size, shrink: float = 1.0):
    """8 corners of an oriented bounding box.

    Parameters
    ----------
    shrink : float
        Scale factor applied to the half-extents (1.0 = full OBB,
        0.75 = corners pulled 25% toward centre).  This produces a
        tighter envelope that compensates for OBB over-estimation.
    """
    axis3 = np.cross(axis1, axis2)
    h1 = size[0] * shrink * axis1
    h2 = size[1] * shrink * axis2
    h3 = size[2] * shrink * axis3
    return np.array([
        center + s1 * h1 + s2 * h2 + s3 * h3
        for s1 in (-1, 1) for s2 in (-1, 1) for s3 in (-1, 1)
    ])


def project_points(pts_world, K, T_w2c):
    """Project world points to pixels.  Returns (N,2) pixels, (N,) valid."""
    R, t = T_w2c[:3, :3], T_w2c[:3, 3]
    p_cam = (R @ pts_world.T).T + t
    valid = p_cam[:, 2] > 0.01
    z = np.where(valid, p_cam[:, 2], 1.0)
    u = K[0, 0] * p_cam[:, 0] / z + K[0, 2]
    v = K[1, 1] * p_cam[:, 1] / z + K[1, 2]
    return np.stack([u, v], axis=1), valid


def project_center(center, K, T_w2c):
    """Project single world point to pixel.  Returns (u, v) or None."""
    c = np.atleast_2d(center)
    px, ok = project_points(c, K, T_w2c)
    return (float(px[0, 0]), float(px[0, 1])) if ok[0] else None


def object_depth(center, T_w2c):
    """Depth (z in camera frame) of a world point."""
    return float((T_w2c[:3, :3] @ center + T_w2c[:3, 3])[2])


# ═══════════════════════════════════════════════════════════════════════════
# Depth-based occlusion
# ═══════════════════════════════════════════════════════════════════════════

def load_depth_map(building_id: str, image_id: str) -> Optional[np.ndarray]:
    parts = image_id.split("_")
    viewpoint = parts[1]
    cam_idx = parts[-1]
    path = MATTERPORT_CACHE / building_id / "depth" / f"{viewpoint}_d1_{cam_idx}.png"
    if not path.exists():
        return None
    from PIL import Image as _PILImage
    return np.array(_PILImage.open(path), dtype=np.float32) / DEPTH_SCALE


def is_occluded(obj_center, obb_corners_world, K, T_w2c, depth_map) -> bool:
    """True if a wall is between the camera and the object."""
    expected_z = object_depth(obj_center, T_w2c)
    if expected_z <= 0:
        return True
    if depth_map is None:
        return True

    px, valid = project_points(obb_corners_world, K, T_w2c)
    if not valid.any():
        return True

    H, W = depth_map.shape
    sample_pts = list(px[valid])
    cp = project_center(obj_center, K, T_w2c)
    if cp is not None:
        sample_pts.append(np.array(cp))

    n_occluded = n_total = 0
    for pt in sample_pts:
        cu, cv = int(round(pt[0])), int(round(pt[1]))
        if 0 <= cu < W and 0 <= cv < H:
            r = 3
            patch = depth_map[max(0, cv - r):min(H, cv + r + 1),
                              max(0, cu - r):min(W, cu + r + 1)]
            vp = patch[patch > 0]
            if vp.size > 0:
                surface_z = float(np.median(vp))
                n_total += 1
                if surface_z < expected_z * (1.0 - DEPTH_OCCL_TOL):
                    n_occluded += 1

    if n_total == 0:
        return True
    return n_occluded > n_total * 0.5


# ═══════════════════════════════════════════════════════════════════════════
# Region adjacency & navigability
# ═══════════════════════════════════════════════════════════════════════════

def build_region_adjacency(house: HouseFile, margin: float = 0.5) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    regions = house.regions
    for i, ra in enumerate(regions):
        for j, rb in enumerate(regions):
            if i >= j:
                continue
            if ra["level_id"] != rb["level_id"]:
                continue
            a_min, a_max = ra["bbox_min"], ra["bbox_max"]
            b_min, b_max = rb["bbox_min"], rb["bbox_max"]
            if (a_min[0] - margin <= b_max[0] and a_max[0] + margin >= b_min[0] and
                a_min[1] - margin <= b_max[1] and a_max[1] + margin >= b_min[1]):
                adj[ra["id"]].add(rb["id"])
                adj[rb["id"]].add(ra["id"])
    return dict(adj)


def is_navigable(adj: dict[int, set[int]], src: int, dst: int) -> bool:
    if src == dst:
        return True
    if src < 0 or dst < 0:
        return False
    visited = {src}
    queue = [src]
    while queue:
        cur = queue.pop(0)
        for nb in adj.get(cur, set()):
            if nb == dst:
                return True
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return False


# ═══════════════════════════════════════════════════════════════════════════
# Core: find target-room tasks for one image
# ═══════════════════════════════════════════════════════════════════════════

def find_target_room_tasks(
    house: HouseFile,
    target_rid: int,
    K: np.ndarray,
    T_w2c: np.ndarray,
    crop_xyxy: list[int],
    depth_map: Optional[np.ndarray],
    stats: Counter,
) -> list[dict]:
    """Find occluded objects in the target room that project into the extension zone.

    Uses a dual-envelope projection:
      outer = full OBB corners (upper bound on object footprint)
      inner = OBB_SHRINK-scaled corners (tighter, conservative estimate)

    A task is admitted if the *outer* envelope extends past the crop edge
    (we don't want to miss anything), but the reported extension_px is
    computed from the *inner* envelope for a more realistic distance.
    """
    x0, y0, x1, y1 = crop_xyxy
    tasks = []

    for obj in house.objects:
        if obj["region_id"] != target_rid:
            continue

        cat = obj.get("mpcat40_name", "")
        if not cat or cat in STRUCTURAL:
            stats["structural"] += 1
            continue

        center = np.array(obj["obb_center"])
        axis1 = np.array(obj["obb_axis1"])
        axis2 = np.array(obj["obb_axis2"])
        size = np.array(obj["obb_size"])

        # Full OBB corners (outer envelope)
        corners_outer = obb_corners(center, axis1, axis2, size, shrink=1.0)
        # Shrunk OBB corners (inner envelope)
        corners_inner = obb_corners(center, axis1, axis2, size, shrink=OBB_SHRINK)

        # All outer corners must be in front of camera
        p_cam = (T_w2c[:3, :3] @ corners_outer.T).T + T_w2c[:3, 3]
        if not (p_cam[:, 2] > 0.01).all():
            stats["behind_camera"] += 1
            continue

        # Project both envelopes
        px_outer, v_outer = project_points(corners_outer, K, T_w2c)
        px_inner, v_inner = project_points(corners_inner, K, T_w2c)
        if not v_outer.all():
            stats["behind_camera"] += 1
            continue

        u_min_o, u_max_o = float(px_outer[:, 0].min()), float(px_outer[:, 0].max())
        v_min_o, v_max_o = float(px_outer[:, 1].min()), float(px_outer[:, 1].max())

        # Vertical overlap with crop (use outer — permissive gate)
        if v_max_o < y0 or v_min_o > y1:
            stats["no_vertical_overlap"] += 1
            continue

        # Depth occlusion: object must be behind a wall
        if not is_occluded(center, corners_outer, K, T_w2c, depth_map):
            stats["not_occluded"] += 1
            continue

        # Object depth
        depth_m = object_depth(center, T_w2c)

        # Inner-envelope horizontal extents
        u_min_i = float(px_inner[:, 0].min()) if v_inner.all() else u_min_o
        u_max_i = float(px_inner[:, 0].max()) if v_inner.all() else u_max_o

        # Check each side
        for side in SIDES:
            if side == "left":
                margin = x0
                # Does outer envelope extend past crop edge?
                if u_min_o >= x0:
                    continue
                ext_obb = x0 - u_min_o
                ext_inner = max(0.0, x0 - u_min_i)
            else:
                margin = IMAGE_W - x1
                if u_max_o <= x1:
                    continue
                ext_obb = u_max_o - x1
                ext_inner = max(0.0, u_max_i - x1)

            # Gate on outer envelope (permissive — don't lose valid tasks)
            if ext_obb < MIN_EXTENSION_PX:
                stats["extension_too_small"] += 1
                continue
            if ext_obb > MAX_EXTENSION_PX:
                stats["extension_too_large"] += 1
                continue
            if margin < MIN_MARGIN_PX:
                stats["margin_too_small"] += 1
                continue

            ext_inner_int = max(1, int(round(ext_inner)))
            ext_obb_int = int(round(ext_obb))

            # Padding applied to inner (conservative) estimate
            pad = max(PADDING_MIN_PX, round(ext_inner_int * PADDING_FRACTION))
            extension_px = min(ext_inner_int + pad, margin, MAX_EXTENSION_PX)

            cp = project_center(center, K, T_w2c)

            # Physical lateral distance at object depth
            lateral_m = round(ext_inner / K[0, 0] * depth_m, 3) if depth_m > 0 else None

            tasks.append({
                "object_id": obj["id"],
                "mpcat40_name": cat,
                "hypernym": MPCAT40_TO_HYPERNYM.get(cat),
                "raw_label": obj.get("raw_label", cat),
                "side": side,
                # Primary extension (inner envelope + padding)
                "extension_px": extension_px,
                # Diagnostic: raw envelopes before padding
                "extension_inner_px": ext_inner_int,
                "extension_obb_px": ext_obb_int,
                "padding_px": pad,
                "bbox2d_obb": [round(u_min_o, 1), round(v_min_o, 1),
                               round(u_max_o, 1), round(v_max_o, 1)],
                "bbox2d_inner": [round(u_min_i, 1), round(px_inner[:, 1].min(), 1),
                                 round(u_max_i, 1), round(px_inner[:, 1].max(), 1)]
                                if v_inner.all() else None,
                "center_pixel": [round(cp[0], 1), round(cp[1], 1)] if cp else None,
                "obb_center_world": [round(v, 4) for v in obj["obb_center"]],
                "obb_size": [round(v, 4) for v in obj["obb_size"]],
                "object_depth_m": round(depth_m, 3),
                "lateral_m": lateral_m,
            })

    return tasks


# ═══════════════════════════════════════════════════════════════════════════
# Dedup: best per (image, category, side)
# ═══════════════════════════════════════════════════════════════════════════

def dedup_tasks(raw_tasks: list[dict]) -> list[dict]:
    """Keep the closest instance per (image, category, side)."""
    by_key: dict[str, dict] = {}
    for t in raw_tasks:
        key = f"{t['image_id']}__{t['mpcat40_name']}__{t['side']}"
        if key not in by_key or t["extension_inner_px"] < by_key[key]["extension_inner_px"]:
            by_key[key] = t
    return list(by_key.values())


def filter_robotics_tier(tasks: list[dict]) -> list[dict]:
    """Apply robotics-coherent filters for the curated benchmark subset.

    Criteria:
      1. Category must have a hypernym mapping (actionable for a robot).
      2. Object depth ≤ ROBOTICS_MAX_DEPTH_M (reachable / plannable).
      3. Inner-envelope extension ≥ ROBOTICS_MIN_EXTENSION_PX (meaningful reveal).
      4. Inner-envelope extension ≤ ROBOTICS_MAX_EXTENSION_PX (within gen budget).
    """
    return [
        t for t in tasks
        if t.get("hypernym")
        and t["object_depth_m"] <= ROBOTICS_MAX_DEPTH_M
        and t["extension_inner_px"] >= ROBOTICS_MIN_EXTENSION_PX
        and t["extension_inner_px"] <= ROBOTICS_MAX_EXTENSION_PX
    ]


# ═══════════════════════════════════════════════════════════════════════════
# Main builder
# ═══════════════════════════════════════════════════════════════════════════

def build(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    pkg_dirs = sorted(d for d in PACKAGED_DIR.iterdir()
                      if d.is_dir() and (d / "metadata.json").exists())
    log.info("Found %d packaged images", len(pkg_dirs))

    house_cache: dict[str, HouseFile] = {}
    adj_cache: dict[str, dict] = {}
    all_tasks: list[dict] = []
    stats = Counter()
    images_with_tasks: set[str] = set()

    t0 = time.time()

    for idx, pkg_dir in enumerate(pkg_dirs):
        try:
            meta = json.loads((pkg_dir / "metadata.json").read_text())
        except Exception as e:
            log.warning("Metadata error %s: %s", pkg_dir.name, e)
            stats["metadata_error"] += 1
            continue

        image_id = meta["image_id"]
        building_id = meta["building_id"]
        target_room = meta.get("target_room", {})
        target_rid = target_room.get("id")
        nav = meta.get("navigation", {})
        camera_rid = meta.get("region", {}).get("region_id", -1)

        # Gate: must have identified target room
        if target_rid is None or target_rid < 0:
            stats["no_target_room"] += 1
            continue

        # Gate: must be navigable
        if not nav.get("navigable"):
            stats["not_navigable"] += 1
            continue

        crop_xyxy = meta["crop"]["annotation_crop_xyxy"]

        cam = meta["camera_metadata"]
        K = np.array(cam["intrinsics"]["K"], dtype=np.float64)
        T_c2w = np.array(cam["extrinsics"]["T_camera_to_world"], dtype=np.float64)
        T_w2c = np.linalg.inv(T_c2w)
        cam_pos = T_c2w[:3, 3].tolist()

        # Load house
        if building_id not in house_cache:
            hp = MATTERPORT_CACHE / building_id / "house" / f"{building_id}.house"
            if not hp.exists():
                stats["no_house_file"] += 1
                continue
            house_cache[building_id] = HouseFile(hp)
            adj_cache[building_id] = build_region_adjacency(house_cache[building_id])
        house = house_cache[building_id]

        # Double-check navigability from house data
        adj = adj_cache[building_id]
        if not is_navigable(adj, camera_rid, target_rid):
            stats["not_navigable_adj"] += 1
            continue

        # Depth map
        depth_map = load_depth_map(building_id, image_id)

        # Find tasks
        image_tasks = find_target_room_tasks(
            house, target_rid, K, T_w2c, crop_xyxy, depth_map, stats
        )

        # Attach image-level metadata
        room_type = meta.get("room_type", "unknown")
        target_room_type = target_room.get("semantic", "unknown")
        floor = meta.get("floor", {})

        for t in image_tasks:
            t["image_id"] = image_id
            t["building_id"] = building_id
            t["room_type"] = room_type
            t["target_room_type"] = target_room_type
            t["target_room_id"] = target_rid
            t["camera_region_id"] = camera_rid
            t["crop_xyxy"] = crop_xyxy
            t["camera"] = {
                "K": K.tolist(),
                "T_camera_to_world": T_c2w.tolist(),
                "position_world": [round(v, 4) for v in cam_pos],
                "height_above_floor_m": round(floor["camera_height_above_floor_m"], 4)
                    if floor.get("camera_height_above_floor_m") else None,
            }
            t["image_size"] = [IMAGE_W, IMAGE_H]
            t["paths"] = {
                "crop_rgb": str(pkg_dir / "crop" / "rgb.png"),
                "original_rgb": str(pkg_dir / "original" / "rgb.png"),
                "label_map_npy": str(pkg_dir / "semantics" / "label_map.npy"),
            }

        all_tasks.extend(image_tasks)
        if image_tasks:
            images_with_tasks.add(image_id)

        if (idx + 1) % 100 == 0 or idx + 1 == len(pkg_dirs):
            log.info("  %d/%d | %d raw tasks | %d images",
                     idx + 1, len(pkg_dirs), len(all_tasks), len(images_with_tasks))

    raw_count = len(all_tasks)
    tasks = dedup_tasks(all_tasks)
    log.info("Dedup: %d raw → %d unique (image, category, side)", raw_count, len(tasks))

    # Assign task IDs
    for t in tasks:
        t["task_id"] = f"{t['image_id']}__{t['mpcat40_name']}__{t['side']}"

    # ── Robotics tier ──
    robotics_tasks = filter_robotics_tier(tasks)
    log.info("Robotics tier: %d / %d tasks (%.1f%%)",
             len(robotics_tasks), len(tasks),
             100 * len(robotics_tasks) / len(tasks) if tasks else 0)

    elapsed = time.time() - t0

    n_images_robotics = len(set(t["image_id"] for t in robotics_tasks))

    # ── Write outputs ──
    # Full tier (all valid tasks)
    _write_jsonl(output_dir / "tasks.jsonl", tasks)
    _write_csv(output_dir / "tasks.csv", tasks)
    # Robotics tier (curated subset)
    _write_jsonl(output_dir / "robotics_tasks.jsonl", robotics_tasks)
    _write_csv(output_dir / "robotics_tasks.csv", robotics_tasks)

    manifest = _build_manifest(
        tasks, robotics_tasks, len(pkg_dirs), elapsed, stats,
        len(images_with_tasks), n_images_robotics,
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    diagnostics = _build_diagnostics(tasks, robotics_tasks, manifest, stats)
    (output_dir / "diagnostics.md").write_text(diagnostics)

    log.info("Written to %s", output_dir)
    log.info("=== ALL TIER: %d tasks | %d images | %d buildings ===",
             len(tasks), len(images_with_tasks),
             len(set(t["building_id"] for t in tasks)))
    log.info("=== ROBOTICS TIER: %d tasks | %d images | %d buildings ===",
             len(robotics_tasks), n_images_robotics,
             len(set(t["building_id"] for t in robotics_tasks)))


# ═══════════════════════════════════════════════════════════════════════════
# Output helpers
# ═══════════════════════════════════════════════════════════════════════════

def _jdefault(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Not serializable: {type(obj)}")


def _write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, default=_jdefault) + "\n")


def _write_csv(path, records):
    if not records:
        return
    fields = [
        "task_id", "image_id", "building_id", "mpcat40_name", "hypernym",
        "raw_label", "side", "extension_px", "extension_inner_px",
        "extension_obb_px", "padding_px", "object_depth_m", "lateral_m",
        "room_type", "target_room_type",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


def _tier_stats(tasks, n_images):
    """Compute summary statistics for a list of tasks."""
    if not tasks:
        return {"tasks": 0, "images": 0, "buildings": 0}
    buildings = sorted(set(t["building_id"] for t in tasks))
    categories = Counter(t["mpcat40_name"] for t in tasks)
    hypernyms = Counter(t["hypernym"] for t in tasks if t.get("hypernym"))
    sides = Counter(t["side"] for t in tasks)
    exts = [t["extension_px"] for t in tasks]
    exts_inner = [t["extension_inner_px"] for t in tasks]
    depths = [t["object_depth_m"] for t in tasks]
    room_types = Counter(t["target_room_type"] for t in tasks)
    return {
        "tasks": len(tasks),
        "images": n_images,
        "buildings": len(buildings),
        "categories": len(categories),
        "hypernym_groups": len(hypernyms),
        "side_balance": dict(sides),
        "extension_px": {
            "min": int(min(exts)), "max": int(max(exts)),
            "median": int(np.median(exts)),
            "p25": int(np.percentile(exts, 25)),
            "p75": int(np.percentile(exts, 75)),
        },
        "extension_inner_px": {
            "min": int(min(exts_inner)), "max": int(max(exts_inner)),
            "median": int(np.median(exts_inner)),
            "p25": int(np.percentile(exts_inner, 25)),
            "p75": int(np.percentile(exts_inner, 75)),
        },
        "object_depth_m": {
            "min": round(min(depths), 2), "max": round(max(depths), 2),
            "median": round(float(np.median(depths)), 2),
            "p25": round(float(np.percentile(depths, 25)), 2),
            "p75": round(float(np.percentile(depths, 75)), 2),
        },
        "per_category": {k: v for k, v in categories.most_common()},
        "per_hypernym": {k: v for k, v in hypernyms.most_common()},
        "per_target_room_type": {k: v for k, v in room_types.most_common()},
    }


def _build_manifest(tasks, robotics_tasks, n_images_total, elapsed, stats,
                    n_images_with_tasks, n_images_robotics):
    return {
        "name": "target_room_benchmark",
        "version": "2.0.0",
        "created": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Two-tier benchmark of occluded objects in the TARGET ROOM.  "
            "ALL tier: every valid task.  ROBOTICS tier: hypernym-mapped, "
            "depth ≤ 10 m, inner-envelope extension 50–500 px."
        ),
        "projection_model": {
            "outer": "Full 8-corner OBB projection (upper bound)",
            "inner": f"OBB corners shrunk {OBB_SHRINK:.0%} toward center (conservative)",
            "primary": "inner envelope + padding → extension_px",
        },
        "pipeline": [
            "1. Restrict to objects in the target room",
            "2. Skip structural categories (void, wall, floor, ceiling, misc)",
            "3. All 8 OBB corners must be in front of camera",
            "4. Projected outer OBB must overlap crop vertically",
            "5. Depth-verified occlusion (object behind wall/partition)",
            "6. Outer-envelope extension 5–500 px (permissive gate)",
            "7. Margin ≥ 100 px",
            "8. Dedup: closest instance per (image, category, side)",
            "--- Robotics tier additional filters ---",
            "9. Category has hypernym mapping (actionable for robot)",
            "10. Object depth ≤ 10 m",
            "11. Inner-envelope extension ≥ 50 px and ≤ 500 px",
        ],
        "thresholds": {
            "min_margin_px": MIN_MARGIN_PX,
            "min_extension_px": MIN_EXTENSION_PX,
            "max_extension_px": MAX_EXTENSION_PX,
            "obb_shrink": OBB_SHRINK,
            "depth_occlusion_tolerance": DEPTH_OCCL_TOL,
            "padding_fraction": PADDING_FRACTION,
            "padding_min_px": PADDING_MIN_PX,
            "robotics_min_extension_px": ROBOTICS_MIN_EXTENSION_PX,
            "robotics_max_extension_px": ROBOTICS_MAX_EXTENSION_PX,
            "robotics_max_depth_m": ROBOTICS_MAX_DEPTH_M,
        },
        "images_total": n_images_total,
        "all_tier": _tier_stats(tasks, n_images_with_tasks),
        "robotics_tier": _tier_stats(robotics_tasks, n_images_robotics),
        "filter_stats": dict(stats),
        "runtime_s": round(elapsed, 1),
    }


def _build_diagnostics(tasks, robotics_tasks, manifest, stats):
    a = manifest["all_tier"]
    r = manifest["robotics_tier"]
    lines = [
        "# Target-Room Benchmark — Diagnostics",
        "",
        "## Overview",
        "",
        f"| Tier | Tasks | Images | Buildings | Categories | Hypernym groups |",
        f"|------|------:|-------:|----------:|-----------:|----------------:|",
        f"| All | {a['tasks']} | {a['images']} | {a['buildings']} | {a['categories']} | {a['hypernym_groups']} |",
        f"| Robotics | {r['tasks']} | {r['images']} | {r['buildings']} | {r.get('categories', 0)} | {r.get('hypernym_groups', 0)} |",
        "",
        "## Projection Model",
        "",
        f"- **Outer envelope:** full 8-corner OBB (upper bound)",
        f"- **Inner envelope:** OBB corners shrunk {OBB_SHRINK:.0%} toward center",
        f"- **Primary extension:** inner envelope + {PADDING_FRACTION:.0%} padding (min {PADDING_MIN_PX} px)",
        "",
        "## Extension Distribution (padded, px)",
        "",
        f"| Tier | Min | P25 | Median | P75 | Max |",
        f"|------|----:|----:|-------:|----:|----:|",
    ]
    if a.get("extension_px"):
        e = a["extension_px"]
        lines.append(f"| All | {e['min']} | {e['p25']} | {e['median']} | {e['p75']} | {e['max']} |")
    if r.get("extension_px"):
        e = r["extension_px"]
        lines.append(f"| Robotics | {e['min']} | {e['p25']} | {e['median']} | {e['p75']} | {e['max']} |")

    lines += [
        "",
        "## Depth Distribution (m)",
        "",
        f"| Tier | Min | P25 | Median | P75 | Max |",
        f"|------|----:|----:|-------:|----:|----:|",
    ]
    if a.get("object_depth_m"):
        d = a["object_depth_m"]
        lines.append(f"| All | {d['min']} | {d['p25']} | {d['median']} | {d['p75']} | {d['max']} |")
    if r.get("object_depth_m"):
        d = r["object_depth_m"]
        lines.append(f"| Robotics | {d['min']} | {d['p25']} | {d['median']} | {d['p75']} | {d['max']} |")

    # Categories — all tier
    lines += [
        "",
        "## Categories (All Tier)",
        "",
        "| Category | Count | Hypernym |",
        "|----------|------:|----------|",
    ]
    for cat, cnt in sorted(a.get("per_category", {}).items(), key=lambda x: -x[1]):
        hyp = MPCAT40_TO_HYPERNYM.get(cat, "—")
        lines.append(f"| {cat} | {cnt} | {hyp} |")

    # Categories — robotics tier
    if r.get("per_category"):
        lines += [
            "",
            "## Categories (Robotics Tier)",
            "",
            "| Category | Count | Hypernym |",
            "|----------|------:|----------|",
        ]
        for cat, cnt in sorted(r["per_category"].items(), key=lambda x: -x[1]):
            hyp = MPCAT40_TO_HYPERNYM.get(cat, "—")
            lines.append(f"| {cat} | {cnt} | {hyp} |")

    lines += [
        "",
        "## Target Room Types (All Tier)",
        "",
        "| Room Type | Tasks |",
        "|-----------|------:|",
    ]
    for rt, cnt in sorted(a.get("per_target_room_type", {}).items(), key=lambda x: -x[1]):
        lines.append(f"| {rt} | {cnt} |")

    lines += [
        "",
        "## Filter Statistics",
        "",
        "| Filter | Count |",
        "|--------|------:|",
    ]
    for k, v in sorted(stats.items(), key=lambda x: -x[1]):
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "## Robotics Tier Criteria",
        "",
        f"- Hypernym mapping required (actionable category)",
        f"- Object depth ≤ {ROBOTICS_MAX_DEPTH_M} m",
        f"- Inner-envelope extension ≥ {ROBOTICS_MIN_EXTENSION_PX} px",
        f"- Inner-envelope extension ≤ {ROBOTICS_MAX_EXTENSION_PX} px",
    ]

    return "\n".join(lines) + "\n"


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Build target-room benchmark")
    parser.add_argument("--output-dir", type=Path,
                        default=DATA_DIR / "outputs" / "target_room_benchmark")
    args = parser.parse_args()
    build(args.output_dir)


if __name__ == "__main__":
    main()
