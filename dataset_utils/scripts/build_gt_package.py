#!/usr/bin/env python3
"""Build ground-truth packages for all 457 accepted doorway crops.

For each accepted image this script produces a self-contained directory under
``data/packaged/{image_id}/`` with:

Phase 1 — Metadata & layout
    metadata.json           camera pose, intrinsics, crop box, region info
    original/rgb.png        symlink → data/images/{file}.png
    crop/rgb.png            cropped doorway region

Phase 2 — Semantic label map (mesh raycasting)
    semantics/label_map.npy           (H, W) uint8 mpcat40 labels
    semantics/crop_label_map.npy      (crop_h, crop_w) uint8
    semantics/visible_labels.json     {label_name: pixel_count}
    semantics/crop_visible_labels.json

Phase 3 — Target room identification
    Raycasts the crop-centre ray into house region AABBs to find the room
    the doorway opens into (the *target* room, distinct from the camera's room).

Phase 4 — Navigation graph & floor continuity
    Builds a region adjacency graph from the .house file (bbox overlap +
    shared level).  Checks whether a walkable path exists from the camera's
    region to the target region.

Phase 5 — Target room object inventory
    Enumerates mpcat40 objects in the target region from the .house O records,
    maps them to the 10-hypernym vocabulary, and records which are potentially
    reachable via horizontal (left/right) expansion of the crop.

Phase 6 — Floor plane (analytical from .house region bbox)
    floor/floor.json        analytical floor from region bbox_min.z

Usage:
    cd crop_selector
    conda run -n flux-fill-outpaint python scripts/build_gt_package.py [--limit N] [--building BID]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_REPO / "src"))

DATA_DIR = _REPO / "data"
CACHE_DIR = DATA_DIR / "matterport_cache"
MANIFEST_DIR = DATA_DIR / "manifests"
PACKAGED_DIR = DATA_DIR / "packaged"
IMAGES_DIR = DATA_DIR / "images"

from crop_selector.config import load_config

_CFG = load_config()
IMAGE_W = _CFG.get("image", {}).get("width", 1280)
IMAGE_H = _CFG.get("image", {}).get("height", 1024)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("build_gt_package")

# ---------------------------------------------------------------------------
# mpcat40 label names (standard 41-class Matterport taxonomy)
# ---------------------------------------------------------------------------
MPCAT40_NAMES = {
    0: "void", 1: "wall", 2: "floor", 3: "chair", 4: "door",
    5: "table", 6: "picture", 7: "cabinet", 8: "cushion", 9: "window",
    10: "sofa", 11: "bed", 12: "curtain", 13: "chest_of_drawers",
    14: "plant", 15: "sink", 16: "stairs", 17: "ceiling", 18: "toilet",
    19: "stool", 20: "towel", 21: "mirror", 22: "tv_monitor", 23: "shower",
    24: "column", 25: "bathtub", 26: "counter", 27: "fireplace",
    28: "lighting", 29: "beam", 30: "railing", 31: "shelving", 32: "blinds",
    33: "gym_equipment", 34: "seating", 35: "clothes", 36: "objects",
    37: "misc", 38: "appliances", 39: "unlabeled", 40: "void",
}
MPCAT40_IDX_BY_NAME = {v: k for k, v in MPCAT40_NAMES.items() if k < 40}

# Region single-char code → human label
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

# ---------------------------------------------------------------------------
# Hypernym targets (inline to avoid import issues)
# ---------------------------------------------------------------------------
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
# Phase 0: Data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_accepted_crops() -> list[dict]:
    """Load the 457 accepted crop annotations."""
    path = DATA_DIR / "crop_annotations.json"
    return json.loads(path.read_text())


def load_manifest(building_id: str) -> dict:
    """Load a building manifest JSON."""
    idx = json.loads((MANIFEST_DIR / "index.json").read_text())
    info = idx["buildings"][building_id]
    return json.loads((MANIFEST_DIR / info["manifest"]).read_text())


def load_final_dataset() -> dict[str, dict]:
    """Load FINAL_DATASET.json keyed by image filename."""
    ds = json.loads((DATA_DIR / "metadata" / "FINAL_DATASET.json").read_text())
    return {img["image"]: img for img in ds["images"]}


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1: House file parsing (lightweight, no mesh)
# ═══════════════════════════════════════════════════════════════════════════

def parse_house_file(house_path: Path) -> dict:
    """Parse a .house file into structured data.

    Returns dict with: categories, regions, panoramas, objects, levels.
    """
    categories = {}   # mapping_index → {raw_label, mpcat40_index, mpcat40_name}
    regions = []
    panoramas = []
    objects = []
    levels = []

    with open(house_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            tag = parts[0]

            if tag == "C" and len(parts) >= 6:
                # C idx mapping_index raw_label mpcat40_index mpcat40_name ...
                mi = int(parts[2])
                categories[mi] = {
                    "raw_label": parts[3],
                    "mpcat40_index": int(parts[4]),
                    "mpcat40_name": parts[5] if len(parts) > 5 else parts[3],
                }

            elif tag == "R" and len(parts) >= 14:
                # R id level_id _ _ label cx cy cz x0 y0 z0 x1 y1 z1 ...
                regions.append({
                    "id": int(parts[1]),
                    "level_id": int(parts[2]),
                    "label": parts[5],
                    "center": [float(parts[6]), float(parts[7]), float(parts[8])],
                    "bbox_min": [float(parts[9]), float(parts[10]), float(parts[11])],
                    "bbox_max": [float(parts[12]), float(parts[13]), float(parts[14])],
                })

            elif tag == "P" and len(parts) >= 8:
                # P uuid index region_index level_index px py pz ...
                panoramas.append({
                    "viewpoint_uuid": parts[1],
                    "index": int(parts[2]),
                    "region_index": int(parts[3]),
                    "level_index": int(parts[4]),
                    "position": [float(parts[5]), float(parts[6]), float(parts[7])],
                })

            elif tag == "O" and len(parts) >= 14:
                # O id level_id category_index cx cy cz ...
                objects.append({
                    "id": int(parts[1]),
                    "level_id": int(parts[2]),
                    "category_index": int(parts[3]),
                    "center": [float(parts[4]), float(parts[5]), float(parts[6])],
                })

            elif tag == "L":
                levels.append({"id": int(parts[1])})

    # Map objects to mpcat40 names
    for obj in objects:
        ci = obj["category_index"]
        cat = categories.get(ci)
        if cat:
            obj["mpcat40_name"] = cat["mpcat40_name"]
            obj["mpcat40_index"] = cat["mpcat40_index"]
        else:
            obj["mpcat40_name"] = "void"
            obj["mpcat40_index"] = 0

    return {
        "categories": categories,
        "regions": regions,
        "panoramas": panoramas,
        "objects": objects,
        "levels": levels,
    }


def assign_objects_to_regions(house: dict):
    """For each object, determine which region it belongs to (point-in-bbox)."""
    for obj in house["objects"]:
        obj["region_id"] = -1
        ox, oy, oz = obj["center"]
        for r in house["regions"]:
            bmin, bmax = r["bbox_min"], r["bbox_max"]
            if (bmin[0] <= ox <= bmax[0] and
                bmin[1] <= oy <= bmax[1] and
                bmin[2] <= oz <= bmax[2]):
                obj["region_id"] = r["id"]
                break


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2: Mesh loading + semantic face labels
# ═══════════════════════════════════════════════════════════════════════════

def load_building_mesh(building_id: str, house_categories: dict):
    """Load building mesh and build per-face mpcat40 label array.

    Returns (vertices, faces, face_labels, raycasting_scene) or None.
    Uses Open3D for mesh I/O and raycasting scene construction.
    """
    import open3d as o3d

    bld_dir = CACHE_DIR / building_id / "house"
    ply_path = bld_dir / f"{building_id}.ply"
    semseg_path = bld_dir / f"{building_id}.semseg.json"
    fsegs_path = bld_dir / f"{building_id}.fsegs.json"

    for p in [ply_path, semseg_path, fsegs_path]:
        if not p.exists():
            log.warning("Missing %s", p)
            return None

    log.info("  Loading mesh %s ...", ply_path.name)
    t0 = time.time()
    mesh = o3d.io.read_triangle_mesh(str(ply_path))
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    log.info("    %d verts, %d faces (%.1fs)", len(verts), len(faces), time.time() - t0)

    # Load segmentation
    log.info("  Loading segmentation data ...")
    t0 = time.time()
    semseg = json.loads(semseg_path.read_text())
    fsegs = json.loads(fsegs_path.read_text())
    seg_indices = np.array(fsegs["segIndices"], dtype=np.int32)
    log.info("    Loaded in %.1fs", time.time() - t0)

    # Build segment → mpcat40 mapping
    # mapping_index in .house C records → mpcat40_index
    cat_by_mi = {mi: cat["mpcat40_index"] for mi, cat in house_categories.items()}

    max_seg = int(seg_indices.max()) + 1 if len(seg_indices) > 0 else 1
    seg_to_mpcat = np.zeros(max_seg + 1, dtype=np.uint8)
    for sg in semseg.get("segGroups", []):
        li = sg.get("label_index", 0)
        mpcat_idx = cat_by_mi.get(li, 0)
        for sid in sg.get("segments", []):
            if sid <= max_seg:
                seg_to_mpcat[sid] = mpcat_idx

    # Vectorised face → mpcat40 label
    n_faces = len(faces)
    n_segs = len(seg_indices)
    n = min(n_faces, n_segs)
    face_labels = np.zeros(n_faces, dtype=np.uint8)
    face_labels[:n] = seg_to_mpcat[seg_indices[:n]]

    # Build Open3D RaycastingScene
    log.info("  Building raycasting BVH ...")
    t0 = time.time()
    scene = o3d.t.geometry.RaycastingScene()
    verts_t = o3d.core.Tensor(verts, dtype=o3d.core.float32)
    faces_t = o3d.core.Tensor(faces.astype(np.uint32), dtype=o3d.core.uint32)
    scene.add_triangles(verts_t, faces_t)
    log.info("    BVH built in %.1fs", time.time() - t0)

    return {
        "verts": verts,
        "faces": faces,
        "face_labels": face_labels,
        "scene": scene,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2b: Semantic label map rendering
# ═══════════════════════════════════════════════════════════════════════════

def generate_camera_rays(K: np.ndarray, T_c2w: np.ndarray) -> np.ndarray:
    """Generate rays for all pixels in the image.

    Args:
        K: 3×3 intrinsic matrix
        T_c2w: 4×4 camera-to-world matrix

    Returns:
        (H*W, 6) float32 array of [ox, oy, oz, dx, dy, dz] rays.
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    R = T_c2w[:3, :3]  # rotation
    t = T_c2w[:3, 3]   # translation (camera position in world)

    # Pixel grid
    u = np.arange(IMAGE_W, dtype=np.float32) + 0.5
    v = np.arange(IMAGE_H, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(u, v)  # (H, W)

    # Back-project to camera frame (OpenCV: +Z forward)
    d_cam = np.stack([
        (uu - cx) / fx,
        (vv - cy) / fy,
        np.ones_like(uu),
    ], axis=-1)  # (H, W, 3)

    # Rotate to world frame
    d_world = d_cam @ R.T  # (H, W, 3)
    # Normalise
    norms = np.linalg.norm(d_world, axis=-1, keepdims=True)
    d_world /= norms

    # Flatten
    d_flat = d_world.reshape(-1, 3).astype(np.float32)
    o_flat = np.broadcast_to(t.astype(np.float32), d_flat.shape).copy()

    rays = np.concatenate([o_flat, d_flat], axis=1)  # (H*W, 6)
    return rays


def render_label_map(mesh_data: dict, K: np.ndarray, T_c2w: np.ndarray) -> np.ndarray:
    """Render semantic label map by raycasting from camera into mesh.

    Returns (H, W) uint8 array of mpcat40 label indices.
    """
    import open3d as o3d

    scene = mesh_data["scene"]
    face_labels = mesh_data["face_labels"]

    rays = generate_camera_rays(K, T_c2w)
    rays_tensor = o3d.core.Tensor(rays, dtype=o3d.core.float32)

    result = scene.cast_rays(rays_tensor)
    prim_ids = result["primitive_ids"].numpy().astype(np.int64)  # (H*W,)

    # Map face IDs to mpcat40 labels
    label_map = np.zeros(IMAGE_H * IMAGE_W, dtype=np.uint8)
    valid = prim_ids != scene.INVALID_ID
    # Clamp to valid range
    valid_ids = prim_ids[valid]
    valid_ids = np.clip(valid_ids, 0, len(face_labels) - 1)
    label_map[valid] = face_labels[valid_ids]

    return label_map.reshape(IMAGE_H, IMAGE_W)


# ═══════════════════════════════════════════════════════════════════════════
# Phase 3: Target room identification (ray–AABB)
# ═══════════════════════════════════════════════════════════════════════════

def ray_aabb_intersect(origin, direction, bbox_min, bbox_max):
    """Ray–AABB intersection (slab method). Returns entry t or None."""
    inv = np.where(np.abs(direction) > 1e-12, 1.0 / direction, np.inf)
    t1 = (np.array(bbox_min) - origin) * inv
    t2 = (np.array(bbox_max) - origin) * inv
    t_entry = float(np.max(np.minimum(t1, t2)))
    t_exit = float(np.min(np.maximum(t1, t2)))
    if t_exit < 0 or t_entry > t_exit:
        return None
    return t_entry


def find_target_region(
    house: dict,
    origin: np.ndarray,
    direction: np.ndarray,
    camera_region_id: int,
) -> Optional[dict]:
    """Cast crop-centre ray and find first region AABB beyond camera's room."""
    best_t = float("inf")
    best_region = None

    for r in house["regions"]:
        t = ray_aabb_intersect(origin, direction, r["bbox_min"], r["bbox_max"])
        if t is None or t < 0.05:
            continue
        if r["id"] == camera_region_id and t < 0.5:
            continue
        if t < best_t:
            best_t = t
            best_region = r

    return best_region


def compute_crop_centre_ray(crop_xyxy, K, T_c2w):
    """Back-project crop centre to world-frame ray."""
    x0, y0, x1, y1 = crop_xyxy
    ux = (x0 + x1) / 2.0
    uy = (y0 + y1) / 2.0
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    d_cam = np.array([(ux - cx) / fx, (uy - cy) / fy, 1.0])
    d_cam /= np.linalg.norm(d_cam)
    R = T_c2w[:3, :3]
    origin = T_c2w[:3, 3]
    direction = R @ d_cam
    direction /= np.linalg.norm(direction)
    return origin, direction


# ═══════════════════════════════════════════════════════════════════════════
# Phase 4: Navigation graph (region adjacency + floor continuity)
# ═══════════════════════════════════════════════════════════════════════════

def build_region_adjacency(house: dict, margin: float = 0.5) -> dict[int, set[int]]:
    """Build adjacency graph from region bbox overlap on same level.

    Two regions are adjacent if their XY bounding boxes overlap (with margin)
    and they are on the same level.
    """
    regions = house["regions"]
    adj = defaultdict(set)

    for i, ra in enumerate(regions):
        for j, rb in enumerate(regions):
            if i >= j:
                continue
            # Same level check
            if ra["level_id"] != rb["level_id"]:
                continue
            # XY bbox overlap with margin
            a_min = ra["bbox_min"]
            a_max = ra["bbox_max"]
            b_min = rb["bbox_min"]
            b_max = rb["bbox_max"]
            if (a_min[0] - margin <= b_max[0] and a_max[0] + margin >= b_min[0] and
                a_min[1] - margin <= b_max[1] and a_max[1] + margin >= b_min[1]):
                adj[ra["id"]].add(rb["id"])
                adj[rb["id"]].add(ra["id"])

    return dict(adj)


def find_path_bfs(adj: dict[int, set[int]], start: int, goal: int) -> Optional[list[int]]:
    """BFS shortest path from start to goal region. Returns path or None."""
    if start == goal:
        return [start]
    visited = {start}
    queue = [(start, [start])]
    while queue:
        current, path = queue.pop(0)
        for neighbor in adj.get(current, []):
            if neighbor == goal:
                return path + [neighbor]
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Phase 5: Target room object inventory
# ═══════════════════════════════════════════════════════════════════════════

def get_region_objects(house: dict, region_id: int) -> list[dict]:
    """Get all objects in a region, mapped to hypernyms where possible."""
    objs = [o for o in house["objects"] if o.get("region_id") == region_id]
    for o in objs:
        o["hypernym"] = MPCAT40_TO_HYPERNYM.get(o["mpcat40_name"])
    return objs


def get_region_hypernyms(house: dict, region_id: int) -> set[str]:
    """Get set of hypernym categories available in a region."""
    objs = get_region_objects(house, region_id)
    return {o["hypernym"] for o in objs if o.get("hypernym")}


# ═══════════════════════════════════════════════════════════════════════════
# Phase 6: Floor plane (analytical)
# ═══════════════════════════════════════════════════════════════════════════

def compute_analytical_floor(region: dict, T_c2w: np.ndarray) -> dict:
    """Compute floor plane analytically from region bbox_min.z."""
    floor_z = region["bbox_min"][2]
    cam_pos = T_c2w[:3, 3]
    camera_height = cam_pos[2] - floor_z

    # Floor normal in world = [0, 0, 1] (Z-up in Matterport)
    # Transform to camera frame
    T_w2c = np.linalg.inv(T_c2w)
    R_wc = T_w2c[:3, :3]
    normal_world = np.array([0.0, 0.0, 1.0])
    normal_cam = R_wc @ normal_world
    # In camera frame, offset = distance from camera to floor along normal
    d = -np.dot(normal_cam, T_w2c[:3, :3] @ np.array([0, 0, floor_z]) + T_w2c[:3, 3])

    return {
        "source": "analytical_house_geometry",
        "world_floor": {
            "floor_z": float(floor_z),
            "normal_world": [0.0, 0.0, 1.0],
            "region_id": region["id"],
            "region_label": region["label"],
            "region_level": region["level_id"],
        },
        "analytical_plane_camera": {
            "normal": normal_cam.tolist(),
            "offset_d": float(d),
        },
        "quality": {
            "camera_height_above_floor_m": float(camera_height),
            "camera_position_world": cam_pos.tolist(),
            "method": "analytical (no fitting)",
        },
    }


# ═══════════════════════════════════════════════════════════════════════════
# Label counting helpers
# ═══════════════════════════════════════════════════════════════════════════

def count_labels(label_map: np.ndarray) -> dict[str, int]:
    """Count pixels per mpcat40 label name."""
    unique, counts = np.unique(label_map, return_counts=True)
    result = {}
    for idx, cnt in zip(unique, counts):
        name = MPCAT40_NAMES.get(int(idx), f"unknown_{idx}")
        if name not in ("void", "unlabeled") and cnt > 0:
            result[name] = int(cnt)
    return dict(sorted(result.items(), key=lambda x: -x[1]))


# ═══════════════════════════════════════════════════════════════════════════
# Main packaging function (per image)
# ═══════════════════════════════════════════════════════════════════════════

def package_one_image(
    crop_entry: dict,
    manifest_image: dict,
    house: dict,
    mesh_data: Optional[dict],
    region_adj: dict[int, set[int]],
    final_ds_entry: Optional[dict],
    packaged_dir: Path = PACKAGED_DIR,
) -> dict:
    """Package all GT data for a single accepted image.

    Returns a summary dict for corpus-level aggregation.
    """
    image_id = crop_entry["image_id"]
    building_id = crop_entry["building_id"]
    filename = crop_entry["file"]
    crop_xyxy = crop_entry["crop_xyxy"]
    x0, y0, x1, y1 = crop_xyxy

    # Output directory
    out_dir = packaged_dir / image_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Camera data from manifest
    intr = manifest_image["intrinsics"]
    K = np.array([
        [intr["fx"], 0.0, intr["cx"]],
        [0.0, intr["fy"], intr["cy"]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    T_c2w = np.array(manifest_image["pose_c2w"], dtype=np.float64)
    region_index = manifest_image.get("region_index", -1)
    region_label = manifest_image.get("region_label", "?")
    pano_pos = manifest_image.get("panorama_position")
    room_type = manifest_image.get("predicted_room", "unknown")
    if final_ds_entry:
        room_type = final_ds_entry.get("room_type", room_type)

    # Find camera region from house
    camera_region = None
    for r in house["regions"]:
        if r["id"] == region_index:
            camera_region = r
            break
    if camera_region is None and region_index >= 0:
        # Fallback: find region containing panorama position
        if pano_pos:
            for r in house["regions"]:
                bmin, bmax = r["bbox_min"], r["bbox_max"]
                if (bmin[0] <= pano_pos[0] <= bmax[0] and
                    bmin[1] <= pano_pos[1] <= bmax[1] and
                    bmin[2] <= pano_pos[2] <= bmax[2]):
                    camera_region = r
                    region_index = r["id"]
                    break

    camera_region_semantic = REGION_CODE.get(region_label or "", "unknown")

    # --- Phase 3: Target room identification ---
    origin, direction = compute_crop_centre_ray(crop_xyxy, K, T_c2w)
    target_region = find_target_region(house, origin, direction, region_index)

    target_info = {"id": -1, "label": "?", "semantic": "unknown"}
    if target_region is not None:
        tl = target_region["label"]
        target_info = {
            "id": target_region["id"],
            "label": tl,
            "semantic": REGION_CODE.get(tl, tl),
            "center": target_region["center"],
            "bbox_min": target_region["bbox_min"],
            "bbox_max": target_region["bbox_max"],
        }

    # --- Phase 4: Navigation path ---
    nav_path = None
    navigable = False
    if target_region is not None and region_index >= 0:
        nav_path = find_path_bfs(region_adj, region_index, target_region["id"])
        navigable = nav_path is not None

    # --- Phase 5: Target room objects ---
    target_hypernyms = set()
    target_objects = []
    if target_region is not None:
        target_objects = get_region_objects(house, target_region["id"])
        target_hypernyms = {o["hypernym"] for o in target_objects if o.get("hypernym")}

    # Camera room objects (for comparison)
    camera_hypernyms = set()
    if camera_region is not None:
        camera_hypernyms = get_region_hypernyms(house, camera_region["id"])

    # Adjacent room hypernyms (for extended search)
    adjacent_hypernyms = set()
    adj_region_ids = region_adj.get(target_info["id"], set()) if target_region else set()
    for adj_rid in adj_region_ids:
        adjacent_hypernyms |= get_region_hypernyms(house, adj_rid)

    # --- Phase 2: Render semantic label map ---
    label_map = None
    crop_label_map = None
    visible_labels = {}
    crop_visible_labels = {}
    has_semantics = False

    if mesh_data is not None:
        label_map = render_label_map(mesh_data, K, T_c2w)
        crop_label_map = label_map[y0:y1, x0:x1].copy()
        visible_labels = count_labels(label_map)
        crop_visible_labels = count_labels(crop_label_map)
        has_semantics = True

        # Save semantic data
        sem_dir = out_dir / "semantics"
        sem_dir.mkdir(exist_ok=True)
        np.save(sem_dir / "label_map.npy", label_map)
        np.save(sem_dir / "crop_label_map.npy", crop_label_map)
        (sem_dir / "visible_labels.json").write_text(json.dumps(visible_labels, indent=2))
        (sem_dir / "crop_visible_labels.json").write_text(json.dumps(crop_visible_labels, indent=2))

    # --- Phase 6: Floor plane ---
    floor_data = {}
    if camera_region is not None:
        floor_data = compute_analytical_floor(camera_region, T_c2w)
    floor_dir = out_dir / "floor"
    floor_dir.mkdir(exist_ok=True)
    if floor_data:
        (floor_dir / "floor.json").write_text(json.dumps(floor_data, indent=2))

    # --- Symlinks and crop image ---
    orig_dir = out_dir / "original"
    orig_dir.mkdir(exist_ok=True)
    orig_link = orig_dir / "rgb.png"
    src_image = IMAGES_DIR / filename
    if not orig_link.exists() and src_image.exists():
        orig_link.symlink_to(src_image.resolve())

    crop_dir = out_dir / "crop"
    crop_dir.mkdir(exist_ok=True)
    crop_rgb_path = crop_dir / "rgb.png"
    if not crop_rgb_path.exists() and src_image.exists():
        from PIL import Image
        img = Image.open(src_image)
        cropped = img.crop((x0, y0, x1, y1))
        cropped.save(crop_rgb_path)

    # --- Metadata ---
    crop_w = x1 - x0
    crop_h = y1 - y0
    hfov = 2.0 * math.degrees(math.atan(crop_w / (2.0 * K[0, 0])))
    vfov = 2.0 * math.degrees(math.atan(crop_h / (2.0 * K[1, 1])))

    metadata = {
        "image_id": image_id,
        "building_id": building_id,
        "viewpoint": manifest_image["viewpoint"],
        "pose_index": manifest_image["pose_index"],
        "room_type": room_type,
        "image_shape": [IMAGE_H, IMAGE_W],

        "camera_metadata": {
            "intrinsics": {
                "K": K.tolist(),
                "fx": intr["fx"], "fy": intr["fy"],
                "cx": intr["cx"], "cy": intr["cy"],
                "width": IMAGE_W, "height": IMAGE_H,
            },
            "extrinsics": {
                "T_camera_to_world": T_c2w.tolist(),
            },
        },

        "crop": {
            "annotation_crop_xyxy": crop_xyxy,
            "annotation_crop_xywh": [x0, y0, crop_w, crop_h],
            "annotation_dimensions": {"width": IMAGE_W, "height": IMAGE_H},
            "crop_area_fraction": round(crop_w * crop_h / (IMAGE_W * IMAGE_H), 4),
            "hfov_deg": round(hfov, 2),
            "vfov_deg": round(vfov, 2),
        },

        "region": {
            "region_id": region_index,
            "region_label": region_label,
            "region_semantic": camera_region_semantic,
        },

        "target_room": {
            **target_info,
            "ray_dir_world": direction.tolist(),
            "camera_pos_world": origin.tolist(),
            "ray_intersected": target_region is not None,
        },

        "navigation": {
            "navigable": navigable,
            "path_length": len(nav_path) if nav_path else -1,
            "path_region_ids": nav_path if nav_path else [],
        },

        "objects": {
            "camera_room_hypernyms": sorted(camera_hypernyms),
            "target_room_hypernyms": sorted(target_hypernyms),
            "target_room_objects": [
                {"mpcat40": o["mpcat40_name"], "hypernym": o.get("hypernym")}
                for o in target_objects
            ],
            "adjacent_room_hypernyms": sorted(adjacent_hypernyms),
        },

        "floor": floor_data.get("quality", {}),

        "has_semantics": has_semantics,
        "paths": {
            "original_rgb": f"original/rgb.png",
            "crop_rgb": f"crop/rgb.png",
            "label_map": "semantics/label_map.npy" if has_semantics else None,
            "crop_label_map": "semantics/crop_label_map.npy" if has_semantics else None,
            "floor": "floor/floor.json" if floor_data else None,
        },
    }

    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    return {
        "image_id": image_id,
        "building_id": building_id,
        "room_type": room_type,
        "target_room": target_info["semantic"],
        "navigable": navigable,
        "nav_path_length": len(nav_path) if nav_path else -1,
        "target_hypernyms": sorted(target_hypernyms),
        "camera_hypernyms": sorted(camera_hypernyms),
        "has_semantics": has_semantics,
        "crop_area_fraction": round(crop_w * crop_h / (IMAGE_W * IMAGE_H), 4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=0, help="Process at most N images (0=all)")
    parser.add_argument("--building", type=str, default=None, help="Process single building")
    parser.add_argument("--skip-semantics", action="store_true",
                        help="Skip mesh raycasting (much faster, no label maps)")
    parser.add_argument("--output-dir", type=Path, default=PACKAGED_DIR)
    args = parser.parse_args()

    packaged_dir = args.output_dir
    packaged_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    log.info("Loading crop annotations and manifests ...")
    crops = load_accepted_crops()
    final_ds = load_final_dataset()
    log.info("  %d accepted crops", len(crops))

    # Group by building
    by_building: dict[str, list[dict]] = defaultdict(list)
    for c in crops:
        if args.building and c["building_id"] != args.building:
            continue
        by_building[c["building_id"]].append(c)

    log.info("  %d buildings to process", len(by_building))

    # Load manifests and house files per building
    idx = json.loads((MANIFEST_DIR / "index.json").read_text())

    total = sum(len(v) for v in by_building.values())
    if args.limit > 0:
        total = min(total, args.limit)
    processed = 0

    all_summaries = []
    stats = Counter()
    t_start = time.time()

    for bi, (bid, crop_list) in enumerate(sorted(by_building.items())):
        if args.limit > 0 and processed >= args.limit:
            break

        log.info("=" * 60)
        log.info("[%d/%d] Building %s (%d crops)", bi + 1, len(by_building), bid, len(crop_list))

        # Load manifest
        info = idx["buildings"].get(bid)
        if not info:
            log.warning("  No manifest for %s", bid)
            stats["no_manifest"] += len(crop_list)
            continue
        manifest = json.loads((MANIFEST_DIR / info["manifest"]).read_text())
        images_by_name = {im["filename"]: im for im in manifest["images"]}

        # Parse house file
        house_path = CACHE_DIR / bid / "house" / f"{bid}.house"
        if not house_path.exists():
            log.warning("  No .house file for %s", bid)
            stats["no_house"] += len(crop_list)
            continue
        house = parse_house_file(house_path)
        assign_objects_to_regions(house)

        # Build region adjacency graph
        region_adj = build_region_adjacency(house)

        # Load mesh + build raycasting scene (expensive)
        mesh_data = None
        if not args.skip_semantics:
            mesh_data = load_building_mesh(bid, house["categories"])
            if mesh_data is None:
                log.warning("  Failed to load mesh for %s", bid)
                stats["no_mesh"] += len(crop_list)

        # Process each crop
        for ci, crop_entry in enumerate(crop_list):
            if args.limit > 0 and processed >= args.limit:
                break

            fname = crop_entry["file"]
            manifest_img = images_by_name.get(fname)
            if manifest_img is None:
                log.warning("  Image %s not in manifest", fname)
                stats["not_in_manifest"] += 1
                continue
            if manifest_img.get("pose_c2w") is None:
                log.warning("  No camera pose for %s", fname)
                stats["no_pose"] += 1
                continue

            final_entry = final_ds.get(fname)

            try:
                summary = package_one_image(
                    crop_entry, manifest_img, house, mesh_data,
                    region_adj, final_entry, packaged_dir,
                )
                all_summaries.append(summary)
                stats["success"] += 1
            except Exception as e:
                log.error("  Error on %s: %s", fname, e, exc_info=True)
                stats["error"] += 1

            processed += 1
            if processed % 20 == 0:
                elapsed = time.time() - t_start
                rate = processed / elapsed if elapsed > 0 else 0
                log.info("  Progress: %d/%d (%.1f img/s)", processed, total, rate)

        # Release mesh data to free memory
        del mesh_data

    # --- Corpus summary ---
    elapsed = time.time() - t_start
    log.info("=" * 60)
    log.info("GT PACKAGING COMPLETE")
    log.info("  Processed: %d images in %.1f min (%.2f img/s)",
             processed, elapsed / 60, processed / elapsed if elapsed > 0 else 0)
    log.info("  Stats: %s", dict(stats))

    # Write summary
    target_room_dist = Counter(s["target_room"] for s in all_summaries)
    navigable_count = sum(1 for s in all_summaries if s["navigable"])
    has_sem_count = sum(1 for s in all_summaries if s["has_semantics"])

    # Hypernym availability in target rooms
    hyp_in_target = Counter()
    for s in all_summaries:
        for h in s["target_hypernyms"]:
            hyp_in_target[h] += 1

    corpus_summary = {
        "total_processed": processed,
        "processing_time_min": round(elapsed / 60, 1),
        "stats": dict(stats),
        "target_room_distribution": dict(target_room_dist.most_common()),
        "navigable_count": navigable_count,
        "navigable_fraction": round(navigable_count / max(1, processed), 3),
        "with_semantics": has_sem_count,
        "hypernym_in_target_room": dict(hyp_in_target.most_common()),
        "mean_nav_path_length": round(
            np.mean([s["nav_path_length"] for s in all_summaries if s["nav_path_length"] > 0]), 2
        ) if any(s["nav_path_length"] > 0 for s in all_summaries) else 0,
    }

    summary_path = packaged_dir / "corpus_summary.json"
    summary_path.write_text(json.dumps(corpus_summary, indent=2))
    log.info("  Summary: %s", summary_path)

    # Write per-image JSONL
    jsonl_path = packaged_dir / "gt_records.jsonl"
    with open(jsonl_path, "w") as f:
        for s in all_summaries:
            f.write(json.dumps(s) + "\n")
    log.info("  Records: %s", jsonl_path)

    # Print key results
    log.info("\n--- Key Results ---")
    log.info("Target room distribution:")
    for room, count in target_room_dist.most_common():
        log.info("  %-15s %4d (%.1f%%)", room, count, 100 * count / max(1, processed))
    log.info("Navigable paths: %d / %d (%.1f%%)", navigable_count, processed,
             100 * navigable_count / max(1, processed))
    log.info("Hypernyms available in target rooms:")
    for hyp, count in hyp_in_target.most_common():
        log.info("  %-20s %4d crops (%.1f%%)", hyp, count, 100 * count / max(1, processed))


if __name__ == "__main__":
    main()
