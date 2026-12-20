#!/usr/bin/env python3
"""Add semantic floor plane and building mesh reference to each packaged image.

For each image:
1. Load the building's semantic mesh (PLY + segmentation data)
2. Transform floor-labeled vertices to camera frame
3. Keep only those VISIBLE in this camera view (z > 0, project in-bounds)
4. Fit a robust plane to the visible floor vertices via RANSAC+SVD
5. Store as `floor/semantic_floor.json` alongside existing `floor/floor.json`
6. Add `building_mesh_path` to metadata.json for downstream dollhouse loading

This gives a GT-semantic-derived floor plane that:
- Uses mpcat40 floor labels from the annotated mesh (not depth RANSAC guessing)
- Is local to the camera's visible region (not all building levels)
- Provides the correct height and normal for evaluation
"""

import argparse
import json
import logging
import sys
import numpy as np
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MPCAT40_FLOOR_IDX = 4  # mpcat40 index for 'floor'
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 1024


def parse_house_categories(house_path: Path) -> dict:
    """Parse .house file to get mapping_index -> mpcat40_index."""
    cat_by_mi = {}
    with open(house_path) as f:
        for line in f:
            if line.startswith('C '):
                parts = line.strip().split()
                mi = int(parts[2])
                mpcat40_idx = int(parts[4]) if len(parts) > 4 else 0
                cat_by_mi[mi] = mpcat40_idx
    return cat_by_mi


def build_face_labels(faces, fsegs, semseg, cat_by_mi):
    """Build per-face mpcat40 label array."""
    seg_indices = np.array(fsegs['segIndices'])
    seg_to_cat = {}
    for sg in semseg.get('segGroups', []):
        li = sg.get('label_index', 0)
        ci = cat_by_mi.get(li, 0)
        for sid in sg.get('segments', []):
            seg_to_cat[sid] = ci

    n_faces = len(faces)
    labels = np.zeros(n_faces, dtype=np.uint8)
    n_segs = len(seg_indices)
    for fi in range(min(n_faces, n_segs)):
        labels[fi] = seg_to_cat.get(seg_indices[fi], 0)
    return labels


def extract_visible_floor_vertices(
    verts_world, faces, face_labels, T_wc, K,
    margin=50,
):
    """Get floor vertices visible in a given camera view.
    
    Returns vertices in CAMERA frame that:
    - belong to floor faces (mpcat40=4)
    - are in front of the camera (z > 0.1m)
    - project within the image bounds (with margin)
    """
    floor_faces = np.where(face_labels == MPCAT40_FLOOR_IDX)[0]
    if len(floor_faces) == 0:
        return None

    floor_vi = np.unique(faces[floor_faces].flatten())
    floor_world = verts_world[floor_vi]

    # Transform to camera frame
    R = T_wc[:3, :3]
    t = T_wc[:3, 3]
    floor_cam = (R @ floor_world.T + t.reshape(3, 1)).T

    # Keep only in front of camera
    front_mask = floor_cam[:, 2] > 0.1
    if front_mask.sum() == 0:
        return None
    floor_cam_front = floor_cam[front_mask]

    # Project to image
    proj = (K @ floor_cam_front.T).T
    uv = proj[:, :2] / proj[:, 2:3]
    in_bounds = (
        (uv[:, 0] >= -margin) & (uv[:, 0] < IMAGE_WIDTH + margin) &
        (uv[:, 1] >= -margin) & (uv[:, 1] < IMAGE_HEIGHT + margin)
    )
    if in_bounds.sum() == 0:
        return None

    return floor_cam_front[in_bounds]


def ransac_plane_fit(points, n_iter=500, threshold=0.05, min_inlier_frac=0.3):
    """RANSAC plane fit on 3D points. Returns (normal, d, inlier_mask)."""
    n = len(points)
    if n < 3:
        return None

    best_inliers = None
    best_count = 0

    rng = np.random.RandomState(42)
    for _ in range(n_iter):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = points[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal /= norm
        d = -np.dot(normal, p0)
        dists = np.abs(points @ normal + d)
        inliers = dists < threshold
        count = inliers.sum()
        if count > best_count:
            best_count = count
            best_inliers = inliers.copy()

    if best_inliers is None or best_count < min_inlier_frac * n:
        # Fallback: SVD on all points
        centroid = points.mean(axis=0)
        _, s, Vt = np.linalg.svd(points - centroid, full_matrices=False)
        normal = Vt[-1]
        d = -np.dot(normal, centroid)
        best_inliers = np.ones(n, dtype=bool)
        best_count = n

    # Refine with SVD on inliers
    inlier_pts = points[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, s, Vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = Vt[-1]

    # Orient: in OpenCV camera frame, floor normal should point +Y (downward)
    if normal[1] < 0:
        normal = -normal
    d = -np.dot(normal, centroid)

    # Camera height = distance from origin to plane
    height = abs(d)

    residuals = np.abs(inlier_pts @ normal + d)
    rmse = float(np.sqrt((residuals ** 2).mean()))

    return {
        "normal": normal.tolist(),
        "offset_d": float(d),
        "height_above_floor_m": float(height),
        "rmse_m": rmse,
        "num_inliers": int(best_inliers.sum()),
        "num_total_visible": int(n),
        "planarity": float(s[2] / s[0]) if s[0] > 0 else 0.0,
    }


def load_building_data(cache_dir, building_id):
    """Load mesh, segmentation data, and house categories for a building."""
    import open3d as o3d

    bld_dir = cache_dir / building_id / "house"
    ply_path = bld_dir / f"{building_id}.ply"
    house_path = bld_dir / f"{building_id}.house"
    semseg_path = bld_dir / f"{building_id}.semseg.json"
    fsegs_path = bld_dir / f"{building_id}.fsegs.json"

    if not all(p.exists() for p in [ply_path, house_path, semseg_path, fsegs_path]):
        return None

    mesh = o3d.io.read_triangle_mesh(str(ply_path))
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)

    semseg = json.loads(semseg_path.read_text())
    fsegs = json.loads(fsegs_path.read_text())
    cat_by_mi = parse_house_categories(house_path)
    face_labels = build_face_labels(faces, fsegs, semseg, cat_by_mi)

    return {
        "verts": verts,
        "faces": faces,
        "face_labels": face_labels,
        "ply_path": str(ply_path),
    }


def process_image(img_dir, bld_data, cache_dir):
    """Add semantic floor plane and mesh reference to a packaged image."""
    meta_path = img_dir / "metadata.json"
    if not meta_path.exists():
        return None

    meta = json.loads(meta_path.read_text())
    bld = meta["building_id"]

    # Check if already done
    sem_floor_path = img_dir / "floor" / "semantic_floor.json"
    if sem_floor_path.exists():
        return json.loads(sem_floor_path.read_text())

    # Get camera transforms
    T_cw = np.array(meta['camera_metadata']['extrinsics']['T_camera_to_world'])
    T_wc = np.linalg.inv(T_cw)
    intrinsics = meta['camera_metadata']['intrinsics']
    # Support both direct K and nested clean_undistorted.K
    if 'clean_undistorted' in intrinsics:
        K = np.array(intrinsics['clean_undistorted']['K'])
    else:
        K = np.array(intrinsics['K'])

    # Extract visible floor vertices
    visible_floor = extract_visible_floor_vertices(
        bld_data["verts"], bld_data["faces"], bld_data["face_labels"],
        T_wc, K,
    )

    result = {
        "source": "semantic_mesh_floor",
        "mpcat40_label": "floor",
        "mpcat40_index": MPCAT40_FLOOR_IDX,
    }

    if visible_floor is not None and len(visible_floor) >= 10:
        plane = ransac_plane_fit(visible_floor)
        if plane:
            result.update({
                "has_visible_floor": True,
                "plane_camera": {
                    "normal": plane["normal"],
                    "offset_d": plane["offset_d"],
                },
                "quality": {
                    "camera_height_above_floor_m": plane["height_above_floor_m"],
                    "rmse_m": plane["rmse_m"],
                    "num_inliers": plane["num_inliers"],
                    "num_visible_floor_vertices": plane["num_total_visible"],
                    "planarity": plane["planarity"],
                },
                "transform": build_floor_transform(plane["normal"], plane["offset_d"]),
            })
    else:
        result["has_visible_floor"] = False
        result["quality"] = {
            "num_visible_floor_vertices": len(visible_floor) if visible_floor is not None else 0,
        }

    # Write semantic floor
    (img_dir / "floor").mkdir(exist_ok=True)
    sem_floor_path.write_text(json.dumps(result, indent=2))

    # Update metadata with building mesh path and semantic floor reference
    changes = False
    rel_ply = str(Path("data/matterport_cache") / bld / "house" / f"{bld}.ply")
    if meta.get("building_mesh_path") != rel_ply:
        meta["building_mesh_path"] = rel_ply
        changes = True

    if meta.get("floor") is None:
        meta["floor"] = {}
    if isinstance(meta["floor"], dict):
        sem_height = result.get("quality", {}).get("camera_height_above_floor_m")
        meta["floor"]["semantic_floor_available"] = result.get("has_visible_floor", False)
        if sem_height is not None:
            meta["floor"]["semantic_height_m"] = sem_height
        changes = True

    # Add path reference
    paths = meta.get("paths", {})
    paths["semantic_floor"] = "floor/semantic_floor.json"
    paths["building_mesh"] = rel_ply
    meta["paths"] = paths
    changes = True

    if changes:
        meta_path.write_text(json.dumps(meta, indent=2))

    return result


def build_floor_transform(normal, d):
    """Build T_floor_from_camera SE(3) from plane normal and offset.
    
    Maps camera frame to floor frame where:
    - Y=0 is the floor plane
    - XZ spans the floor
    """
    n = np.array(normal)
    
    # The floor normal in camera frame
    # We want a rotation that aligns n with [0, 1, 0] (Y-axis in floor frame)
    y_floor = n / np.linalg.norm(n)
    
    # Choose x_floor perpendicular to y_floor
    # Use cross product with camera Z axis [0,0,1] unless parallel
    z_cam = np.array([0.0, 0.0, 1.0])
    x_floor = np.cross(y_floor, z_cam)
    if np.linalg.norm(x_floor) < 1e-6:
        x_floor = np.cross(y_floor, np.array([1.0, 0.0, 0.0]))
    x_floor /= np.linalg.norm(x_floor)
    z_floor = np.cross(x_floor, y_floor)
    z_floor /= np.linalg.norm(z_floor)

    R = np.stack([x_floor, y_floor, z_floor], axis=0)  # 3x3, rows are floor axes
    t = R @ np.array([0, 0, 0]) + np.array([0, d, 0])  # origin maps to height d on Y

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.array([0, d, 0])

    return {
        "T_floor_from_camera": T.tolist(),
        "mapping": "X_floor = T @ [X_cam; 1]; Y=0 is floor plane",
        "conventions": {
            "camera_frame": "+X right, +Y down, +Z forward (OpenCV)",
            "floor_frame": "XZ spans floor, Y=0 at floor, +Y is floor normal",
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Add semantic floor plane from mesh GT to packaged images"
    )
    parser.add_argument(
        "--packaged-dir", type=Path, default=Path("data/packaged"),
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/matterport_cache"),
    )
    parser.add_argument("--building", type=str, default=None, help="Process single building")
    args = parser.parse_args()

    pkg_dir = args.packaged_dir
    cache_dir = args.cache_dir

    if not pkg_dir.exists():
        log.error(f"Packaged directory not found: {pkg_dir}")
        sys.exit(1)

    # Group images by building
    img_dirs = sorted(d for d in pkg_dir.iterdir() if d.is_dir())
    by_building = {}
    for d in img_dirs:
        mp = d / "metadata.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        bid = m.get("building_id", "unknown")
        if args.building and bid != args.building:
            continue
        by_building.setdefault(bid, []).append(d)

    log.info(f"Processing {sum(len(v) for v in by_building.values())} images across {len(by_building)} buildings")

    stats = {
        "total": 0,
        "with_semantic_floor": 0,
        "without_semantic_floor": 0,
        "skipped_no_mesh": 0,
        "errors": 0,
    }

    for bi, (bid, dirs) in enumerate(sorted(by_building.items())):
        log.info(f"[{bi+1}/{len(by_building)}] Building {bid} ({len(dirs)} images)")

        bld_data = load_building_data(cache_dir, bid)
        if bld_data is None:
            log.warning(f"  Missing mesh data for {bid}")
            stats["skipped_no_mesh"] += len(dirs)
            continue

        floor_face_count = (bld_data["face_labels"] == MPCAT40_FLOOR_IDX).sum()
        log.info(f"  Mesh: {len(bld_data['verts']):,} verts, {floor_face_count:,} floor faces")

        for d in dirs:
            stats["total"] += 1
            try:
                result = process_image(d, bld_data, cache_dir)
                if result and result.get("has_visible_floor"):
                    stats["with_semantic_floor"] += 1
                else:
                    stats["without_semantic_floor"] += 1
            except Exception as e:
                log.warning(f"  Error on {d.name}: {e}")
                stats["errors"] += 1

    log.info(f"\n{'='*60}")
    log.info(f"Semantic floor processing complete")
    log.info(f"  Total:                    {stats['total']}")
    log.info(f"  With semantic floor:      {stats['with_semantic_floor']}")
    log.info(f"  Without visible floor:    {stats['without_semantic_floor']}")
    log.info(f"  Skipped (no mesh):        {stats['skipped_no_mesh']}")
    log.info(f"  Errors:                   {stats['errors']}")

    summary_path = pkg_dir / "semantic_floor_summary.json"
    summary_path.write_text(json.dumps(stats, indent=2))
    log.info(f"  Summary: {summary_path}")


if __name__ == "__main__":
    main()
