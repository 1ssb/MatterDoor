# Release portability adaptation; see SOURCE_MANIFEST.json.
"""Bounded compute-node probe of candidate CVML datasets.

This module intentionally performs no source writes.  It records enough layout
and value-level evidence to implement adapters without relying on assumptions
about image dtypes, camera records, or instance-id conventions.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


CVML_ROOT = Path(os.environ.get("MATTERDOOR_SOURCE_ROOT", "data/source"))
S3D_ROOT = CVML_ROOT / "Structured3D"
S3D_BOX_ROOT = S3D_ROOT / "Structured3D_bbox" / "Structured3D"
S3D_ANN_ROOT = S3D_ROOT / "Structured3D_annotation_3d" / "Structured3D"


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("dataset probing must run inside a Slurm allocation")


def _count_immediate_dirs(path: Path) -> int | None:
    if not path.is_dir():
        return None
    with os.scandir(path) as entries:
        return sum(entry.is_dir(follow_symlinks=False) for entry in entries)


def _first_sorted_dirs(path: Path, prefix: str, limit: int) -> list[Path]:
    if not path.is_dir():
        return []
    with os.scandir(path) as entries:
        names = sorted(
            entry.name
            for entry in entries
            if entry.is_dir(follow_symlinks=False) and entry.name.startswith(prefix)
        )
    return [path / name for name in names[:limit]]


def _image_record(path: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        array = np.asarray(image)
        record: dict[str, Any] = {
            "path": str(path),
            "mode": image.mode,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "min": int(array.min()),
            "max": int(array.max()),
        }
        if array.ndim == 2:
            values, counts = np.unique(array, return_counts=True)
            top = sorted(zip(counts.tolist(), values.tolist()), reverse=True)[:20]
            record["unique_count"] = int(values.size)
            record["top_values"] = [
                {"value": int(value), "pixels": int(count)} for count, value in top
            ]
        return record


def _probe_structured3d(limit: int) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    split_roots = sorted(S3D_ROOT.glob("Structured3D_perspective_full_*/Structured3D"))
    scene_dirs: list[Path] = []
    for root in split_roots:
        scene_dirs.extend(_first_sorted_dirs(root, "scene_", limit))
        if len(scene_dirs) >= limit:
            break
    scene_dirs = scene_dirs[:limit]

    scenes: list[dict[str, Any]] = []
    for scene_dir in scene_dirs:
        scene_id = scene_dir.name
        frame_dirs = sorted(scene_dir.glob("2D_rendering/*/perspective/full/*"))
        panorama_dirs = sorted(scene_dir.glob("2D_rendering/*/panorama/full"))
        frame = next((p for p in frame_dirs if (p / "rgb_rawlight.png").is_file()), None)
        record: dict[str, Any] = {
            "scene_id": scene_id,
            "perspective_frame_count": len(frame_dirs),
            "room_ids": sorted({p.parts[-4] for p in frame_dirs}),
            "panorama_room_count": len(panorama_dirs),
        }
        if frame is not None:
            record["sample_frame_dir"] = str(frame)
            record["camera_pose"] = [float(v) for v in (frame / "camera_pose.txt").read_text().split()]
            for name in ("rgb_rawlight.png", "depth.png", "semantic.png", "instance.png"):
                image_path = frame / name
                if name == "instance.png" and not image_path.is_file():
                    image_path = S3D_BOX_ROOT / scene_id / frame.relative_to(scene_dir) / name
                if image_path.is_file():
                    record[name] = _image_record(image_path)

        anchors: dict[str, list[float]] = {}
        for panorama in panorama_dirs:
            camera_path = panorama.parent / "camera_xyz.txt"
            if camera_path.is_file():
                anchors[panorama.parts[-3]] = [float(v) for v in camera_path.read_text().split()]
        record["room_camera_anchors"] = anchors

        annotation_path = S3D_ANN_ROOT / scene_id / "annotation_3d.json"
        if annotation_path.is_file():
            annotation = json.loads(annotation_path.read_text())
            semantics = annotation.get("semantics", [])
            record["annotation"] = {
                "keys": sorted(annotation),
                "junction_count": len(annotation.get("junctions", [])),
                "plane_count": len(annotation.get("planes", [])),
                "line_count": len(annotation.get("lines", [])),
                "semantic_count": len(semantics),
                "semantic_types": sorted({str(item.get("type")) for item in semantics}),
                "semantic_examples": semantics[:5],
                "junction_examples": annotation.get("junctions", [])[:3],
                "line_examples": annotation.get("lines", [])[:3],
                "plane_examples": annotation.get("planes", [])[:8],
                "line_junction_matrix_shape": list(np.asarray(annotation.get("lineJunctionMatrix", [])).shape),
                "plane_line_matrix_shape": list(np.asarray(annotation.get("planeLineMatrix", [])).shape),
            }

        bbox_path = S3D_BOX_ROOT / scene_id / "bbox_3d.json"
        if bbox_path.is_file():
            boxes = json.loads(bbox_path.read_text())
            record["bbox"] = {"count": len(boxes), "examples": boxes[:3]}
            paired_instance = None
            if frame is not None:
                paired_instance = S3D_BOX_ROOT / scene_id / frame.relative_to(scene_dir) / "instance.png"
            if paired_instance is not None and paired_instance.is_file():
                instance = np.asarray(Image.open(paired_instance))
                image_ids = {int(value) for value in np.unique(instance) if int(value) != 65535}
                box_ids = {int(box["ID"]) for box in boxes}
                record["instance_id_join"] = {
                    "paired_instance_path": str(paired_instance),
                    "image_ids": sorted(image_ids)[:40],
                    "box_ids": sorted(box_ids)[:40],
                    "direct_overlap": sorted(image_ids & box_ids),
                    "plus_one_overlap": sorted({value - 1 for value in image_ids} & box_ids),
                }
        scenes.append(record)

    return {
        "perspective_split_roots": [str(path) for path in split_roots],
        "bbox_scene_count": _count_immediate_dirs(S3D_BOX_ROOT),
        "annotation_scene_count": _count_immediate_dirs(S3D_ANN_ROOT),
        "scenes": scenes,
    }


def _inventory() -> dict[str, Any]:
    roots = {
        "3RScan": CVML_ROOT / "3RScan" / "data",
        "ARKitScenes": CVML_ROOT / "ARKitScenes" / "data",
        "DL3DV-10K": CVML_ROOT / "DL3DV-10K",
        "DL3DV-10K-indoor": CVML_ROOT / "DL3DV-10K-indoor",
        "MatterPort": CVML_ROOT / "MatterPort",
        "S3D": CVML_ROOT / "S3D" / "Structured3D",
        "ScanNet": CVML_ROOT / "ScanNet" / "scans",
        "Structured3D": S3D_ROOT,
        "phantom20k": CVML_ROOT / "phantom20k",
        "scannetpp": CVML_ROOT / "scannetpp" / "scannetpp_data" / "data",
        "zind": CVML_ROOT / "zind",
    }
    return {
        name: {"path": str(path), "exists": path.exists(), "immediate_dir_count": _count_immediate_dirs(path)}
        for name, path in roots.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-limit", type=int, default=4)
    args = parser.parse_args()
    _require_slurm()
    result = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "inventory": _inventory(),
        "python": {"executable": os.sys.executable, "version": os.sys.version},
        "structured3d": _probe_structured3d(args.scene_limit),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "scenes": len(result["structured3d"]["scenes"])}))


if __name__ == "__main__":
    main()
