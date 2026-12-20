# Release portability adaptation; see SOURCE_MANIFEST.json.
"""Compute-node-only format probe for additional CVML doorway adapters."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("MATTERDOOR_SOURCE_ROOT", "data/source"))


def _require_slurm() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("compatibility probe requires Slurm")


def _entries(path: Path, limit: int = 80) -> list[dict[str, Any]]:
    if not path.is_dir():
        return []
    with os.scandir(path) as stream:
        entries = sorted(stream, key=lambda item: item.name)[:limit]
    return [
        {
            "name": entry.name,
            "is_dir": entry.is_dir(follow_symlinks=False),
            "size": entry.stat(follow_symlinks=False).st_size if entry.is_file(follow_symlinks=False) else None,
        }
        for entry in entries
    ]


def _first_dir(path: Path) -> Path | None:
    if not path.is_dir():
        return None
    with os.scandir(path) as stream:
        names = sorted(entry.name for entry in stream if entry.is_dir(follow_symlinks=False))
    return path / names[0] if names else None


def _json_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        return {
            "path": str(path),
            "keys": sorted(data),
            "examples": {
                key: value[:2]
                for key, value in data.items()
                if isinstance(value, list) and value
            },
        }
    return {"path": str(path), "type": type(data).__name__, "length": len(data), "examples": data[:2]}


def _zip_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    suffixes: dict[str, int] = {}
    for name in names:
        suffix = Path(name).suffix.lower() or "<none>"
        suffixes[suffix] = suffixes.get(suffix, 0) + 1
    return {
        "path": str(path),
        "file_count": len(names),
        "suffix_counts": dict(sorted(suffixes.items())),
        "first_names": names[:80],
    }


def _probe_3rscan() -> dict[str, Any]:
    root = ROOT / "3RScan" / "data"
    scene = _first_dir(root)
    result: dict[str, Any] = {"root": str(root), "scene": str(scene), "entries": _entries(scene) if scene else []}
    if scene:
        result["sequence"] = _zip_summary(scene / "sequence.zip")
        result["semseg"] = _json_summary(scene / "semseg.v2.json")
        for candidate in ("mesh.refined.0.010000.segs.v2.json", "mesh.refined.segs.v2.json"):
            summary = _json_summary(scene / candidate)
            if summary:
                result["segments"] = summary
                break
    return result


def _probe_scannet() -> dict[str, Any]:
    root = ROOT / "ScanNet" / "scans"
    scene = _first_dir(root)
    result: dict[str, Any] = {"root": str(root), "scene": str(scene), "entries": _entries(scene) if scene else []}
    if scene:
        for path in sorted(scene.glob("*.json")):
            result[path.name] = _json_summary(path)
        for path in sorted(scene.glob("*.zip")):
            result[path.name] = _zip_summary(path)
    return result


def _probe_scannetpp() -> dict[str, Any]:
    root = ROOT / "scannetpp" / "scannetpp_data"
    scene = _first_dir(root / "data")
    result: dict[str, Any] = {
        "root_entries": _entries(root),
        "metadata_entries": _entries(root / "metadata"),
        "split_entries": _entries(root / "splits"),
        "scene": str(scene),
        "scene_entries": _entries(scene) if scene else [],
    }
    if scene:
        for entry in _entries(scene):
            child = scene / entry["name"]
            if entry["is_dir"]:
                result[f"scene/{entry['name']}"] = _entries(child, 40)
    return result


def _probe_arkit() -> dict[str, Any]:
    root = ROOT / "ARKitScenes"
    return {
        "root_entries": _entries(root),
        "data_entries": _entries(root / "data", 30),
        "threedod_entries": _entries(root / "threedod", 40),
    }


def _probe_other(name: str) -> dict[str, Any]:
    root = ROOT / name
    result: dict[str, Any] = {"root_entries": _entries(root)}
    first = _first_dir(root)
    if first:
        result["first_dir"] = str(first)
        result["first_entries"] = _entries(first)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _require_slurm()
    result = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "3RScan": _probe_3rscan(),
        "ScanNet": _probe_scannet(),
        "ScanNet++": _probe_scannetpp(),
        "ARKitScenes": _probe_arkit(),
        "phantom20k": _probe_other("phantom20k"),
        "DL3DV-10K-indoor": _probe_other("DL3DV-10K-indoor"),
        "zind": _probe_other("zind"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()

