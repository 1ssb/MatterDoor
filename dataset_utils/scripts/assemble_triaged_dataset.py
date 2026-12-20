#!/usr/bin/env python3
"""
Assemble final triaged dataset from VLM triage results.

Reads triage results + download manifest, copies accepted images to
crop_selector/data/images/, and writes metadata/source.txt + full JSON.

Usage:
    conda run -n flux-fill-outpaint python scripts/assemble_triaged_dataset.py
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("assemble")

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "data" / "all_i1" / "images"
TRIAGE_DIR = REPO_ROOT / "data" / "all_i1" / "triage"
MANIFEST_PATH = REPO_ROOT / "data" / "all_i1" / "manifest.json"

FINAL_IMAGE_DIR = REPO_ROOT / "data" / "images"
METADATA_DIR = REPO_ROOT / "data" / "metadata"

ACCEPTED_ROOMS = {
    "living room", "bathroom", "bedroom", "closet",
    "kitchen", "hallway", "dining room", "office", "library",
}


def main():
    # Prefer deduped output (stage 2) over raw accepted (stage 1)
    deduped_path = TRIAGE_DIR / "deduped_accepted.json"
    accepted_path = TRIAGE_DIR / "accepted.json"

    if deduped_path.exists():
        dedup_data = json.loads(deduped_path.read_text())
        accepted = dedup_data["deduped"]  # already room-filtered + deduped
        dropped_dedup = dedup_data.get("dropped", [])
        before_room_filter = dedup_data.get("before", len(accepted) + len(dropped_dedup))
        dropped_room = []  # room filter already applied in dedup_viewpoints.py
        used_dedup = True
        log.info("Loaded %d deduped images from %s (dropped %d viewpoint dupes)",
                 len(accepted), deduped_path.name, len(dropped_dedup))
    elif accepted_path.exists():
        source_list = json.loads(accepted_path.read_text())
        before_room_filter = len(source_list)
        dropped_room = [
            r for r in source_list
            if r.get("q3", {}).get("room", "?") not in ACCEPTED_ROOMS
        ]
        accepted = [
            r for r in source_list
            if r.get("q3", {}).get("room", "?") in ACCEPTED_ROOMS
        ]
        dropped_dedup = []
        used_dedup = False
        log.warning("No deduped_accepted.json — using raw accepted.json (%d → %d after room filter). "
                     "Run dedup_viewpoints.py first for best results.",
                     len(source_list), len(accepted))
    else:
        log.error("No triage results found — run vlm_triage_filter.py first")
        return

    log.info("Final accepted: %d images", len(accepted))

    # Load manifest for provenance
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text()).get("provenance", {})
        log.info("Loaded manifest with %d entries", len(manifest))

    # Create output dirs
    FINAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    # Copy accepted images
    copied = 0
    missing = 0
    for entry in accepted:
        name = entry["image"]
        src = SOURCE_DIR / name
        dst = FINAL_IMAGE_DIR / name
        if dst.exists():
            copied += 1
            continue
        if src.exists():
            shutil.copy2(src, dst)
            copied += 1
        else:
            log.warning("Missing source: %s", name)
            missing += 1

    log.info("Copied %d images to %s (%d missing)", copied, FINAL_IMAGE_DIR, missing)

    # Write source.txt — provenance for every accepted image
    source_lines = [
        "# Accepted i1 images from Matterport3D → VLM triage (3-question progressive filter)",
        f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"# Total accepted: {len(accepted)}",
        f"# Source: Ollama qwen2.5vl:7b progressive filter (Q1: doorway? Q2: indoor? Q3: room type)",
        "",
        "# Format: flat_name | building_id | viewpoint | pose | predicted_room | cluster_zip_member",
        "",
    ]
    for entry in sorted(accepted, key=lambda x: x["image"]):
        name = entry["image"]
        prov = manifest.get(name, {})
        building = prov.get("building_id", "?")
        viewpoint = prov.get("viewpoint", "?")
        pose = prov.get("pose_index", "?")
        member = prov.get("member", "?")
        room = entry.get("q3", {}).get("room", "?")
        source_lines.append(f"{name} | {building} | {viewpoint} | {pose} | {room} | {member}")

    (METADATA_DIR / "source.txt").write_text("\n".join(source_lines) + "\n")
    log.info("Wrote %s", METADATA_DIR / "source.txt")

    # Write full JSON metadata — clean, no VLM reasoning text
    # Load triage stats for the pipeline audit
    triage_results_path = TRIAGE_DIR / "triage_results.json"
    total_processed = 0
    total_triage_accepted = 0
    if triage_results_path.exists():
        all_triage = json.loads(triage_results_path.read_text())
        total_processed = len(all_triage)
        total_triage_accepted = sum(1 for r in all_triage if r.get("accepted"))

    pipeline = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "qwen2.5vl:7b",
        "stages": [
            {
                "stage": 1,
                "name": "vlm_triage",
                "description": "Progressive 3-question VLM filter (Q1: doorway? Q2: indoor? Q3: room type)",
                "input": total_processed,
                "output": total_triage_accepted,
                "source_file": "data/all_i1/triage/triage_results.json",
            },
            {
                "stage": 2,
                "name": "room_type_filter",
                "description": f"Keep only accepted room types: {sorted(ACCEPTED_ROOMS)}",
                "input": total_triage_accepted,
                "output": before_room_filter,  # dedup's "before" = after room filter
            },
            {
                "stage": 3,
                "name": "viewpoint_dedup",
                "description": "Keep 1 best pose per camera viewpoint (6 poses → 1)",
                "input": before_room_filter,
                "output": len(accepted),
                "used": used_dedup,
                "source_file": "data/all_i1/triage/deduped_accepted.json" if used_dedup else None,
            },
        ],
        "final_count": len(accepted),
    }

    images_meta = []
    for entry in sorted(accepted, key=lambda x: x["image"]):
        name = entry["image"]
        prov = manifest.get(name, {})
        images_meta.append({
            "image": name,
            "building_id": prov.get("building_id"),
            "viewpoint": prov.get("viewpoint"),
            "camera_index": prov.get("camera_index"),
            "pose_index": prov.get("pose_index"),
            "member": prov.get("member"),
            "cluster_zip": prov.get("cluster_zip"),
            "predicted_room": entry.get("q3", {}).get("room"),
        })

    output = {"pipeline": pipeline, "images": images_meta}
    (METADATA_DIR / "accepted_images.json").write_text(json.dumps(output, indent=2) + "\n")
    log.info("Wrote %s (%d images)", METADATA_DIR / "accepted_images.json", len(images_meta))

    # Summary
    summary_path = TRIAGE_DIR / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        log.info("\nTriage summary:")
        log.info("  Total processed: %s", summary.get("total_processed"))
        log.info("  Accepted: %s (%s)", summary.get("accepted"), summary.get("acceptance_rate"))
        log.info("  Room distribution: %s", summary.get("room_distribution"))

    log.info("\n" + "=" * 60)
    log.info("ASSEMBLY COMPLETE")
    log.info("  Images:   %s", FINAL_IMAGE_DIR)
    log.info("  Metadata: %s", METADATA_DIR)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
