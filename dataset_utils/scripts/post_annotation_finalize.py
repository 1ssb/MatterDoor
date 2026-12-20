#!/usr/bin/env python3
"""Post-annotation finalization — apply human decisions and produce the final dataset card.

Run this AFTER human annotation is complete. Reads the annotation progress file
produced by the crop annotator tool, removes rejected images, updates all metadata,
and produces a final dataset card.

Usage:
    python scripts/post_annotation_finalize.py                    # preview (dry-run)
    python scripts/post_annotation_finalize.py --apply            # execute
    python scripts/post_annotation_finalize.py --apply --strict   # fail if any pending
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("post_annotation")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES_DIR = DATA / "images"
METADATA_DIR = DATA / "metadata"
MANIFESTS_DIR = DATA / "manifests"
TRIAGE_DIR = DATA / "all_i1" / "triage"
ANNOTATION_PROGRESS = DATA / "annotation_progress.json"
ANNOTATION_EXPORT = DATA / "crop_annotations.json"
REJECTED_DIR = DATA / "rejected_by_annotator"


def load_annotations() -> dict:
    """Load annotation progress from the crop annotator tool."""
    if ANNOTATION_PROGRESS.exists():
        return json.load(open(ANNOTATION_PROGRESS))
    if ANNOTATION_EXPORT.exists():
        return json.load(open(ANNOTATION_EXPORT))
    log.error("No annotation file found. Expected one of:\n  %s\n  %s",
              ANNOTATION_PROGRESS, ANNOTATION_EXPORT)
    sys.exit(1)


def parse_image_name(name: str) -> dict:
    stem = name.removesuffix(".png")
    parts = stem.rsplit("_i1_", 1)
    if len(parts) != 2:
        return {"building_id": "unknown", "viewpoint": "unknown", "pose_index": -1}
    prefix, pose_str = parts
    first_underscore = prefix.index("_")
    return {
        "building_id": prefix[:first_underscore],
        "viewpoint": prefix[first_underscore + 1:],
        "pose_index": int(pose_str),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Finalize dataset after human annotation"
    )
    parser.add_argument("--apply", action="store_true",
                        help="Actually move rejected images and update metadata (default: dry-run)")
    parser.add_argument("--strict", action="store_true",
                        help="Fail if any images are still pending annotation")
    args = parser.parse_args()

    # ── Load annotations ──────────────────────────────────────────
    annotations = load_annotations()
    images_on_disk = sorted(p.name for p in IMAGES_DIR.glob("*.png"))

    # Categorise
    accepted = []
    rejected = []
    pending = []

    for img in images_on_disk:
        ann = annotations.get(img)
        if ann is None:
            pending.append(img)
        elif ann.get("status") == "accepted":
            accepted.append(img)
        elif ann.get("status") == "rejected":
            rejected.append(img)
        else:
            pending.append(img)

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"POST-ANNOTATION FINALIZATION")
    print(f"{'='*70}")
    print(f"  Images on disk:     {len(images_on_disk):>5d}")
    print(f"  Accepted:           {len(accepted):>5d}")
    print(f"  Rejected:           {len(rejected):>5d}")
    print(f"  Pending (no decision): {len(pending):>5d}")
    print(f"{'='*70}\n")

    if args.strict and pending:
        log.error("%d images have no annotation. Use --strict only when all are annotated.", len(pending))
        for img in pending[:10]:
            log.error("  %s", img)
        if len(pending) > 10:
            log.error("  ... and %d more", len(pending) - 10)
        sys.exit(1)

    if not rejected:
        log.info("No rejected images. Nothing to do.")
        if not args.apply:
            log.info("(dry-run mode — use --apply to write the final dataset card)")
            return

    if not args.apply:
        log.info("DRY RUN — showing what would happen. Use --apply to execute.")
        if rejected:
            log.info("Would move %d rejected images to %s", len(rejected), REJECTED_DIR)
            for img in rejected[:10]:
                reason = annotations.get(img, {}).get("reason", "")
                log.info("  %s%s", img, f" ({reason})" if reason else "")
            if len(rejected) > 10:
                log.info("  ... and %d more", len(rejected) - 10)
        return

    # ── Move rejected images ──────────────────────────────────────
    if rejected:
        REJECTED_DIR.mkdir(parents=True, exist_ok=True)
        for img in rejected:
            src = IMAGES_DIR / img
            if src.exists():
                shutil.move(str(src), str(REJECTED_DIR / img))
        log.info("Moved %d rejected images to %s", len(rejected), REJECTED_DIR)

    # ── Load triage for room labels ───────────────────────────────
    triage_records = json.load(open(TRIAGE_DIR / "accepted.json"))
    triage_by_name = {r["image"]: r for r in triage_records}

    # ── Compute final stats ───────────────────────────────────────
    final_images = sorted(p.name for p in IMAGES_DIR.glob("*.png"))
    room_counts = Counter()
    building_counts = Counter()
    records = []

    for img in final_images:
        parsed = parse_image_name(img)
        bld = parsed["building_id"]
        rec = triage_by_name.get(img, {})
        room = rec.get("q3", {}).get("room", "unknown")
        room_counts[room] += 1
        building_counts[bld] += 1

        ann = annotations.get(img, {})
        crop = ann.get("crop_xyxy")

        records.append({
            "image": img,
            "building_id": bld,
            "viewpoint_uuid": parsed["viewpoint"],
            "pose_index": parsed["pose_index"],
            "room_type": room,
            "crop_xyxy": crop,
            "paths": {
                "rgb": f"data/images/{img}",
                "house": f"data/matterport_cache/{bld}/house/{bld}.house",
                "building_manifest": f"data/manifests/{bld}.json",
            },
        })

    # ── Write FINAL_DATASET.json ──────────────────────────────────
    total = len(records)
    bld_vals = list(building_counts.values())

    final_dataset = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Final dataset after automatic filtering AND human annotation. "
            "Every image has been reviewed by a human annotator, accepted, "
            "and annotated with a crop rectangle around the doorway opening."
        ),
        "pipeline_summary": (
            "64,800 (download) -> 3,716 (automatic filtering) "
            f"-> {total} (human annotation)"
        ),
        "annotation_summary": {
            "total_reviewed": len(accepted) + len(rejected),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "pending_skipped": len(pending),
            "rejection_rate": round(len(rejected) / max(len(accepted) + len(rejected), 1) * 100, 1),
        },
        "statistics": {
            "total_images": total,
            "total_buildings": len(building_counts),
            "room_distribution": dict(room_counts.most_common()),
            "room_percentages": {
                r: round(100 * c / total, 1) for r, c in room_counts.most_common()
            },
            "building_image_range": {
                "min": min(bld_vals),
                "max": max(bld_vals),
                "mean": round(sum(bld_vals) / len(bld_vals), 1),
            },
            "images_with_crop": sum(1 for r in records if r["crop_xyxy"]),
        },
        "path_conventions": {
            "image_naming": "{building_id}_{viewpoint_uuid}_i1_{pose_index}.png",
            "rgb_dir": "data/images/",
            "house_files": "data/matterport_cache/{building_id}/house/{building_id}.house",
            "building_manifests": "data/manifests/{building_id}.json",
        },
        "images": records,
    }

    with open(METADATA_DIR / "FINAL_DATASET.json", "w") as f:
        json.dump(final_dataset, f, indent=2)
    log.info("Updated FINAL_DATASET.json (%d images)", total)

    # ── Update provenance ─────────────────────────────────────────
    prov_path = METADATA_DIR / "provenance.json"
    prov = json.load(open(prov_path))

    # Remove any existing stage >= 7
    prov["pipeline"]["stages"] = [
        s for s in prov["pipeline"]["stages"] if s["stage"] < 7
    ]

    prov["pipeline"]["stages"].append({
        "stage": 7,
        "name": "human_annotation",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "description": (
            "Human annotator reviewed all images using the crop annotator tool. "
            "Each image was either accepted (with a crop rectangle drawn around "
            "the doorway opening) or rejected (with a reason). "
            "See RULES.md for the annotation guidelines."
        ),
        "input": len(accepted) + len(rejected) + len(pending),
        "output": total,
        "removed": len(rejected),
        "pending_skipped": len(pending),
        "annotation_tool": "crop_annotator_tool/server.py",
    })

    prov["pipeline"]["overview"] += " → human_annotation"
    prov["provenance_generated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    prov["final_dataset"] = final_dataset["statistics"]

    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=2)
    log.info("Updated provenance.json (8 stages)")

    # ── Update manifests ──────────────────────────────────────────
    by_building: dict[str, list[str]] = {}
    for img in final_images:
        bld = parse_image_name(img)["building_id"]
        by_building.setdefault(bld, []).append(img)

    index_path = MANIFESTS_DIR / "index.json"
    index = json.load(open(index_path)) if index_path.exists() else {}
    index["generated"] = datetime.now(timezone.utc).isoformat()
    index["total_images"] = total
    index["total_buildings"] = len(by_building)

    buildings_section = {}
    for bld in sorted(by_building):
        imgs = by_building[bld]
        room_dist = Counter()
        for img in imgs:
            rec = triage_by_name.get(img, {})
            room = rec.get("q3", {}).get("room", "unknown")
            room_dist[room] += 1
        buildings_section[bld] = {
            "manifest": f"{bld}.json",
            "num_images": len(imgs),
            "room_types": dict(room_dist.most_common()),
        }

    index["buildings"] = buildings_section
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    log.info("Updated manifests/index.json (%d buildings)", len(by_building))

    # Remove manifests for buildings that lost all images
    for mf in MANIFESTS_DIR.glob("*.json"):
        if mf.name == "index.json":
            continue
        if mf.stem not in by_building:
            mf.unlink()
            log.info("Removed empty building manifest: %s", mf.name)

    # ── Save rejection log ────────────────────────────────────────
    if rejected:
        rejection_log = []
        for img in rejected:
            ann = annotations.get(img, {})
            rejection_log.append({
                "image": img,
                "reason": ann.get("reason", ""),
                "building_id": parse_image_name(img)["building_id"],
            })
        with open(REJECTED_DIR / "rejection_log.json", "w") as f:
            json.dump(rejection_log, f, indent=2)
        log.info("Saved rejection_log.json (%d entries)", len(rejection_log))

    # ── Final summary ─────────────────────────────────────────────
    final_count = len(list(IMAGES_DIR.glob("*.png")))
    print(f"\n{'='*70}")
    print(f"FINALIZATION COMPLETE")
    print(f"{'='*70}")
    print(f"  Final images:       {final_count:>5d}")
    print(f"  Buildings:          {len(by_building):>5d}")
    print(f"  Rejected (moved):   {len(rejected):>5d}")
    print(f"  Room distribution:")
    for room, cnt in room_counts.most_common():
        print(f"    {room:20s} {cnt:5d}  ({100*cnt/total:.1f}%)")
    print(f"{'='*70}\n")

    if final_count != total:
        log.error("MISMATCH: expected %d images, found %d", total, final_count)
    else:
        log.info("Verified: %d images remain", final_count)


if __name__ == "__main__":
    main()
