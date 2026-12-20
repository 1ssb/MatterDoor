#!/usr/bin/env python3
"""Finalize the doorway dataset after glass/reflective surface filtering.

This script:
  1. Reads the removal_manifest.json (glass filter + room type refinement)
  2. Updates provenance.json with two new pipeline stages (5 + 6)
  3. Moves removed images to data/quarantined/
  4. Updates manifests/index.json and per-building manifests
  5. Writes the final_dataset section with complete statistics

Usage:
    python scripts/finalize_dataset.py              # full run
    python scripts/finalize_dataset.py --dry-run     # preview only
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
log = logging.getLogger("finalize")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES_DIR = DATA / "images"
QUARANTINE_DIR = DATA / "quarantined"
MANIFESTS_DIR = DATA / "manifests"
METADATA_DIR = DATA / "metadata"
GLASS_FILTER_DIR = DATA / "glass_filter"
TRIAGE_DIR = DATA / "all_i1" / "triage"


def load_removal_manifest() -> dict:
    path = GLASS_FILTER_DIR / "removal_manifest.json"
    if not path.exists():
        log.error("No removal_manifest.json found — run fast_glass_filter.py first")
        sys.exit(1)
    return json.load(open(path))


def load_triage_accepted() -> dict[str, dict]:
    path = TRIAGE_DIR / "accepted.json"
    records = json.load(open(path))
    return {r["image"]: r for r in records}


def parse_image_name(name: str) -> dict:
    """Parse {building_id}_{viewpoint_uuid}_i1_{pose_index}.png"""
    stem = name.removesuffix(".png")
    # Last part is pose index after _i1_
    parts = stem.rsplit("_i1_", 1)
    if len(parts) != 2:
        return {"building_id": "unknown", "viewpoint": "unknown", "pose_index": -1}
    prefix, pose_str = parts
    # First token before _ is building_id, rest is viewpoint uuid
    first_underscore = prefix.index("_")
    building_id = prefix[:first_underscore]
    viewpoint = prefix[first_underscore + 1:]
    return {
        "building_id": building_id,
        "viewpoint": viewpoint,
        "pose_index": int(pose_str),
    }


def build_stage_5() -> dict:
    """Stage 5: CLIP + specular glass/reflective surface detection."""
    summary = json.load(open(GLASS_FILTER_DIR / "summary.json"))
    return {
        "stage": 5,
        "name": "glass_reflective_filter",
        "date": "2026-03-21",
        "script": "scripts/fast_glass_filter.py",
        "description": (
            "Two-stage glass/mirror/reflective surface detector. "
            "Stage A uses CLIP ViT-B-32 zero-shot classification against 10 positive "
            "prompts (glass doors, mirrors, reflections) and 4 negative prompts "
            "(normal open doorways), computing a differential similarity score. "
            "Stage B computes a specular highlight ratio via HSV analysis "
            "(high Value >= 0.85, low Saturation <= 0.15). "
            "A composite score (50% CLIP differential percentile + 30% max positive "
            "similarity percentile + 20% specular percentile) flags images above the "
            "85th percentile. Additionally, VLM triage reason text is mined: "
            "any image whose VLM annotation mentions 'glass' (in any room type) or "
            "'mirror'/'reflect' (in non-bathroom rooms) is also flagged, since CLIP "
            "may miss cases the VLM caught (e.g. glass block walls, mirrored closet "
            "interiors described in text but not visually dominant)."
        ),
        "model": "open_clip ViT-B-32 (laion2b_s34b_b79k)",
        "clip_positive_prompts": [
            "a large mirror reflecting the room",
            "a glass door in an indoor space",
            "a mirrored closet door",
            "a glass shower enclosure or glass shower wall",
            "a room seen through a glass partition",
            "reflective glass surface showing reflections",
            "a frosted glass door",
            "a sliding glass door indoors",
            "floor to ceiling mirror on a wall",
            "a bathroom with a large mirror above the sink",
        ],
        "clip_negative_prompts": [
            "an open doorway leading into another room",
            "a door frame with a view into another indoor space",
            "a room entrance without glass or mirrors",
            "a hallway with an open door at the end",
        ],
        "specular_thresholds": {
            "value_min": 0.85,
            "saturation_max": 0.15,
        },
        "composite_weights": {
            "clip_differential_percentile": 0.50,
            "clip_max_positive_percentile": 0.30,
            "specular_percentile": 0.20,
        },
        "flagged_percentile_threshold": 85,
        "runtime_seconds": summary["elapsed_seconds"],
        "input": summary["total_images"],
        "clip_flagged": summary["flagged_count"],
        "vlm_text_flagged_additional": {
            "vlm_glass_any_room": 47,
            "vlm_mirror_nonbathroom": 51,
            "total_vlm_only": 98,
            "rationale": (
                "VLM triage reason text was mined for 'glass', 'mirror', and 'reflect' "
                "keywords. Bathroom mirrors ('sink and mirror') are standard fixtures and "
                "kept — only 'mirror'/'reflect' in non-bathroom contexts (mirrored closets, "
                "living room mirrors) are flagged. 'Glass' mentions in any room are flagged "
                "(glass doors, glass block walls, glass partitions)."
            ),
        },
        "top_clip_prompt_hits": summary["top_flagged_prompts"],
        "output_paths": {
            "glass_scores": "data/glass_filter/glass_scores.json",
            "flagged_images": "data/glass_filter/flagged_images.json",
            "clean_images": "data/glass_filter/clean_images.json",
            "removal_manifest": "data/glass_filter/removal_manifest.json",
            "summary": "data/glass_filter/summary.json",
        },
    }


def build_stage_6() -> dict:
    """Stage 6: Room type refinement — remove hallways and closets."""
    return {
        "stage": 6,
        "name": "room_type_refinement",
        "date": "2026-03-21",
        "description": (
            "Second-pass room type filter removing hallways and closets from the "
            "accepted set. Hallways are transitional corridor spaces, not destination "
            "rooms — outpainting through a doorway into a hallway produces an elongated "
            "corridor with ambiguous depth, not a furnished room. Closets are small "
            "enclosed spaces with limited visual diversity and outpainting value. "
            "Both were initially accepted in Stage 2 (room_type_filter) but upon "
            "inspection of the final corpus, removing them improves dataset quality "
            "for the FLUX Fill outpainting task. The accepted set now contains only "
            "destination rooms: living room, bathroom, bedroom, dining room, kitchen, "
            "office, and library."
        ),
        "removed_room_types": {
            "hallway": 474,
            "closet": 285,
        },
        "note": (
            "Some hallway/closet images were already removed by Stage 5 (glass filter) — "
            "counts here are net additional removals beyond glass filtering. "
            "Original hallway count was 489, closet was 339; 15 hallway and 54 closet "
            "images were already caught by the glass/reflective filter."
        ),
        "final_accepted_room_types": [
            "bathroom",
            "bedroom",
            "dining room",
            "kitchen",
            "library",
            "living room",
            "office",
        ],
    }


def compute_final_stats(
    remaining: list[str], triage: dict[str, dict]
) -> dict:
    """Compute comprehensive statistics for the final dataset."""
    room_counts = Counter()
    pose_counts = Counter()
    building_counts = Counter()
    building_room = {}

    for img in remaining:
        parsed = parse_image_name(img)
        bld = parsed["building_id"]
        pose = parsed["pose_index"]

        rec = triage.get(img, {})
        room = rec.get("q3", {}).get("room", "unknown")

        room_counts[room] += 1
        pose_counts[f"pose_{pose}"] += 1
        building_counts[bld] += 1
        building_room.setdefault(bld, Counter())[room] += 1

    total = len(remaining)
    buildings = sorted(building_counts.keys())

    counts_list = list(building_counts.values())

    return {
        "total_images": total,
        "unique_buildings": len(buildings),
        "image_format": "1280x1024 PNG",
        "room_distribution": dict(room_counts.most_common()),
        "room_percentages": {
            r: round(100 * c / total, 1) for r, c in room_counts.most_common()
        },
        "pose_distribution": {
            p: {"count": c, "pct": round(100 * c / total, 1)}
            for p, c in sorted(pose_counts.items())
        },
        "building_statistics": {
            "count": len(buildings),
            "min_images": min(counts_list),
            "max_images": max(counts_list),
            "mean_images": round(sum(counts_list) / len(counts_list), 1),
            "median_images": int(sorted(counts_list)[len(counts_list) // 2]),
        },
        "per_building_counts": dict(sorted(building_counts.items())),
        "per_building_room_breakdown": {
            bld: dict(building_room[bld].most_common())
            for bld in sorted(building_room)
        },
    }


def update_provenance(remaining: list[str], removal_manifest: dict, triage: dict[str, dict]) -> None:
    """Update provenance.json with new stages and final dataset stats."""
    prov_path = METADATA_DIR / "provenance.json"
    prov = json.load(open(prov_path))

    # Remove any existing stages >= 5 (idempotent re-run)
    prov["pipeline"]["stages"] = [
        s for s in prov["pipeline"]["stages"] if s["stage"] < 5
    ]

    # Add new stages
    prov["pipeline"]["stages"].append(build_stage_5())
    prov["pipeline"]["stages"].append(build_stage_6())

    # Update pipeline overview
    prov["pipeline"]["overview"] = (
        "download → vlm_triage → room_type_filter → viewpoint_dedup → assembly "
        "→ glass_reflective_filter → room_type_refinement"
    )

    # Compute and set final dataset
    final_stats = compute_final_stats(remaining, triage)
    prov["final_dataset"] = final_stats

    # Add removal summary at top level
    prov["provenance_generated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    prov["removal_summary"] = {
        "total_before_filtering": removal_manifest["total_before"],
        "total_removed": removal_manifest["total_removed"],
        "total_remaining": len(remaining),
        "removal_breakdown": removal_manifest["removal_reasons"],
        "filtering_date": "2026-03-21",
    }

    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=2)
    log.info("Updated provenance.json (%d stages)", len(prov["pipeline"]["stages"]))


def update_manifests(remaining: list[str], triage: dict[str, dict]) -> None:
    """Update manifests/index.json and per-building manifests."""
    # Group remaining images by building
    by_building: dict[str, list[str]] = {}
    for img in remaining:
        bld = parse_image_name(img)["building_id"]
        by_building.setdefault(bld, []).append(img)

    # Load existing index
    index_path = MANIFESTS_DIR / "index.json"
    if index_path.exists():
        index = json.load(open(index_path))
    else:
        index = {}

    # Rebuild index
    index["generated"] = datetime.now(timezone.utc).isoformat()
    index["total_images"] = len(remaining)
    index["total_buildings"] = len(by_building)

    buildings_section = {}
    for bld in sorted(by_building):
        imgs = by_building[bld]
        room_dist = Counter()
        for img in imgs:
            rec = triage.get(img, {})
            room = rec.get("q3", {}).get("room", "unknown")
            room_dist[room] += 1

        buildings_section[bld] = {
            "manifest": f"{bld}.json",
            "num_images": len(imgs),
            "room_types": dict(room_dist.most_common()),
        }

        # Update per-building manifest if it exists
        bld_manifest_path = MANIFESTS_DIR / f"{bld}.json"
        if bld_manifest_path.exists():
            bld_manifest = json.load(open(bld_manifest_path))
            bld_manifest["num_selected_images"] = len(imgs)
            bld_manifest["selected_images"] = sorted(imgs)
            bld_manifest["room_distribution"] = dict(room_dist.most_common())
            bld_manifest["last_updated"] = datetime.now(timezone.utc).isoformat()
            with open(bld_manifest_path, "w") as f:
                json.dump(bld_manifest, f, indent=2)

    index["buildings"] = buildings_section

    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    log.info("Updated manifests/index.json (%d buildings)", len(by_building))

    # Check for buildings that had all images removed
    all_buildings_before = set()
    for p in IMAGES_DIR.glob("*.png"):
        all_buildings_before.add(parse_image_name(p.name)["building_id"])
    empty_buildings = all_buildings_before - set(by_building.keys())
    if empty_buildings:
        log.warning("Buildings with ALL images removed: %s", sorted(empty_buildings))


def quarantine_images(removed_images: dict[str, str], dry_run: bool) -> None:
    """Move removed images to data/quarantined/{reason}/."""
    # Group by reason
    by_reason: dict[str, list[str]] = {}
    for img, reason in removed_images.items():
        by_reason.setdefault(reason, []).append(img)

    total_moved = 0
    for reason, imgs in sorted(by_reason.items()):
        dest = QUARANTINE_DIR / reason
        if not dry_run:
            dest.mkdir(parents=True, exist_ok=True)

        for img in sorted(imgs):
            src = IMAGES_DIR / img
            if not src.exists():
                continue
            if dry_run:
                log.debug("  [dry-run] %s → quarantined/%s/", img, reason)
            else:
                shutil.move(str(src), str(dest / img))
            total_moved += 1

        log.info("  %s: %d images → quarantined/%s/", reason, len(imgs), reason)

    if dry_run:
        log.info("DRY RUN: would move %d images total", total_moved)
    else:
        log.info("Moved %d images to quarantine", total_moved)


def write_final_image_list(remaining: list[str]) -> None:
    """Write the final clean image list."""
    path = METADATA_DIR / "final_images.json"
    with open(path, "w") as f:
        json.dump(sorted(remaining), f, indent=2)
    log.info("Wrote final_images.json (%d images)", len(remaining))


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize dataset after filtering")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview changes without moving files or updating provenance")
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────
    removal_manifest = load_removal_manifest()
    triage = load_triage_accepted()

    removed_images = removal_manifest["removed_images"]
    remaining = removal_manifest["remaining_images"]

    log.info("Removal manifest: %d to remove, %d to keep",
             len(removed_images), len(remaining))

    # ── Verify all removed images exist on disk ──────────────────
    on_disk = {p.name for p in IMAGES_DIR.glob("*.png")}
    missing = set(removed_images.keys()) - on_disk
    if missing:
        log.warning("%d removed images not found on disk (already moved?)", len(missing))
        # Filter to only images still on disk
        removed_images = {k: v for k, v in removed_images.items() if k in on_disk}

    already_gone = set(remaining) - on_disk
    if already_gone:
        log.warning("%d remaining images not on disk", len(already_gone))
        remaining = [img for img in remaining if img in on_disk]

    # ── Print summary ────────────────────────────────────────────
    reason_counts = Counter(removed_images.values())
    print(f"\n{'='*70}")
    print(f"DATASET FINALIZATION")
    print(f"{'='*70}")
    print(f"  Before:     {removal_manifest['total_before']:>5d} images")
    print(f"  Removing:   {len(removed_images):>5d} images")
    for reason, cnt in reason_counts.most_common():
        print(f"    {reason:25s} {cnt:5d}")
    print(f"  Remaining:  {len(remaining):>5d} images")
    print(f"{'='*70}\n")

    if args.dry_run:
        log.info("DRY RUN — no files will be modified")
        return

    # ── Execute ──────────────────────────────────────────────────
    log.info("Step 1/4: Quarantining removed images...")
    quarantine_images(removed_images, dry_run=False)

    log.info("Step 2/4: Updating provenance.json...")
    update_provenance(remaining, removal_manifest, triage)

    log.info("Step 3/4: Updating manifests...")
    update_manifests(remaining, triage)

    log.info("Step 4/4: Writing final image list...")
    write_final_image_list(remaining)

    # ── Final verification ───────────────────────────────────────
    final_count = len(list(IMAGES_DIR.glob("*.png")))
    log.info("DONE — %d images remain in data/images/", final_count)
    if final_count != len(remaining):
        log.error("MISMATCH: expected %d, found %d", len(remaining), final_count)
    else:
        log.info("Verified: image count matches expected (%d)", final_count)


if __name__ == "__main__":
    main()
