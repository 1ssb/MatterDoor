#!/usr/bin/env python3
"""
Post-triage viewpoint deduplication.

Each Matterport viewpoint has 6 poses (i1_0..i1_5) — different rotations from
the same position. When multiple poses pass triage, they show the same doorway
from slightly different angles. Keep only the best 1 per viewpoint.

Selection heuristic (no extra VLM calls):
  - Prefer poses where Q3 room answer matches a known room type cleanly
  - Among ties, prefer lower pose index (more canonical/frontal)

Also reports building-level room clustering for manual review of potential
cross-viewpoint duplicates (different positions seeing the same doorway).

Usage:
    conda run -n flux-fill-outpaint python scripts/dedup_viewpoints.py
    conda run -n flux-fill-outpaint python scripts/dedup_viewpoints.py --dry-run
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("dedup")

REPO_ROOT = Path(__file__).resolve().parent.parent
TRIAGE_DIR = REPO_ROOT / "data" / "all_i1" / "triage"
MANIFEST_PATH = REPO_ROOT / "data" / "all_i1" / "manifest.json"

ACCEPTED_ROOMS = {
    "living room", "bathroom", "bedroom", "closet",
    "kitchen", "hallway", "dining room", "office", "library",
}


def parse_image_name(name: str) -> tuple[str, str, int]:
    """Parse flat_name → (building_id, viewpoint, pose)."""
    base = name.replace(".png", "")
    prefix, pose_str = base.rsplit("_i1_", 1)
    pose = int(pose_str)
    # prefix = building_viewpoint — but building can contain '_'
    # We know all buildings from manifest; simplest: split on first '_' after
    # the building ID pattern. Building IDs are 11 chars in Matterport.
    # Actually the format is {building}_{viewpoint}_i1_{pose}
    # Building IDs vary in length. Use manifest to resolve.
    return prefix, pose


def pick_best_pose(candidates: list[tuple[int, dict]]) -> tuple[int, dict]:
    """Pick the best pose from a group of (pose, result) for same viewpoint.

    Heuristic:
    1. Prefer clean room match (Q3 room in VALID_ROOMS)
    2. Among ties, prefer lower pose index (tends to be more frontal)
    """
    def score(pose_result):
        pose, r = pose_result
        room = r.get("q3", {}).get("room", "")
        s = 0
        if room in ACCEPTED_ROOMS:
            s += 10
        # Tie-break: lower pose preferred
        s -= pose * 0.1
        return s

    return max(candidates, key=score)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Deduplicate accepted images by viewpoint")
    parser.add_argument("--dry-run", action="store_true", help="Report only, don't write")
    args = parser.parse_args()

    # Load triage accepted
    accepted_path = TRIAGE_DIR / "accepted.json"
    if not accepted_path.exists():
        log.error("No accepted.json found — run vlm_triage_filter.py first")
        return

    accepted_raw = json.loads(accepted_path.read_text())
    accepted = [
        r for r in accepted_raw
        if r.get("q3", {}).get("room", "?") in ACCEPTED_ROOMS
    ]
    log.info("Loaded %d accepted images (%d raw, %d after room filter)",
             len(accepted), len(accepted_raw), len(accepted))

    # Group by (building_viewpoint) — the part before _i1_
    viewpoint_groups = defaultdict(list)
    for r in accepted:
        name = r["image"]
        prefix, pose = parse_image_name(name)
        viewpoint_groups[prefix].append((pose, r))

    log.info("Unique viewpoints: %d (from %d images)", len(viewpoint_groups), len(accepted))

    # Pick best per viewpoint
    deduped = []
    dropped = []
    for vp, candidates in sorted(viewpoint_groups.items()):
        best_pose, best_result = pick_best_pose(candidates)
        deduped.append(best_result)
        for pose, r in candidates:
            if r["image"] != best_result["image"]:
                dropped.append({
                    "image": r["image"],
                    "kept": best_result["image"],
                    "reason": "viewpoint_duplicate",
                })

    savings = len(accepted) - len(deduped)
    log.info("After dedup: %d images (-%d, %.1f%% reduction)",
             len(deduped), savings, savings / len(accepted) * 100 if accepted else 0)

    # Write outputs
    if not args.dry_run:
        out = {
            "before": len(accepted),
            "after": len(deduped),
            "savings": savings,
            "deduped": deduped,
            "dropped": dropped,
        }
        out_path = TRIAGE_DIR / "deduped_accepted.json"
        out_path.write_text(json.dumps(out, indent=2))
        log.info("\nWrote %s", out_path)

        # Room distribution after dedup
        rooms = defaultdict(int)
        for r in deduped:
            rm = r.get("q3", {}).get("room", "?")
            rooms[rm] += 1

        log.info("\nRoom distribution (after dedup):")
        for rm, c in sorted(rooms.items(), key=lambda x: -x[1]):
            log.info("  %s: %d", rm, c)
    else:
        log.info("(dry run — no files written)")

    log.info("\n" + "=" * 60)
    log.info("DEDUP SUMMARY: %d → %d images (%.1f%% reduction)",
             len(accepted), len(deduped),
             savings / len(accepted) * 100 if accepted else 0)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
