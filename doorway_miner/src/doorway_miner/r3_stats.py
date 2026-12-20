from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .three_r_scan import DATA_ROOT, LABEL_TO_GROUP, TRAIN_SPLIT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1200)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Slurm required")
    scene_ids = [line.strip() for line in TRAIN_SPLIT.read_text().splitlines() if line.strip()][: args.limit]
    distributions = {"floor_count": Counter(), "door_count": Counter(), "target_count": Counter()}
    eligible: list[dict] = []
    missing = 0
    label_counts: Counter[str] = Counter()
    for scene_id in scene_ids:
        path = DATA_ROOT / scene_id / "semseg.v2.json"
        if not path.is_file():
            missing += 1
            continue
        groups = json.loads(path.read_text()).get("segGroups", [])
        labels = [str(group.get("label", "")).lower().strip() for group in groups]
        label_counts.update(labels)
        floors = sum(label.startswith("floor") for label in labels)
        doors = labels.count("door")
        targets = sum(label in LABEL_TO_GROUP for label in labels)
        distributions["floor_count"][floors] += 1
        distributions["door_count"][doors] += 1
        distributions["target_count"][targets] += 1
        if floors >= 2 and doors >= 1 and targets >= 1:
            eligible.append(
                {"scene_id": scene_id, "floor_count": floors, "door_count": doors, "target_count": targets}
            )
    result = {
        "schema_version": 1,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "scenes_requested": len(scene_ids),
        "missing_semseg": missing,
        "eligible_scene_count": len(eligible),
        "eligible_scenes": eligible,
        "distributions": {
            name: {str(key): value for key, value in sorted(counts.items())}
            for name, counts in distributions.items()
        },
        "top_labels": label_counts.most_common(100),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"eligible": len(eligible), "scanned": len(scene_ids)}))


if __name__ == "__main__":
    main()

