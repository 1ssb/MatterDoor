from __future__ import annotations

import argparse
import json
from pathlib import Path

from .structured3d import MiningConfig, mine_and_package
from .three_r_scan import ThreeRScanConfig, mine_and_package as mine_3rscan
from .matterdoor_recovery import recover as recover_matterdoor


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine auditable 3D doorway-view tasks")
    subparsers = parser.add_subparsers(dest="command", required=True)
    mine = subparsers.add_parser("structured3d", help="mine Structured3D training scenes")
    mine.add_argument("--output", type=Path, required=True)
    mine.add_argument("--scene-start", type=int, default=0)
    mine.add_argument("--max-scenes", type=int, default=3000)
    mine.add_argument("--target-count", type=int, default=3000)
    mine.add_argument("--candidate-limit", type=int, default=25000)
    mine.add_argument("--task-prefix", default="s3d_door")
    r3 = subparsers.add_parser("3rscan", help="mine the official 3RScan training split")
    r3.add_argument("--output", type=Path, required=True)
    r3.add_argument("--max-scenes", type=int, default=600)
    r3.add_argument("--target-count", type=int, default=600)
    r3.add_argument("--candidate-limit", type=int, default=4000)
    r3.add_argument("--frame-stride", type=int, default=6)
    matterdoor = subparsers.add_parser(
        "matterdoor-recover", help="recover the exhaustive manual-crop MatterDoor pool"
    )
    matterdoor.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "structured3d":
        config = MiningConfig(
            scene_start=args.scene_start,
            max_scenes=args.max_scenes,
            target_count=args.target_count,
            candidate_limit=args.candidate_limit,
            task_prefix=args.task_prefix,
        )
        print(json.dumps(mine_and_package(args.output, config), indent=2, sort_keys=True))
    elif args.command == "3rscan":
        config = ThreeRScanConfig(
            max_scenes=args.max_scenes,
            target_count=args.target_count,
            candidate_limit=args.candidate_limit,
            frame_stride=args.frame_stride,
        )
        print(json.dumps(mine_3rscan(args.output, config), indent=2, sort_keys=True))
    elif args.command == "matterdoor-recover":
        print(json.dumps(recover_matterdoor(args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
