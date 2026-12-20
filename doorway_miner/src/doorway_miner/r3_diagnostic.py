from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import normalize
from .three_r_scan import (
    Camera,
    DATA_ROOT,
    LABEL_TO_GROUP,
    OBB,
    _door_boxes,
    _parse_info,
    _read_image,
    _read_pose,
    _target_boxes,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Slurm required")
    scene = DATA_ROOT / args.scene_id
    groups = json.loads((scene / "semseg.v2.json").read_text())["segGroups"]
    doors, targets = _door_boxes(groups), _target_boxes(groups)
    records = []
    cards = []
    with zipfile.ZipFile(scene / "sequence.zip") as archive:
        info = _parse_info(archive.read("_info.txt").decode())
        for frame_index in range(0, info["frame_count"], 4):
            pose = _read_pose(archive, frame_index)
            if pose is None:
                continue
            camera = Camera(pose, info["intrinsics"], info["width"], info["height"])
            for door in doors:
                vertical = int(np.argmax(np.abs(door.axes[:, 2])))
                horizontal = [axis for axis in range(3) if axis != vertical]
                normal_axis = min(horizontal, key=lambda axis: door.lengths_m[axis])
                normal = door.axes[normal_axis]
                camera_side = float((camera.eye_m - door.center_m) @ normal)
                door_alignment = float(camera.forward @ normalize(door.center_m - camera.eye_m))
                door_px, door_z = camera.project(door.corners())
                for target in targets:
                    target_side = float((target.center_m - door.center_m) @ normal)
                    target_alignment = float(camera.forward @ normalize(target.center_m - camera.eye_m))
                    records.append(
                        {
                            "frame": frame_index,
                            "door_id": door.object_id,
                            "target_id": target.object_id,
                            "target_label": target.label,
                            "door_alignment": door_alignment,
                            "target_alignment": target_alignment,
                            "camera_side": camera_side,
                            "target_side": target_side,
                            "opposite": camera_side * target_side < 0,
                            "eye": camera.eye_m.tolist(),
                            "door_depth": float(np.median(door_z[door_z > 0])) if np.any(door_z > 0) else None,
                            "door_px_minmax": [
                                float(door_px[:, 0].min()),
                                float(door_px[:, 1].min()),
                                float(door_px[:, 0].max()),
                                float(door_px[:, 1].max()),
                            ],
                        }
                    )
        top = sorted(records, key=lambda item: (-item["door_alignment"], -item["target_alignment"]))[:12]
        for item in top:
            rgb = _read_image(archive, f"frame-{item['frame']:06d}.color.jpg").convert("RGB")
            draw = ImageDraw.Draw(rgb)
            door = next(box for box in doors if box.object_id == item["door_id"])
            target = next(box for box in targets if box.object_id == item["target_id"])
            pose = _read_pose(archive, item["frame"])
            camera = Camera(pose, info["intrinsics"], info["width"], info["height"])
            for box, color in ((door, (0, 255, 80)), (target, (255, 70, 30))):
                px, z = camera.project(box.corners())
                valid = z > 0.1
                if valid.any():
                    draw.rectangle(
                        [px[valid, 0].min(), px[valid, 1].min(), px[valid, 0].max(), px[valid, 1].max()],
                        outline=color,
                        width=5,
                    )
            draw.text((10, 10), f"f{item['frame']} da={item['door_alignment']:.2f} ta={item['target_alignment']:.2f} opp={item['opposite']}", fill=(255, 255, 0))
            cards.append(rgb.resize((480, 270)))
    canvas = Image.new("RGB", (1920, 810), (20, 20, 20))
    for index, card in enumerate(cards):
        canvas.paste(card, ((index % 4) * 480, (index // 4) * 270))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output.with_suffix(".jpg"), quality=92)
    summary = {
        "scene_id": args.scene_id,
        "door_count": len(doors),
        "target_count": len(targets),
        "record_count": len(records),
        "opposite_count": sum(item["opposite"] for item in records),
        "max_door_alignment": max((item["door_alignment"] for item in records), default=None),
        "top": top,
    }
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

