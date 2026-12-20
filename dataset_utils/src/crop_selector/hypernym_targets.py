"""Canonical hypernym bridge for crop selection and outpaint verification.

This module keeps the 10-category hypernym vocabulary in one place inside the
`crop_selector` package so ranking, evaluation, and verification code do not
depend on ambiguous `sys.path` ordering.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


HYPERNYM_GROUPS: dict[str, dict[str, list[str]]] = {
    "seating": {
        "mpcat40": ["chair", "sofa", "cushion", "seating"],
        "ade20k": [
            "chair",
            "sofa",
            "armchair",
            "seat",
            "bench",
            "swivel chair",
            "ottoman",
            "cushion",
        ],
    },
    "cabinetry": {
        "mpcat40": ["cabinet", "chest_of_drawers"],
        "ade20k": ["cabinet", "wardrobe", "chest of drawers"],
    },
    "sink": {
        "mpcat40": ["sink"],
        "ade20k": ["sink"],
    },
    "table": {
        "mpcat40": ["table", "counter"],
        "ade20k": [
            "table",
            "desk",
            "counter",
            "countertop",
            "coffee table",
            "kitchen island",
        ],
    },
    "shelving": {
        "mpcat40": ["shelving"],
        "ade20k": ["shelf", "bookcase", "case"],
    },
    "bed": {
        "mpcat40": ["bed"],
        "ade20k": ["bed", "cradle"],
    },
    "plant": {
        "mpcat40": ["plant"],
        "ade20k": ["plant", "flower", "palm"],
    },
    "screen": {
        "mpcat40": ["tv_monitor"],
        "ade20k": [
            "television receiver",
            "monitor",
            "screen",
            "computer",
            "crt screen",
        ],
    },
    "kitchen_appliance": {
        "mpcat40": ["appliances"],
        "ade20k": [
            "refrigerator",
            "stove",
            "oven",
            "microwave",
            "dishwasher",
            "washer",
        ],
    },
}

HYPERNYM_NAMES: list[str] = sorted(HYPERNYM_GROUPS.keys())

MPCAT40_TO_HYPERNYM: dict[str, str] = {}
ADE20K_TO_HYPERNYM: dict[str, str] = {}
for hypernym, vocabs in HYPERNYM_GROUPS.items():
    for leaf in vocabs["mpcat40"]:
        MPCAT40_TO_HYPERNYM[leaf] = hypernym
    for cls_name in vocabs["ade20k"]:
        ADE20K_TO_HYPERNYM[cls_name.lower()] = hypernym


def mpcat40_to_hypernym(category: str) -> str | None:
    return MPCAT40_TO_HYPERNYM.get(category)


def ade20k_to_hypernym(class_name: str) -> str | None:
    return ADE20K_TO_HYPERNYM.get(class_name.lower().strip())


def mpcat40_set_to_hypernyms(categories: set[str] | list[str]) -> set[str]:
    return {
        MPCAT40_TO_HYPERNYM[category]
        for category in categories
        if category in MPCAT40_TO_HYPERNYM
    }


def segmentation_groups_to_hypernyms(group_names: list[str]) -> set[str]:
    return {name.lower() for name in group_names if name.lower() in HYPERNYM_GROUPS}


@dataclass
class VerificationResult:
    image_id: str
    predicted_hypernyms: list[str]
    detected_hypernyms: list[str]
    gt_hypernyms: list[str]
    tp_predicted: list[str] = field(default_factory=list)
    fp_predicted: list[str] = field(default_factory=list)
    fn_detected: list[str] = field(default_factory=list)
    tp_gt: list[str] = field(default_factory=list)
    fp_gt: list[str] = field(default_factory=list)
    fn_gt: list[str] = field(default_factory=list)
    generation_quality: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "predicted_hypernyms": self.predicted_hypernyms,
            "detected_hypernyms": self.detected_hypernyms,
            "gt_hypernyms": self.gt_hypernyms,
            "tp_predicted": self.tp_predicted,
            "fp_predicted": self.fp_predicted,
            "fn_detected": self.fn_detected,
            "tp_gt": self.tp_gt,
            "fp_gt": self.fp_gt,
            "fn_gt": self.fn_gt,
            "generation_quality": round(self.generation_quality, 4),
        }


def verify_predictions(
    image_id: str,
    predicted_hypernyms: list[str],
    detected_group_names: list[str],
    gt_hypernyms: list[str] | None = None,
) -> VerificationResult:
    pred_set = set(predicted_hypernyms)
    det_set = segmentation_groups_to_hypernyms(detected_group_names)
    gt_set = set(gt_hypernyms or [])

    result = VerificationResult(
        image_id=image_id,
        predicted_hypernyms=sorted(pred_set),
        detected_hypernyms=sorted(det_set),
        gt_hypernyms=sorted(gt_set),
        tp_predicted=sorted(pred_set & det_set),
        fp_predicted=sorted(pred_set - det_set),
        fn_detected=sorted(det_set - pred_set),
    )

    if gt_set:
        result.tp_gt = sorted(det_set & gt_set)
        result.fp_gt = sorted(det_set - gt_set)
        result.fn_gt = sorted(gt_set - det_set)
        result.generation_quality = len(result.tp_gt) / max(1, len(gt_set))

    return result


def load_segmentation_detections(scene_dir: Path) -> dict[str, set[str]]:
    """Load hypernym detections from sample-level segmentation outputs."""
    outputs_dir = scene_dir / "outputs"
    if not outputs_dir.exists():
        outputs_dir = scene_dir

    per_sample: dict[str, set[str]] = {}
    union: set[str] = set()
    for seg_json in sorted(outputs_dir.glob("sample_*/segmentation_data.json")):
        sample_name = seg_json.parent.name
        try:
            with open(seg_json) as f:
                data = json.load(f)
            group_names = [obj["name"] for obj in data.get("objects_detected", [])]
            hypernyms = segmentation_groups_to_hypernyms(group_names)
            per_sample[sample_name] = hypernyms
            union |= hypernyms
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning("Failed to read %s: %s", seg_json, exc)

    per_sample["union"] = union
    return per_sample


def load_vlm_predictions(benchmark_jsonl: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with open(benchmark_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            image_id = record["image_id"]
            records[image_id] = {
                "predicted_hypernyms": record.get("predicted_hypernyms", []),
                "hyp_gt": record.get("hyp_gt", []),
                "hyp_gt_all": record.get("hyp_gt_all", []),
                "building_id": record.get("building_id", ""),
                "room_type": record.get("room_type", ""),
            }
    return records


def verify_scene(
    scene_dir: Path,
    image_id: str,
    vlm_record: dict[str, Any],
) -> VerificationResult:
    detections = load_segmentation_detections(scene_dir)
    detected = sorted(detections.get("union", set()))
    return verify_predictions(
        image_id=image_id,
        predicted_hypernyms=vlm_record.get("predicted_hypernyms", []),
        detected_group_names=detected,
        gt_hypernyms=vlm_record.get("hyp_gt", []),
    )


__all__ = [
    "ADE20K_TO_HYPERNYM",
    "HYPERNYM_GROUPS",
    "HYPERNYM_NAMES",
    "MPCAT40_TO_HYPERNYM",
    "VerificationResult",
    "ade20k_to_hypernym",
    "load_segmentation_detections",
    "load_vlm_predictions",
    "mpcat40_set_to_hypernyms",
    "mpcat40_to_hypernym",
    "segmentation_groups_to_hypernyms",
    "verify_predictions",
    "verify_scene",
]
