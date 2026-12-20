"""Hypernym target bridge between semantic prompting and SegFormer detections.

This module provides the canonical mapping between three vocabularies:
  1. 9 fetchable-object hypernym categories (mpcat40 leaves)
  2. ADE20K-150 — SegFormer detection class names
  3. Matterport mpcat40 — ground truth semantic labels

Two distinct roles:
  **Generation pipeline** — `mpcat40_to_ade20k()` maps task targets to the
  ADE20K-150 name used in FLUX prompts.  This is the ONLY function from
  this module that enters the generation path.

  **Evaluation / reporting** — `HYPERNYM_ROOM_PRIOR` and `room_for_hypernym()`
  map hypernyms to room types for GT scene description and benchmark
  reporting.  `HYPERNYM_GROUPS` maps hypernyms to ADE20K interchange sets
  for SegFormer detection matching.  None of these enter the FLUX prompt.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical hypernym definitions
# ---------------------------------------------------------------------------
# 9 fetchable-object hypernym categories for robot "go-and-fetch" evaluation.
# Each maps to both mpcat40 leaf categories (GT vocabulary) and ADE20K class
# names (SegFormer detection vocabulary).
#
# Selection criteria (all hold for every category):
#   C1  Clear fetch / interact motivation (not structural)
#   C2  >= 50% crop coverage in Benchmark-500  (statistical power)
#   C3  >= 70% building coverage               (not a dataset artefact)
#   C4  >= 20 room types                       (cross-environment generality)
#   C5  Detectable by SegFormer ADE20K-150

HYPERNYM_GROUPS: dict[str, dict[str, list[str]]] = {
    "seating": {
        "mpcat40": ["chair", "sofa", "cushion", "seating"],
        "ade20k":  ["chair", "sofa", "armchair", "seat", "bench",
                    "swivel chair", "ottoman", "cushion"],
    },
    "cabinetry": {
        "mpcat40": ["cabinet", "chest_of_drawers"],
        "ade20k":  ["cabinet", "wardrobe", "chest of drawers"],
    },
    "sink": {
        "mpcat40": ["sink"],
        "ade20k":  ["sink"],
    },
    "table": {
        "mpcat40": ["table", "counter"],
        "ade20k":  ["table", "desk", "counter", "countertop",
                    "coffee table", "kitchen island"],
    },
    "shelving": {
        "mpcat40": ["shelving"],
        "ade20k":  ["shelf", "bookcase", "case"],
    },
    "bed": {
        "mpcat40": ["bed"],
        "ade20k":  ["bed", "cradle"],
    },
    "plant": {
        "mpcat40": ["plant"],
        "ade20k":  ["plant", "flower", "palm"],
    },
    "screen": {
        "mpcat40": ["tv_monitor"],
        "ade20k":  ["television receiver", "monitor", "screen",
                    "computer", "crt screen"],
    },
    "kitchen_appliance": {
        "mpcat40": ["appliances"],
        "ade20k":  ["refrigerator", "stove", "oven", "microwave",
                    "dishwasher", "washer"],
    },
}

HYPERNYM_NAMES: list[str] = sorted(HYPERNYM_GROUPS.keys())

# ---------------------------------------------------------------------------
# Logit-boost prior for SegFormer detection (Bayesian logit adjustment)
# ---------------------------------------------------------------------------
# Since we KNOW the target object from the VLM prompt, we add a logit bias
# to the target classes before softmax.  This shifts the prior:
#     P(target | image) ∝ exp(logit_target + boost) / Σ exp(logit_c + b_c)
#
# Calibrated via sweep on 100-sample ablation (tools/logit_boost_sweep.py).
# Smallest boost achieving ≥95% detection rate per hypernym.
#
# DISABLED (all set to 0): False-positive analysis showed aggressive boosts
# (b≥4) reclassify floor/wall pixels as targets — e.g. table b=10 paints 25
# floor regions as table, shelving b=8 paints 27 wall regions as shelf.
# See conversation log 2026-04-11.  Honest detection rates used instead.

SEGFORMER_LOGIT_BOOST: dict[str, float] = {
    "bed":               0.0,
    "cabinetry":         0.0,
    "kitchen_appliance": 0.0,
    "plant":             0.0,
    "screen":            0.0,
    "seating":           0.0,
    "shelving":          0.0,
    "sink":              0.0,
    "table":             0.0,
}


# ---------------------------------------------------------------------------
# mpcat40 → primary ADE20K name (for prompt construction)
# ---------------------------------------------------------------------------
# Maps each Matterport mpcat40 task target category to the ADE20K-150 name
# that best represents it.  Used to ensure the EXACT target object from the
# benchmark task appears in the FLUX prompt — not just the hypernym group.
#
# Most mpcat40 names have a 1:1 ADE20K equivalent (e.g. "bed" → "bed",
# "sofa" → "sofa").  The exceptions are:
#   - appliances  → None (use raw_label; these are specific appliances)
#   - seating     → "bench" (mpcat40 "seating" = bench/dining bench)
#   - shelving    → "shelf" (ADE20K name for the shelving concept)
#   - tv_monitor  → "monitor" (closest ADE20K match)

MPCAT40_TO_ADE20K: dict[str, str | None] = {
    # Direct 1:1 matches (mpcat40 name == ADE20K name or underscore→space)
    "bed":              "bed",
    "cabinet":          "cabinet",
    "chair":            "chair",
    "chest_of_drawers": "chest of drawers",
    "counter":          "counter",
    "cushion":          "cushion",
    "plant":            "plant",
    "sink":             "sink",
    "sofa":             "sofa",
    "table":            "table",
    # Non-trivial mappings
    "seating":          "bench",          # mpcat40 "seating" = bench/dining bench
    "shelving":         "shelf",          # ADE20K has "shelf" not "shelving"
    "tv_monitor":       "monitor",        # ADE20K has "monitor" / "television receiver"
    # Generic category — specific appliance comes from raw_label
    "appliances":       None,             # resolved per-task from raw_label
}

# raw_label → ADE20K for appliances (where mpcat40 is generic)
_RAW_LABEL_TO_ADE20K: dict[str, str] = {
    "fridge": "refrigerator",
    "refrigerator": "refrigerator",
    "stove": "stove",
    "range": "stove",
    "oven": "oven",
    "microwave": "microwave",
    "washing machine": "washer",
    "dishwasher": "dishwasher",
}


def mpcat40_to_ade20k(mpcat40_name: str, raw_label: str = "") -> str:
    """Map a task's mpcat40 name to its primary ADE20K-150 prompt name.

    For most categories this is a direct mapping.  For 'appliances',
    falls back to raw_label → ADE20K lookup.  Returns the mpcat40 name
    (underscore→space) as a last resort.
    """
    ade = MPCAT40_TO_ADE20K.get(mpcat40_name)
    if ade is not None:
        return ade
    # Appliances: use raw_label
    if raw_label:
        rl = raw_label.strip().lower()
        mapped = _RAW_LABEL_TO_ADE20K.get(rl)
        if mapped:
            return mapped
    # Fallback: clean the mpcat40 name itself
    return mpcat40_name.replace("_", " ")


__all__ = [
    "HYPERNYM_GROUPS",
    "HYPERNYM_NAMES",
    "MPCAT40_TO_ADE20K",
    "SEGFORMER_LOGIT_BOOST",
    "mpcat40_to_ade20k",
]
