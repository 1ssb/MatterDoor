"""Canonical taxonomy: 9 hypernyms + 6 rooms + all collapse maps.

Single source of truth for every hypernym / room / label mapping used across
the pipeline, benchmark, metrics, and paper.  All other modules import from
here — do not redefine these constants elsewhere.

Human-readable provenance: see `docs/TAXONOMY.md`.

Three vocabularies bridged by this module:
  1. 9 fetchable hypernym categories (generation + evaluation targets)
  2. ADE20K-150 class names         (SegFormer detection vocabulary)
  3. Matterport mpcat40 leaves      (ground-truth semantic labels)

Plus the canonical 6-room consolidation of MP3D's 30 raw room labels.

Migration notes
  2026-04-21  Hypernym `table` renamed to `surface`.
              Covers tables, desks, counters, and all flat utility surfaces —
              the previous name was too narrow (dining-centric) and conflicted
              with English 'table' in data structures and docs.
  2026-04-21  Room `utility` renamed to `other_rooms`.
              Clearer catch-all for service / transit / storage / outdoor /
              ambiguous spaces.  The old name collided with the concept of
              'utility surfaces' and was semantically ambiguous.
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# 1. HYPERNYMS — 9 fetchable object categories
# ═══════════════════════════════════════════════════════════════════════════
# Selection criteria (all must hold):
#   C1  Clear fetch / interact motivation (not structural)
#   C2  >= 50% crop coverage in MatterDoor-505         (statistical power)
#   C3  >= 70% building coverage                        (not dataset artefact)
#   C4  >= 20 room types                                (cross-env generality)
#   C5  Detectable by SegFormer ADE20K-150
#
# Decision log (see docs/TAXONOMY.md §5 for full history):
#   2026-04-21  Dropped `towel`.  SegFormer ADE20K-150 cannot reliably detect
#               towel; 0/8 detection rate observed in VLM study.  Empirical
#               prior still exists in raw MP3D CSV but is unusable for
#               generation + detection.
#   2026-03-16  Restructure from earlier 11-category set.  Dropped stairs,
#               fireplace, bath, toilet (structural/plumbing, not fetchable).
#               Split storage → shelving + cabinetry (open vs closed).
#               Split appliance → kitchen_appliance + screen.  Added plant.

HYPERNYMS: tuple[str, ...] = (
    "bed",
    "cabinetry",
    "kitchen_appliance",
    "plant",
    "screen",
    "seating",
    "shelving",
    "sink",
    "surface",
)

# hypernym → {mpcat40 leaves, ADE20K class names}
HYPERNYM_GROUPS: dict[str, dict[str, list[str]]] = {
    "bed": {
        "mpcat40": ["bed"],
        "ade20k":  ["bed", "cradle"],
    },
    "cabinetry": {
        "mpcat40": ["cabinet", "chest_of_drawers"],
        "ade20k":  ["cabinet", "wardrobe", "chest of drawers"],
    },
    "kitchen_appliance": {
        "mpcat40": ["appliances"],
        "ade20k":  ["refrigerator", "stove", "oven", "microwave",
                    "dishwasher", "washer"],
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
    "seating": {
        "mpcat40": ["chair", "sofa", "cushion", "seating", "stool"],
        "ade20k":  ["chair", "sofa", "armchair", "seat", "bench",
                    "swivel chair", "ottoman", "cushion", "stool"],
    },
    "shelving": {
        "mpcat40": ["shelving"],
        "ade20k":  ["shelf", "bookcase", "case"],
    },
    "sink": {
        "mpcat40": ["sink"],
        "ade20k":  ["sink"],
    },
    "surface": {
        "mpcat40": ["table", "counter"],
        "ade20k":  ["table", "desk", "counter", "countertop",
                    "coffee table", "kitchen island"],
    },
}

assert tuple(sorted(HYPERNYM_GROUPS.keys())) == HYPERNYMS, \
    "HYPERNYM_GROUPS keys must match HYPERNYMS"

# Sorted list — convenience for matrix columns etc.
HYPERNYM_NAMES: list[str] = list(HYPERNYMS)

# Derived reverse maps
MPCAT40_TO_HYPERNYM: dict[str, str] = {
    leaf: hyp
    for hyp, vocabs in HYPERNYM_GROUPS.items()
    for leaf in vocabs["mpcat40"]
}
ADE20K_TO_HYPERNYM: dict[str, str] = {
    name.lower(): hyp
    for hyp, vocabs in HYPERNYM_GROUPS.items()
    for name in vocabs["ade20k"]
}


# ═══════════════════════════════════════════════════════════════════════════
# 2. ROOMS — 6 canonical room categories
# ═══════════════════════════════════════════════════════════════════════════
# Consolidates the 30 raw MP3D room_label values (plus VLM freeform variants)
# into 6 canonical categories used by evaluation, priors, and reporting.
#
# Conservative collapse policy:
#   bathroom  — only bathroom / toilet
#   bedroom   — only bedroom
#   kitchen   — only kitchen
#   living    — only living_room / lounge / rec_room / tv_room
#   office    — only office / meetingroom
#   other_rooms — catch-all for every remaining raw MP3D room label

ROOMS: tuple[str, ...] = (
    "bathroom",
    "bedroom",
    "kitchen",
    "living",
    "office",
    "other_rooms",
)

MP3D_ROOM_TO_ROOM: dict[str, str] = {
    # bathroom — only direct bathroom labels
    "bathroom":     "bathroom",
    "toilet":       "bathroom",
    # bedroom
    "bedroom":      "bedroom",
    # kitchen — only direct kitchen labels
    "kitchen":      "kitchen",
    # living — direct lounge / TV / recreation spaces
    "living_room":  "living",
    "lounge":       "living",
    "tv_room":      "living",
    "rec_room":     "living",
    # office — only direct work / meeting spaces
    "office":       "office",
    "meetingroom":  "office",
    # other_rooms — service / transit / storage / outdoor / ambiguous,
    # plus conservative spillover from rooms we no longer merge upward.
    "spa":          "other_rooms",
    "bar":          "other_rooms",
    "familyroom":   "other_rooms",
    "dining_room":  "other_rooms",
    "dining_booth": "other_rooms",
    "porch":        "other_rooms",
    "balcony":      "other_rooms",
    "gym":          "other_rooms",
    "classroom":    "other_rooms",
    "library":      "other_rooms",
    "closet":       "other_rooms",
    "laundryroom":  "other_rooms",
    "hallway":      "other_rooms",
    "entryway":     "other_rooms",
    "stairs":       "other_rooms",
    "utility":      "other_rooms",
    "garage":       "other_rooms",
    "outdoor":      "other_rooms",
    "junk":         "other_rooms",
    "other":        "other_rooms",
}

# VLM freeform room strings → MP3D raw canonical form.  VLMs emit phrasing
# like "living room", "Living-Room", "meeting-room" that must normalise to
# the MP3D raw vocabulary before the room collapse.
_VLM_ROOM_ALIASES: dict[str, str] = {
    "livingroom":    "living_room",
    "living":        "living_room",
    "family_room":   "familyroom",
    "meeting_room":  "meetingroom",
    "laundry_room":  "laundryroom",
    "laundry":       "laundryroom",
    "dining":        "dining_room",
    "rec":           "rec_room",
    "recreation":    "rec_room",
    "recreation_room": "rec_room",
    "tvroom":        "tv_room",
    "bath":          "bathroom",
    "bed":           "bedroom",
    "wc":            "toilet",
    "restroom":      "toilet",
}

# Annotation-level room groups remain separate from the raw MP3D room collapse
# above. These are broader supervision buckets used in chain annotations.
ROOM_GROUP_TO_CANONICAL: dict[str, str] = {
    "bedroom": "bedroom",
    "kitchen": "kitchen",
    "living_space": "living",
    "office_space": "office",
    "utility": "other_rooms",
}


def normalize_raw_room_label(raw: str | None) -> str:
    """Normalize a raw MP3D/VLM room string without collapsing to canonical.

    This strips archival prefixes found in compact house JSONs, normalizes
    whitespace/hyphen variants, and resolves VLM freeform aliases back to the
    MP3D raw-room vocabulary.
    """
    if not raw:
        return ""
    key = raw.strip().lower().replace(" ", "_").replace("-", "_")
    while key.startswith("archived_"):
        key = key[len("archived_"):]
    while "__" in key:
        key = key.replace("__", "_")
    return _VLM_ROOM_ALIASES.get(key, key)


def normalize_room(raw: str | None) -> str:
    """Map any room string (MP3D raw, VLM freeform) to a canonical ROOM.

    Unknown strings fall through to "other_rooms" with a warning.
    Empty or None → other_rooms.
    """
    if not raw:
        return "other_rooms"
    key = normalize_raw_room_label(raw)
    # Already a canonical room — return directly (idempotent).
    if key in ROOMS:
        return key
    if key in ROOM_GROUP_TO_CANONICAL:
        return ROOM_GROUP_TO_CANONICAL[key]
    if key in MP3D_ROOM_TO_ROOM:
        return MP3D_ROOM_TO_ROOM[key]
    logger.warning("Unknown room label %r → 'other_rooms'", raw)
    return "other_rooms"


# ═══════════════════════════════════════════════════════════════════════════
# 3. FLUX prompt construction — mpcat40 → ADE20K primary name
# ═══════════════════════════════════════════════════════════════════════════
# The benchmark task specifies an mpcat40 target; the FLUX prompt uses the
# ADE20K-150 name that SegFormer expects.  Most mappings are 1:1.

MPCAT40_TO_ADE20K: dict[str, str | None] = {
    # Direct 1:1 matches
    "bed":              "bed",
    "cabinet":          "cabinet",
    "chair":            "chair",
    "chest_of_drawers": "chest of drawers",
    "counter":          "counter",
    "cushion":          "cushion",
    "plant":            "plant",
    "sink":             "sink",
    "sofa":             "sofa",
    "stool":            "stool",
    "table":            "table",
    # Non-trivial mappings
    "seating":          "bench",      # mpcat40 "seating" = bench/dining bench
    "shelving":         "shelf",      # ADE20K uses "shelf"
    "tv_monitor":       "monitor",    # closest ADE20K for tv/monitor
    # Generic category — resolve via raw_label
    "appliances":       None,
}

# raw_label → ADE20K for generic "appliances" category
_RAW_LABEL_TO_ADE20K: dict[str, str] = {
    "fridge":          "refrigerator",
    "refrigerator":    "refrigerator",
    "stove":           "stove",
    "range":           "stove",
    "oven":            "oven",
    "microwave":       "microwave",
    "washing machine": "washer",
    "dishwasher":      "dishwasher",
}


def mpcat40_to_ade20k(mpcat40_name: str, raw_label: str = "") -> str:
    """Map an mpcat40 task target to its primary ADE20K-150 prompt name."""
    ade = MPCAT40_TO_ADE20K.get(mpcat40_name)
    if ade is not None:
        return ade
    if raw_label:
        rl = raw_label.strip().lower()
        mapped = _RAW_LABEL_TO_ADE20K.get(rl)
        if mapped:
            return mapped
    return mpcat40_name.replace("_", " ")


def mpcat40_to_hypernym(category: str) -> str | None:
    return MPCAT40_TO_HYPERNYM.get(category)


def ade20k_to_hypernym(class_name: str) -> str | None:
    return ADE20K_TO_HYPERNYM.get(class_name.lower().strip())


def mpcat40_set_to_hypernyms(categories: set[str] | list[str]) -> set[str]:
    return {
        MPCAT40_TO_HYPERNYM[c] for c in categories if c in MPCAT40_TO_HYPERNYM
    }


def segmentation_groups_to_hypernyms(group_names: list[str]) -> set[str]:
    return {n.lower() for n in group_names if n.lower() in HYPERNYM_GROUPS}


# ═══════════════════════════════════════════════════════════════════════════
# 4. VLM natural-language descriptions
# ═══════════════════════════════════════════════════════════════════════════
# Plain-English phrasing for each hypernym used in VLM gating prompts.
# Taxonomy tokens like "kitchen_appliance" confuse the VLM; enumerate members.
HYPERNYM_VLM_LABELS: dict[str, str] = {
    "bed":               "a bed",
    "cabinetry":         "a cabinet, wardrobe, or chest of drawers",
    "kitchen_appliance": "a kitchen appliance such as a refrigerator, stove, oven, or microwave",
    "plant":             "a houseplant or potted plant",
    "screen":            "a television, monitor, or computer screen",
    "seating":           "a chair, sofa, armchair, or bench",
    "shelving":          "a shelf, bookcase, or shelving unit",
    "sink":              "a sink",
    "surface":           "a table, desk, counter, or other flat utility surface",
}


# ═══════════════════════════════════════════════════════════════════════════
# 5. SegFormer logit-boost prior
# ═══════════════════════════════════════════════════════════════════════════
# DISABLED (all zero).  False-positive analysis (2026-04-11) showed aggressive
# boosts (b>=4) reclassify floor/wall pixels as targets.  Honest detection
# rates used instead.

SEGFORMER_LOGIT_BOOST: dict[str, float] = {h: 0.0 for h in HYPERNYMS}


# ═══════════════════════════════════════════════════════════════════════════
# 6. Empirical priors (derived from canonical CSV)
# ═══════════════════════════════════════════════════════════════════════════
# Loaded from metrics/MP_room_label_semantics_GT_canonical.csv, which is
# produced by metrics/build_room_semantics_csv.py from benchmark transform
# metadata + house annotations, then collapsed through MP3D_ROOM_TO_ROOM.
# If the canonical CSV is absent, the module still imports cleanly — priors
# return empty and the first call warns.

_CANONICAL_CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "metrics", "MP_room_label_semantics_GT_canonical.csv",
)


@lru_cache(maxsize=1)
def hypernym_room_prior() -> dict[str, dict[str, float]]:
    """P(hypernym present | canonical_room), indexed [room][hypernym].

    Derived from the canonical CSV using inclusion-exclusion over the leaf
    mpcat40 presence rates that belong to each hypernym group.  This is the
    same aggregation used by metrics.kl_div (group presence = 1 - Π(1 - p_leaf)).
    """
    out: dict[str, dict[str, float]] = {
        r: {h: 0.0 for h in HYPERNYMS} for r in ROOMS
    }
    if not os.path.exists(_CANONICAL_CSV_PATH):
        logger.warning(
            "Canonical CSV missing at %s — run metrics/build_room_semantics_csv.py. "
            "hypernym_room_prior() returning zeros.",
            _CANONICAL_CSV_PATH,
        )
        return out

    # room → hypernym → list of leaf presence rates
    leaf_rates: dict[str, dict[str, list[float]]] = {
        r: {h: [] for h in HYPERNYMS} for r in ROOMS
    }
    with open(_CANONICAL_CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            room = row["canonical_room"]
            hyp = row.get("hypernym", "")
            if not hyp or room not in leaf_rates or hyp not in HYPERNYMS:
                continue
            leaf_rates[room][hyp].append(float(row["presence_rate"]))

    # Inclusion-exclusion: P(any leaf present) = 1 - Π(1 - p_leaf)
    for room in ROOMS:
        for hyp in HYPERNYMS:
            rates = leaf_rates[room][hyp]
            prod_absent = 1.0
            for r in rates:
                prod_absent *= (1.0 - r)
            out[room][hyp] = 1.0 - prod_absent
    return out


# Default threshold: a hypernym counts as "plausibly present" in a room if
# its inclusion-exclusion aggregated presence rate is at least this value.
# Empirical: 0.20 gives room_object_prior outputs that match the old hand-
# curated ROOM_OBJECT_PRIOR within ±1 member per room.
DEFAULT_ROOM_PRIOR_THRESHOLD: float = 0.20


def room_object_prior(
    room: str,
    threshold: float = DEFAULT_ROOM_PRIOR_THRESHOLD,
) -> set[str]:
    """Hypernyms plausibly present in `room` (empirical presence >= threshold).

    Replaces the hand-curated ROOM_OBJECT_PRIOR in vlm_outpaint.py.  Used by
    VLM gating as a commonsense rescue allowlist when the VLM rejects a
    target due to spatial mismatch.
    """
    canon = normalize_room(room)
    prior = hypernym_room_prior().get(canon, {})
    return {h for h, p in prior.items() if p >= threshold}


def rooms_for_hypernym(
    hypernym: str,
    threshold: float = DEFAULT_ROOM_PRIOR_THRESHOLD,
) -> list[str]:
    """Canonical rooms where `hypernym` is plausibly present (>= threshold)."""
    priors = hypernym_room_prior()
    return sorted(r for r in ROOMS if priors[r].get(hypernym, 0.0) >= threshold)


# ═══════════════════════════════════════════════════════════════════════════
# 7. Verification dataclass (used by crop_selector)
# ═══════════════════════════════════════════════════════════════════════════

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
            "image_id":            self.image_id,
            "predicted_hypernyms": self.predicted_hypernyms,
            "detected_hypernyms":  self.detected_hypernyms,
            "gt_hypernyms":        self.gt_hypernyms,
            "tp_predicted":        self.tp_predicted,
            "fp_predicted":        self.fp_predicted,
            "fn_detected":         self.fn_detected,
            "tp_gt":               self.tp_gt,
            "fp_gt":               self.fp_gt,
            "fn_gt":               self.fn_gt,
            "generation_quality":  round(self.generation_quality, 4),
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


__all__ = [
    # Core vocabularies
    "HYPERNYMS", "HYPERNYM_NAMES", "HYPERNYM_GROUPS", "HYPERNYM_VLM_LABELS",
    "ROOMS", "MP3D_ROOM_TO_ROOM", "ROOM_GROUP_TO_CANONICAL",
    # Maps
    "MPCAT40_TO_HYPERNYM", "ADE20K_TO_HYPERNYM", "MPCAT40_TO_ADE20K",
    "SEGFORMER_LOGIT_BOOST",
    # Room normalization
    "normalize_raw_room_label", "normalize_room",
    # Lookups
    "mpcat40_to_ade20k", "mpcat40_to_hypernym", "ade20k_to_hypernym",
    "mpcat40_set_to_hypernyms", "segmentation_groups_to_hypernyms",
    # Priors
    "DEFAULT_ROOM_PRIOR_THRESHOLD",
    "hypernym_room_prior", "room_object_prior", "rooms_for_hypernym",
    # Verification
    "VerificationResult", "verify_predictions",
]
