"""Single-pass VLM room-object inference utilities.

This module centralizes the shipped Study-8 style flow:
joint room/object parse -> room normalization -> nucleus selection ->
POR lookup -> hypernym posterior scores.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.taxonomy import HYPERNYM_NAMES, HYPERNYM_VLM_LABELS, normalize_room, room_object_prior

STUDY_ROOMS: tuple[str, ...] = (
    "bathroom",
    "bedroom",
    "kitchen",
    "living_room",
    "office",
)

STUDY_OBJECTS: tuple[str, ...] = (
    "bed",
    "cabinet",
    "refrigerator",
    "microwave",
    "plant",
    "tv",
    "chair",
    "sink",
    "shelf",
    "table",
)

# Map Study-8 object keys to production hypernym keys.
STUDY_OBJECT_TO_HYPERNYM: dict[str, str] = {
    "bed": "bed",
    "cabinet": "cabinetry",
    "refrigerator": "kitchen_appliance",
    "microwave": "kitchen_appliance",
    "plant": "plant",
    "tv": "screen",
    "chair": "seating",
    "sink": "sink",
    "shelf": "shelving",
    "table": "surface",
}

_ROOMS_LINE_RX = re.compile(r"rooms?\s*[:=]\s*([^\n\r]+)", re.IGNORECASE)
_ROOM_SECTION_RX = re.compile(
    r"^\s*(bathroom|bedroom|kitchen|living[_ ]?room|office)\s*[:=]\s*([^\n\r]+)",
    re.IGNORECASE | re.MULTILINE,
)
_KV_RX = re.compile(r"([a-z_]+)\s*[:=]\s*(\d{1,3})", re.IGNORECASE)

DEFAULT_NUCLEUS_TAU = 0.60
DEFAULT_GATE_THRESHOLD = 0.30
DEFAULT_ALPHA = 1.0

DEFAULT_POR_PATH = (
    Path(__file__).resolve().parents[1]
    / "vlm_study"
    / "csv"
    / "vlm_object_posterior_por.csv"
)

JOINT_PROMPT = (
    "You are shown a narrow vertical crop taken at a doorway of an indoor "
    "scene. The crop shows part of the door frame and a slice of the room "
    "visible through the doorway.\n\n"
    "TASK: In a single reply, score the full joint belief about what lies "
    "beyond this doorway. For each of 5 candidate room types and 10 candidate "
    "objects:\n"
    "  (1) how plausible is each room type (0-100 each, independent scores);\n"
    "  (2) for each room type, if the room were of that type, the probability "
    "(0-100) that each object is present somewhere in that room.\n\n"
    "Reply with exactly 6 lines and this format:\n"
    "rooms: bathroom=<0-100>, bedroom=<0-100>, kitchen=<0-100>, "
    "living_room=<0-100>, office=<0-100>\n"
    "bathroom: bed=<v>, cabinet=<v>, refrigerator=<v>, microwave=<v>, "
    "plant=<v>, tv=<v>, chair=<v>, sink=<v>, shelf=<v>, table=<v>\n"
    "bedroom: bed=<v>, cabinet=<v>, refrigerator=<v>, microwave=<v>, "
    "plant=<v>, tv=<v>, chair=<v>, sink=<v>, shelf=<v>, table=<v>\n"
    "kitchen: bed=<v>, cabinet=<v>, refrigerator=<v>, microwave=<v>, "
    "plant=<v>, tv=<v>, chair=<v>, sink=<v>, shelf=<v>, table=<v>\n"
    "living_room: bed=<v>, cabinet=<v>, refrigerator=<v>, microwave=<v>, "
    "plant=<v>, tv=<v>, chair=<v>, sink=<v>, shelf=<v>, table=<v>\n"
    "office: bed=<v>, cabinet=<v>, refrigerator=<v>, microwave=<v>, "
    "plant=<v>, tv=<v>, chair=<v>, sink=<v>, shelf=<v>, table=<v>\n"
    "Every <v> is an integer between 0 and 100."
)


@dataclass(frozen=True)
class RoomHypothesis:
    room: str
    weight: float
    object_probs: dict[str, float]


@dataclass(frozen=True)
class SinglePassResult:
    raw_text: str
    room_distribution: dict[str, float]
    nucleus_room_distribution: dict[str, float]
    object_posterior: dict[str, float]
    hypernym_scores: dict[str, float]
    room_hypotheses: list[RoomHypothesis]


def parse_joint_response(text: str) -> tuple[dict[str, int], dict[str, dict[str, float]]]:
    """Parse Study-8 style room+object joint response."""
    txt = (
        text.replace("living room", "living_room")
        .replace("living-room", "living_room")
    )
    room_scores: dict[str, int] = {}
    room_line = _ROOMS_LINE_RX.search(txt)
    if room_line:
        for name, val in _KV_RX.findall(room_line.group(1)):
            room = name.lower().replace(" ", "_")
            value = int(val)
            if room in STUDY_ROOMS and 0 <= value <= 100:
                room_scores[room] = value

    obj_scores: dict[str, dict[str, float]] = {}
    for match in _ROOM_SECTION_RX.finditer(txt):
        room = match.group(1).lower().replace(" ", "_")
        if room not in STUDY_ROOMS:
            continue
        payload = match.group(2)
        cur = obj_scores.get(room, {}).copy()
        for name, val in _KV_RX.findall(payload):
            obj = name.lower()
            value = int(val)
            if obj in STUDY_OBJECTS and 0 <= value <= 100:
                cur[obj] = value / 100.0
        if cur:
            obj_scores[room] = cur
    return room_scores, obj_scores


def normalize_room_scores(room_scores: dict[str, int], alpha: float = DEFAULT_ALPHA) -> dict[str, float]:
    """Laplace-normalize room scores with fixed room support."""
    total = float(sum(room_scores.values()) + alpha * len(STUDY_ROOMS))
    return {r: (room_scores.get(r, 0) + alpha) / total for r in STUDY_ROOMS}


def nucleus_select(p_room: dict[str, float], tau: float = DEFAULT_NUCLEUS_TAU) -> dict[str, float]:
    """Restrict to top-p room set and renormalize."""
    ordered = sorted(STUDY_ROOMS, key=lambda room: -p_room.get(room, 0.0))
    keep: list[str] = []
    cumulative = 0.0
    for room in ordered:
        keep.append(room)
        cumulative += p_room.get(room, 0.0)
        if cumulative >= tau:
            break
    z = sum(p_room.get(room, 0.0) for room in keep)
    if z <= 0:
        z = 1.0
    return {room: (p_room.get(room, 0.0) / z if room in keep else 0.0) for room in STUDY_ROOMS}


@lru_cache(maxsize=8)
def load_por_table(path: str = str(DEFAULT_POR_PATH)) -> dict[str, dict[str, float]]:
    """Load calibrated P(object|room) table from csv."""
    por: dict[str, dict[str, float]] = {room: {} for room in STUDY_ROOMS}
    with Path(path).open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            room = row["room"].strip()
            if room not in por:
                continue
            for obj in STUDY_OBJECTS:
                por[room][obj] = float(row[obj])
    for room in STUDY_ROOMS:
        missing = [obj for obj in STUDY_OBJECTS if obj not in por[room]]
        if missing:
            raise ValueError(
                f"Incomplete POR table at {path}: room={room} missing={missing}"
            )
    return por


def object_posterior_from_rooms(
    p_room_nucleus: dict[str, float],
    por_table: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Mix room posterior with POR table."""
    out = {obj: 0.0 for obj in STUDY_OBJECTS}
    for room, weight in p_room_nucleus.items():
        if weight <= 0.0:
            continue
        row = por_table.get(room, {})
        for obj in STUDY_OBJECTS:
            out[obj] += weight * row.get(obj, 0.0)
    return out


def hypernym_scores_from_object_posterior(object_posterior: dict[str, float]) -> dict[str, float]:
    """Aggregate 10 object scores into 9 hypernym scores."""
    scores = {hyp: 0.0 for hyp in HYPERNYM_NAMES}
    for obj, p in object_posterior.items():
        hyp = STUDY_OBJECT_TO_HYPERNYM.get(obj)
        if not hyp:
            continue
        # kitchen_appliance aggregates refrigerator + microwave by max signal.
        if hyp == "kitchen_appliance":
            scores[hyp] = max(scores[hyp], p)
        else:
            scores[hyp] = p
    return scores


def build_room_hypotheses(
    p_room_nucleus: dict[str, float],
    por_table: dict[str, dict[str, float]],
) -> list[RoomHypothesis]:
    """Build ordered room hypotheses for prompting/debug output."""
    hyps: list[RoomHypothesis] = []
    for room in sorted(STUDY_ROOMS, key=lambda r: -p_room_nucleus.get(r, 0.0)):
        weight = p_room_nucleus.get(room, 0.0)
        if weight <= 0.0:
            continue
        hyps.append(
            RoomHypothesis(
                room=room,
                weight=weight,
                object_probs={obj: por_table.get(room, {}).get(obj, 0.0) for obj in STUDY_OBJECTS},
            )
        )
    return hyps


def build_single_pass_result(
    raw_text: str,
    *,
    tau: float = DEFAULT_NUCLEUS_TAU,
    por_path: str | None = None,
) -> SinglePassResult:
    """Build complete single-pass inference result from raw model text."""
    room_scores, _obj_scores = parse_joint_response(raw_text)
    p_room = normalize_room_scores(room_scores)
    p_room_nucleus = nucleus_select(p_room, tau=tau)
    por = load_por_table(str(DEFAULT_POR_PATH) if por_path is None else por_path)
    object_posterior = object_posterior_from_rooms(p_room_nucleus, por)
    hypernym_scores = hypernym_scores_from_object_posterior(object_posterior)
    room_hypotheses = build_room_hypotheses(p_room_nucleus, por)
    return SinglePassResult(
        raw_text=raw_text,
        room_distribution=p_room,
        nucleus_room_distribution=p_room_nucleus,
        object_posterior=object_posterior,
        hypernym_scores=hypernym_scores,
        room_hypotheses=room_hypotheses,
    )


def decide_hypernym(
    result: SinglePassResult,
    target_hypernym: str,
    *,
    threshold: float = DEFAULT_GATE_THRESHOLD,
    target_room_type: str | None = None,
) -> tuple[bool, dict]:
    """Gate one hypernym using single-pass score + optional room prior rescue."""
    score = result.hypernym_scores.get(target_hypernym, 0.0)
    base_ok = score >= threshold
    prior_ok = False
    if target_room_type is not None:
        room = normalize_room(target_room_type)
        prior_ok = target_hypernym in room_object_prior(room)
    approved = bool(base_ok or prior_ok)
    metadata = {
        "score": round(score, 4),
        "threshold": threshold,
        "base_ok": base_ok,
        "prior_ok": prior_ok,
    }
    return approved, metadata


def _room_hint(result: SinglePassResult) -> str:
    if not result.room_hypotheses:
        return "an indoor room"
    primary = result.room_hypotheses[0].room.replace("_", " ")
    if len(result.room_hypotheses) < 2:
        return f"a {primary}"
    secondary = result.room_hypotheses[1]
    # Mention a secondary room only when posterior mass is meaningful.
    if secondary.weight >= 0.25:
        return f"a {primary} (possibly {secondary.room.replace('_', ' ')})"
    return f"a {primary}"


def build_prompt_from_result(result: SinglePassResult, target_hypernym: str) -> str:
    """Build concise deterministic FLUX prompt from single-pass hypotheses."""
    natural_target = HYPERNYM_VLM_LABELS.get(target_hypernym, target_hypernym.replace("_", " "))
    room_hint = _room_hint(result)
    return (
        f"Outpaint into {room_hint} and place a {natural_target} naturally with correct "
        "scale, perspective, and coherent furniture layout."
    )


def build_prompt_with_gate(
    result: SinglePassResult,
    target_hypernym: str,
    *,
    approved: bool,
    gate_metadata: dict | None = None,
) -> str:
    """Build FLUX prompt with stance determined by hard/soft gate result."""
    natural_target = HYPERNYM_VLM_LABELS.get(target_hypernym, target_hypernym.replace("_", " "))
    room_hint = _room_hint(result)
    if not approved:
        return (
            f"Outpaint into {room_hint} with coherent layout, realistic materials, and "
            "natural perspective continuity."
        )
    if gate_metadata and gate_metadata.get("base_ok"):
        return (
            f"Outpaint into {room_hint} and clearly include a {natural_target} in a plausible, "
            "well-placed position with consistent geometry."
        )
    return (
        f"Outpaint into {room_hint}; a {natural_target} can appear naturally if scene-compatible, "
        "with realistic placement and perspective."
    )

