"""Multi-signal FLUX gating: VLM score + GT room/hypernym priors + egregious blocklist.

A single hard threshold is brittle: feasible (room, object) pairs with weak VLM scores
still deserve generation when GT/commonsense says the class belongs in the target room, while
known label noise (e.g. microwave “in bathroom”) should stay hard-rejected.

Single-pass VLM still supplies the primary signal ``score = hypernym_scores[target]``; this
module combines it with:
  - **Empirical** ``room_object_prior`` (CSV) — same as ``decide_hypernym`` prior_ok
  - **Strict 5×10** allowlist (COMMONSENSE-style) — human-plausible (room, robot_node) pairs
  - **Egregious** heuristics and optional **blocklist** JSON
  - Optional **seg_validation** / observation hints for *analysis* (not required to approve)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.taxonomy import mpcat40_to_hypernym, normalize_room, room_object_prior

# --- Same rules as audit_commonsense_mismatches (5 room types × 10 robot_node leaves) ---

STRICT_ROOM_ALLOWS_ROBOT: dict[str, set[str]] = {
    "bathroom": {
        "sink",
        "cabinet",
        "plant",
        "chair",
        "shelf",
        "table",
    },
    "bedroom": {
        "bed",
        "cabinet",
        "plant",
        "tv",
        "chair",
        "shelf",
        "table",
    },
    "kitchen": {
        "refrigerator",
        "microwave",
        "cabinet",
        "plant",
        "chair",
        "shelf",
        "table",
        "sink",
        "tv",
    },
    "living": {
        "plant",
        "tv",
        "chair",
        "shelf",
        "table",
        "cabinet",
    },
    "office": {
        "plant",
        "tv",
        "chair",
        "shelf",
        "table",
        "cabinet",
        "refrigerator",
    },
}


def strict_plausible(canonical_room: str, robot_node: str) -> bool:
    r = (robot_node or "").lower().strip()
    allow = STRICT_ROOM_ALLOWS_ROBOT.get(canonical_room)
    if allow is None:
        return False
    return r in allow


def egregious_pair_note(canonical_room: str, robot_node: str) -> str | None:
    """Return a non-None 'egregious:...' reason to hard-reject, or None."""
    r = (robot_node or "").lower().strip()
    if canonical_room == "bathroom" and r in ("microwave", "refrigerator", "bed"):
        return f"egregious:{canonical_room}×{r}"
    if canonical_room == "bedroom" and r in ("microwave", "refrigerator"):
        return f"egregious:{canonical_room}×{r}"
    if r == "bed" and canonical_room != "bedroom":
        return f"egregious:{canonical_room}×{r}"
    return None


def default_blocklist_path() -> Path:
    return Path(__file__).resolve().parent.parent / "benchmark" / "data" / "egregious_commonsense_blocklist.json"


def load_egregious_blocklist(
    path: Path | None = None,
) -> set[str]:
    p = path or default_blocklist_path()
    if not p.exists():
        return set()
    data = json.loads(p.read_text())
    return set(data.get("task_ids", []))


@dataclass
class FluxGateConfig:
    """Thresholds: strong VLM, GT-rescue band, and absolute floor (noise)."""

    tau_strong: float = 0.45
    tau_rescue: float = 0.28
    tau_floor: float = 0.05


@dataclass
class GtSignals:
    """GT-side signals for a benchmark task row (no VLM)."""

    task_id: str
    image_id: str
    canonical_room: str
    target_room_type: str
    robot_node: str
    hypernym: str | None
    prior_ok: bool
    strict_plausible: bool
    egregious_note: str | None
    seg_visible: bool | None
    seg_match_fraction: float | None
    observation: str
    blocklisted: bool

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def gather_gt_signals(
    task: dict,
    *,
    blocklist: set[str] | None = None,
) -> GtSignals:
    """Extract GT/commonsense/seg fields from a robotics_tasks.jsonl record."""
    tid = task["task_id"]
    blocklist = blocklist or set()
    tr = task.get("target_room_type") or ""
    canon = normalize_room(tr)
    robot = (task.get("robot_node") or "").lower()
    hyp = mpcat40_to_hypernym(task.get("mpcat40_name", ""))
    prior_ok = bool(hyp and hyp in room_object_prior(canon))
    strict_ok = strict_plausible(canon, robot)
    eg = egregious_pair_note(canon, robot)
    seg = task.get("seg_validation") or {}
    vis = seg.get("visible")
    if vis is not None:
        vis = bool(vis)
    mf = seg.get("match_fraction")
    mf = float(mf) if isinstance(mf, int | float) else None
    return GtSignals(
        task_id=tid,
        image_id=task.get("image_id", ""),
        canonical_room=canon,
        target_room_type=tr,
        robot_node=robot,
        hypernym=hyp,
        prior_ok=prior_ok,
        strict_plausible=strict_ok,
        egregious_note=eg,
        seg_visible=vis,
        seg_match_fraction=mf,
        observation=str(task.get("observation", "")),
        blocklisted=tid in blocklist,
    )


def decide_flux_gate(
    vlm_target_score: float,
    task: dict,
    *,
    config: FluxGateConfig | None = None,
    blocklist: set[str] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """
    Approve FLUX for this task when:
      1) task_id in egregious blocklist → always **reject**;
      2) egregious (room, robot) pair (microwave in bathroom, …) → **reject**;
      3) VLM score >= tau_strong → **approve**;
      4) tau_floor <= score < tau_strong and (prior_ok or strict_plausible) → **approve** (GT rescue);
      5) else **reject** (weak VLM and no GT support).

    ``vlm_target_score`` is ``single_pass.hypernym_scores.get(target_hypernym)``.
    """
    cfg = config or FluxGateConfig()
    bl = blocklist if blocklist is not None else load_egregious_blocklist()
    gs = gather_gt_signals(task, blocklist=bl)
    score = float(vlm_target_score)
    meta: dict[str, Any] = {
        "score": round(score, 4),
        "tau_strong": cfg.tau_strong,
        "tau_rescue": cfg.tau_rescue,
        "tau_floor": cfg.tau_floor,
        "prior_ok": gs.prior_ok,
        "strict_plausible": gs.strict_plausible,
        "base_ok": score >= cfg.tau_strong,
        "canonical_room": gs.canonical_room,
        "hypernym": gs.hypernym,
    }

    if gs.blocklisted:
        meta["path"] = "egregious_blocklist"
        return False, meta
    if gs.egregious_note and gs.egregious_note.startswith("egregious"):
        meta["path"] = "egregious_pair"
        meta["egregious"] = gs.egregious_note
        return False, meta
    if score >= cfg.tau_strong:
        meta["path"] = "vlm_strong"
        return True, meta
    if score < cfg.tau_floor:
        meta["path"] = "below_floor"
        return False, meta
    if score >= cfg.tau_rescue and (gs.prior_ok or gs.strict_plausible):
        meta["path"] = "gt_rescue"
        meta["rescue_from"] = (
            "empirical_prior"
            if gs.prior_ok and not gs.strict_plausible
            else ("strict_5x10" if gs.strict_plausible and not gs.prior_ok else "both")
        )
        return True, meta
    meta["path"] = "rejected"
    return False, meta
