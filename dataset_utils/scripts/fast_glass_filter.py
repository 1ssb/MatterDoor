#!/usr/bin/env python3
"""
Fast glass / mirror / reflective surface detector for the 5,380-image corpus.

Two-stage approach (runs in ~2-3 minutes total on RTX 4090):

  Stage 1 — CLIP zero-shot scoring (~1-2 min)
    Encodes all images with CLIP ViT-B-32 and computes cosine similarity
    against glass/mirror/reflection text prompts. Flags images whose
    maximum similarity to any reflective concept exceeds a quantile threshold.

  Stage 2 — Specular highlight ratio (~30s, pure numpy)
    Converts to HSV, counts pixels with high brightness + low saturation.
    Mirrors and glass create more specular highlights than matte surfaces.

Combined scoring flags candidates for optional VLM verification.

Outputs (data/glass_filter/):
    glass_scores.json       — per-image CLIP + specular scores
    flagged_images.json     — images above threshold (candidates for VLM check)
    clean_images.json       — images below threshold (likely safe)
    summary.json            — aggregate stats

Usage:
    python scripts/fast_glass_filter.py                    # full run
    python scripts/fast_glass_filter.py --max-images 100   # quick test
    python scripts/fast_glass_filter.py --flagged-percentile 90  # stricter
    python scripts/fast_glass_filter.py --show-top 20      # print top flagged
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("glass_filter")

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = REPO_ROOT / "data" / "images"
OUTPUT_DIR = REPO_ROOT / "data" / "glass_filter"

# ---------------------------------------------------------------------------
# CLIP text prompts — designed to catch glass doors, mirrors, reflections
# ---------------------------------------------------------------------------
# Positive prompts: things we want to detect and flag
POSITIVE_PROMPTS = [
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
]

# Negative prompts: what the normal good images look like
NEGATIVE_PROMPTS = [
    "an open doorway leading into another room",
    "a door frame with a view into another indoor space",
    "a room entrance without glass or mirrors",
    "a hallway with an open door at the end",
]

# Specular highlight thresholds (HSV-based)
# High Value (bright) + Low Saturation (achromatic) = specular or mirror
SPECULAR_V_MIN = 0.85   # brightness threshold (0-1 scale)
SPECULAR_S_MAX = 0.15   # saturation threshold (0-1 scale)


def load_clip_model():
    """Load CLIP ViT-B-32 model, transforms, and tokenizer."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model = model.cuda().eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model, preprocess, tokenizer


def encode_text_prompts(model, tokenizer, prompts: list[str]) -> torch.Tensor:
    """Encode text prompts into normalized CLIP embeddings."""
    tokens = tokenizer(prompts).cuda()
    with torch.no_grad(), torch.amp.autocast("cuda"):
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features


def compute_clip_scores(
    model, preprocess, text_pos: torch.Tensor, text_neg: torch.Tensor,
    image_paths: list[Path], batch_size: int = 48,
) -> dict[str, dict]:
    """Compute per-image CLIP similarity to positive and negative prompts.

    Returns dict mapping filename to {max_pos_sim, mean_pos_sim, max_neg_sim,
    differential_score, best_pos_prompt_idx}.
    """
    results = {}
    n = len(image_paths)

    for start in range(0, n, batch_size):
        batch_paths = image_paths[start : start + batch_size]
        tensors = []
        valid_names = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(preprocess(img))
                valid_names.append(p.name)
            except Exception as e:
                log.warning("Failed to load %s: %s", p.name, e)

        if not tensors:
            continue

        batch = torch.stack(tensors).cuda()
        with torch.no_grad(), torch.amp.autocast("cuda"):
            image_features = model.encode_image(batch)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Cosine similarity: (batch, n_prompts)
            pos_sims = (image_features @ text_pos.T).float().cpu().numpy()
            neg_sims = (image_features @ text_neg.T).float().cpu().numpy()

        for i, name in enumerate(valid_names):
            max_pos = float(pos_sims[i].max())
            mean_pos = float(pos_sims[i].mean())
            best_pos_idx = int(pos_sims[i].argmax())
            max_neg = float(neg_sims[i].max())
            mean_neg = float(neg_sims[i].mean())

            # Differential: how much more "reflective" than "normal doorway"
            diff = max_pos - max_neg

            results[name] = {
                "max_pos_sim": round(max_pos, 5),
                "mean_pos_sim": round(mean_pos, 5),
                "best_pos_prompt_idx": best_pos_idx,
                "best_pos_prompt": POSITIVE_PROMPTS[best_pos_idx],
                "max_neg_sim": round(max_neg, 5),
                "mean_neg_sim": round(mean_neg, 5),
                "differential": round(diff, 5),
            }

        done = min(start + batch_size, n)
        if done % 500 < batch_size or done == n:
            log.info("CLIP: %d/%d images encoded", done, n)

    return results


def compute_specular_ratio(image_path: Path, resize: tuple = (320, 256)) -> float:
    """Compute fraction of specular highlight pixels (high V, low S in HSV).

    Returns the ratio of specular pixels to total pixels.
    """
    img = Image.open(image_path).convert("RGB").resize(resize, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0

    # Manual RGB → HSV for the channels we need (faster than colorsys)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    # Saturation: delta / cmax (0 where cmax is 0)
    saturation = np.where(cmax > 0, delta / cmax, 0.0)
    # Value = cmax
    value = cmax

    specular_mask = (value >= SPECULAR_V_MIN) & (saturation <= SPECULAR_S_MAX)
    return float(specular_mask.sum()) / specular_mask.size


def compute_all_specular(
    image_paths: list[Path],
) -> dict[str, float]:
    """Compute specular ratio for all images."""
    results = {}
    n = len(image_paths)
    for i, p in enumerate(image_paths):
        try:
            results[p.name] = round(compute_specular_ratio(p), 5)
        except Exception as e:
            log.warning("Specular failed for %s: %s", p.name, e)
            results[p.name] = 0.0
        if (i + 1) % 500 == 0 or i + 1 == n:
            log.info("Specular: %d/%d images", i + 1, n)
    return results


def combine_scores(
    clip_scores: dict[str, dict],
    specular_scores: dict[str, float],
    flagged_percentile: float = 85,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Combine CLIP + specular into per-image records with flagging.

    Uses percentile-based thresholds (not magic numbers) to flag candidates.

    Returns (all_scores, flagged, clean).
    """
    all_records = []
    for name in sorted(clip_scores.keys()):
        clip = clip_scores[name]
        spec = specular_scores.get(name, 0.0)
        all_records.append({
            "image": name,
            **clip,
            "specular_ratio": spec,
        })

    if not all_records:
        return [], [], []

    # Compute composite score: primarily CLIP differential, boosted by specular
    diffs = np.array([r["differential"] for r in all_records])
    specs = np.array([r["specular_ratio"] for r in all_records])
    max_pos = np.array([r["max_pos_sim"] for r in all_records])

    # Normalize each signal to [0,1] via rank percentile
    diff_pct = _rank_percentile(diffs)
    spec_pct = _rank_percentile(specs)
    pos_pct = _rank_percentile(max_pos)

    # Composite: 50% CLIP differential + 30% max positive sim + 20% specular
    composite = 0.50 * diff_pct + 0.30 * pos_pct + 0.20 * spec_pct

    for i, rec in enumerate(all_records):
        rec["diff_percentile"] = round(float(diff_pct[i]), 3)
        rec["spec_percentile"] = round(float(spec_pct[i]), 3)
        rec["pos_percentile"] = round(float(pos_pct[i]), 3)
        rec["composite_score"] = round(float(composite[i]), 4)

    # Flag images above the percentile threshold
    threshold = np.percentile(composite, flagged_percentile)
    flagged = [r for r in all_records if r["composite_score"] >= threshold]
    clean = [r for r in all_records if r["composite_score"] < threshold]

    # Sort flagged by composite descending
    flagged.sort(key=lambda r: -r["composite_score"])
    clean.sort(key=lambda r: r["image"])

    return all_records, flagged, clean


def _rank_percentile(arr: np.ndarray) -> np.ndarray:
    """Convert values to rank-based percentiles in [0, 1]."""
    from scipy.stats import rankdata
    ranks = rankdata(arr, method="average")
    return (ranks - 1) / max(len(ranks) - 1, 1)


def save_outputs(
    all_scores: list[dict],
    flagged: list[dict],
    clean: list[dict],
    output_dir: Path,
    flagged_percentile: float,
    elapsed: float,
) -> None:
    """Write all output JSONs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "glass_scores.json", "w") as f:
        json.dump(all_scores, f, indent=2)
    with open(output_dir / "flagged_images.json", "w") as f:
        json.dump(flagged, f, indent=2)
    with open(output_dir / "clean_images.json", "w") as f:
        json.dump([r["image"] for r in clean], f, indent=2)

    # Top prompts hit
    prompt_hits: dict[str, int] = {}
    for r in flagged:
        p = r.get("best_pos_prompt", "?")
        prompt_hits[p] = prompt_hits.get(p, 0) + 1

    summary = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "total_images": len(all_scores),
        "flagged_count": len(flagged),
        "clean_count": len(clean),
        "flagged_percentile_threshold": flagged_percentile,
        "elapsed_seconds": round(elapsed, 1),
        "flagged_rate": round(len(flagged) / max(len(all_scores), 1), 4),
        "top_flagged_prompts": dict(sorted(prompt_hits.items(), key=lambda x: -x[1])),
        "score_stats": {
            "composite_mean": round(float(np.mean([r["composite_score"] for r in all_scores])), 4),
            "composite_p50": round(float(np.median([r["composite_score"] for r in all_scores])), 4),
            "composite_p90": round(float(np.percentile([r["composite_score"] for r in all_scores], 90)), 4),
            "composite_p95": round(float(np.percentile([r["composite_score"] for r in all_scores], 95)), 4),
        },
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("Saved results to %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast CLIP + specular heuristic glass/mirror detector"
    )
    parser.add_argument(
        "--max-images", type=int, default=0,
        help="Process at most N images (0 = all)",
    )
    parser.add_argument(
        "--flagged-percentile", type=float, default=85,
        help="Flag images above this composite percentile (default: 85 = top 15%%)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=48,
        help="CLIP batch size (default: 48)",
    )
    parser.add_argument(
        "--show-top", type=int, default=0,
        help="Print top N flagged images to stdout (default: 0)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(OUTPUT_DIR),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # ── Collect images ────────────────────────────────────────────
    image_paths = sorted(IMAGE_DIR.glob("*.png"))
    if not image_paths:
        log.error("No images found in %s", IMAGE_DIR)
        sys.exit(1)

    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    log.info("Processing %d images", len(image_paths))
    t0 = time.time()

    # ── Stage 1: CLIP zero-shot ───────────────────────────────────
    log.info("Loading CLIP ViT-B-32...")
    model, preprocess, tokenizer = load_clip_model()

    log.info("Encoding %d positive + %d negative text prompts",
             len(POSITIVE_PROMPTS), len(NEGATIVE_PROMPTS))
    text_pos = encode_text_prompts(model, tokenizer, POSITIVE_PROMPTS)
    text_neg = encode_text_prompts(model, tokenizer, NEGATIVE_PROMPTS)

    log.info("Computing CLIP scores (batch_size=%d)...", args.batch_size)
    clip_scores = compute_clip_scores(
        model, preprocess, text_pos, text_neg,
        image_paths, batch_size=args.batch_size,
    )

    # Free GPU memory
    del model, preprocess, tokenizer, text_pos, text_neg
    torch.cuda.empty_cache()

    t_clip = time.time() - t0
    log.info("CLIP scoring done in %.1fs", t_clip)

    # ── Stage 2: Specular highlights ──────────────────────────────
    log.info("Computing specular highlight ratios...")
    t1 = time.time()
    specular_scores = compute_all_specular(image_paths)
    t_spec = time.time() - t1
    log.info("Specular analysis done in %.1fs", t_spec)

    # ── Combine & flag ────────────────────────────────────────────
    all_scores, flagged, clean = combine_scores(
        clip_scores, specular_scores,
        flagged_percentile=args.flagged_percentile,
    )

    elapsed = time.time() - t0

    save_outputs(all_scores, flagged, clean, output_dir,
                 args.flagged_percentile, elapsed)

    log.info(
        "Done in %.1fs — %d total, %d flagged (%.1f%%), %d clean",
        elapsed, len(all_scores), len(flagged),
        100 * len(flagged) / max(len(all_scores), 1), len(clean),
    )

    if args.show_top > 0:
        print(f"\n{'='*80}")
        print(f"Top {min(args.show_top, len(flagged))} flagged images:")
        print(f"{'='*80}")
        for r in flagged[: args.show_top]:
            print(f"  {r['composite_score']:.4f}  diff={r['differential']:+.4f}  "
                  f"spec={r['specular_ratio']:.4f}  {r['best_pos_prompt'][:50]}")
            print(f"           {r['image']}")


if __name__ == "__main__":
    main()
