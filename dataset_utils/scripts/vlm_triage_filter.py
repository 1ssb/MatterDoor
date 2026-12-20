#!/usr/bin/env python3
"""
Progressive 3-question VLM doorway filter for ALL Matterport i1 images.

Uses Ollama qwen2.5vl:7b (GPU) with progressive questioning:
  Q1: Is there a clear doorway that an autonomous agent can pass through?
      → NO → skip Q2, Q3 (rejected)
  Q2: Does it go into an indoor room?
      → NO → skip Q3 (rejected)
  Q3: Which room do you think the doorway leads to?
      → Collect answer (accepted)

If Q1=YES and Q2=YES → image is accepted, Q3 answer stored.

Outputs (data/all_i1/triage/):
    triage_results.json   — full results for every image
    accepted.json         — accepted images only (with room prediction)
    rejected.json         — rejected images with rejection reason
    summary.json          — stats and provenance

Resumable: reads existing triage_results.json and skips already-processed images.

Usage:
    conda run -n flux-fill-outpaint python scripts/vlm_triage_filter.py
    conda run -n flux-fill-outpaint python scripts/vlm_triage_filter.py --workers 2
    conda run -n flux-fill-outpaint python scripts/vlm_triage_filter.py --max-images 100
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vlm_triage")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = REPO_ROOT / "data" / "all_i1" / "images"
MANIFEST_PATH = REPO_ROOT / "data" / "all_i1" / "manifest.json"
OUTPUT_DIR = REPO_ROOT / "data" / "all_i1" / "triage"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5vl:7b"

# Progressive questions
Q1_PROMPT = (
    "Look at this indoor image carefully.\n\n"
    "Is there a clear doorway in this image that an autonomous agent "
    "(like a robot) could physically pass through to enter another space?\n\n"
    "The doorway must be:\n"
    "- Clearly visible and unobstructed\n"
    "- Wide enough for passage\n"
    "- Leading to a visibly different space beyond\n\n"
    "Closed doors, windows, mirrors, narrow gaps, or archways that don't "
    "lead anywhere do NOT count.\n\n"
    "Reply with EXACTLY:\n"
    "YES or NO\n"
    "Then one sentence explaining why."
)

Q2_PROMPT = (
    "You confirmed there is a clear doorway in this image. "
    "Now look through that doorway.\n\n"
    "Does the doorway lead into an indoor room? "
    "(e.g., bedroom, kitchen, bathroom, living room, hallway, closet, office, etc.)\n\n"
    "It should NOT lead to:\n"
    "- Outdoors (garden, patio, balcony)\n"
    "- A dead end or wall\n"
    "- An unclear or unidentifiable space\n\n"
    "Reply with EXACTLY:\n"
    "YES or NO\n"
    "Then one sentence explaining why."
)

Q3_PROMPT = (
    "You confirmed there is a clear doorway leading to an indoor room. "
    "Now identify the room.\n\n"
    "Which room type do you think the doorway leads to? "
    "Choose the single best label from this list:\n"
    "bathroom, bedroom, closet, dining room, garage, hallway, "
    "kitchen, laundry room, living room, office, staircase, storage, other\n\n"
    "Reply with EXACTLY the room label (one or two words), "
    "then on the next line give a one-sentence explanation."
)


VALID_ROOMS = {
    "bathroom", "bedroom", "closet", "dining room", "garage", "hallway",
    "kitchen", "laundry room", "living room", "office", "staircase",
    "storage", "other",
}


# Resize to 800x640 JPEG before encoding — reduces visual tokens for qwen2.5vl
# from ~2.5MB PNG to ~50KB JPEG, giving ~3-5x inference speedup with same accuracy.
VLM_RESIZE = (800, 640)


def encode_image(path: str) -> str:
    import io
    img = Image.open(path)
    if img.size != VLM_RESIZE:
        img = img.resize(VLM_RESIZE, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def query_ollama(b64_image: str, prompt: str, max_retries: int = 2) -> str | None:
    """Send a prompt + image to Ollama, return the response text."""
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [b64_image],
            }
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 150},
    }

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
            resp.raise_for_status()
            content = resp.json()["message"]["content"].strip()

            # Detect garbage
            if not content or "<|im_start|>" in content or len(content) < 2:
                if attempt < max_retries:
                    time.sleep(1)
                    continue
                return None
            return content
        except Exception as e:
            if attempt < max_retries:
                time.sleep(2)
                continue
            log.error("Ollama error: %s", e)
            return None
    return None


def parse_yes_no(text: str) -> tuple[str, str]:
    """Parse YES/NO from VLM response. Returns (verdict, reason)."""
    first_line = text.split("\n")[0].strip().upper()
    reason_lines = text.split("\n")[1:]
    reason = " ".join(l.strip() for l in reason_lines if l.strip())

    if first_line.startswith("YES"):
        return "yes", reason
    elif first_line.startswith("NO"):
        return "no", reason
    # Fuzzy fallback
    head = text[:40].upper()
    if "YES" in head:
        return "yes", reason
    elif "NO" in head:
        return "no", reason
    return "uncertain", reason


def parse_room(text: str) -> tuple[str, str]:
    """Parse room type from Q3 response."""
    first_line = text.split("\n")[0].strip().lower()
    reason_lines = text.split("\n")[1:]
    reason = " ".join(l.strip() for l in reason_lines if l.strip())

    # Clean up common formatting
    first_line = first_line.strip("*- ").strip()

    # Direct match
    for room in VALID_ROOMS:
        if first_line == room:
            return room, reason
    # Partial match
    for room in VALID_ROOMS:
        if room in first_line:
            return room, reason
    # Return raw if no match
    return first_line if first_line else "other", reason


def triage_image(image_path: Path) -> dict:
    """Run progressive 3-question triage on a single image."""
    b64 = encode_image(str(image_path))
    result = {"image": image_path.name, "accepted": False}

    # Q1: Clear doorway?
    q1_resp = query_ollama(b64, Q1_PROMPT)
    if q1_resp is None:
        result["q1"] = {"verdict": "error", "reason": "ollama failure", "raw": ""}
        result["rejection_stage"] = "q1_error"
        return result

    q1_verdict, q1_reason = parse_yes_no(q1_resp)
    result["q1"] = {"verdict": q1_verdict, "reason": q1_reason, "raw": q1_resp}

    if q1_verdict != "yes":
        result["rejection_stage"] = "q1_no_doorway"
        return result

    # Q2: Indoor room?
    q2_resp = query_ollama(b64, Q2_PROMPT)
    if q2_resp is None:
        result["q2"] = {"verdict": "error", "reason": "ollama failure", "raw": ""}
        result["rejection_stage"] = "q2_error"
        return result

    q2_verdict, q2_reason = parse_yes_no(q2_resp)
    result["q2"] = {"verdict": q2_verdict, "reason": q2_reason, "raw": q2_resp}

    if q2_verdict != "yes":
        result["rejection_stage"] = "q2_not_indoor"
        return result

    # Q3: Which room?
    q3_resp = query_ollama(b64, Q3_PROMPT)
    if q3_resp is None:
        result["q3"] = {"room": "other", "reason": "ollama failure", "raw": ""}
    else:
        room, q3_reason = parse_room(q3_resp)
        result["q3"] = {"room": room, "reason": q3_reason, "raw": q3_resp}

    result["accepted"] = True
    return result


def load_existing_results(path: Path) -> dict[str, dict]:
    """Load existing triage results for resume."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {r["image"]: r for r in data}


def save_results(results: list[dict], output_dir: Path) -> None:
    """Write all output files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Full results
    with open(output_dir / "triage_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Accepted
    accepted = [r for r in results if r.get("accepted")]
    with open(output_dir / "accepted.json", "w") as f:
        json.dump(accepted, f, indent=2)

    # Rejected
    rejected = [r for r in results if not r.get("accepted")]
    with open(output_dir / "rejected.json", "w") as f:
        json.dump(rejected, f, indent=2)

    # Summary
    rejection_stages = {}
    for r in rejected:
        stage = r.get("rejection_stage", "unknown")
        rejection_stages[stage] = rejection_stages.get(stage, 0) + 1

    room_counts = {}
    for r in accepted:
        room = r.get("q3", {}).get("room", "unknown")
        room_counts[room] = room_counts.get(room, 0) + 1

    summary = {
        "total_processed": len(results),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "acceptance_rate": f"{len(accepted)/len(results)*100:.1f}%" if results else "0%",
        "rejection_stages": rejection_stages,
        "room_distribution": dict(sorted(room_counts.items(), key=lambda x: -x[1])),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Progressive 3-question VLM doorway triage")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel workers (default: 1, max 2 recommended)")
    parser.add_argument("--max-images", type=int, default=0,
                        help="Process at most N images (0 = all)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing results (default if results exist)")
    parser.add_argument("--save-every", type=int, default=200,
                        help="Save checkpoint every N images")
    args = parser.parse_args()

    # Gather all images
    image_files = sorted(IMAGE_DIR.glob("*.png"))
    if not image_files:
        log.error("No images found in %s — run download_all_i1.py first", IMAGE_DIR)
        sys.exit(1)
    log.info("Found %d images in %s", len(image_files), IMAGE_DIR)

    # Load existing results for resume
    existing = load_existing_results(OUTPUT_DIR / "triage_results.json")
    if existing:
        log.info("Found %d existing results, will resume", len(existing))

    # Filter to unprocessed
    to_process = [f for f in image_files if f.name not in existing]
    if args.max_images > 0:
        to_process = to_process[:args.max_images]

    log.info("To process: %d (skipping %d already done)", len(to_process), len(existing))

    if not to_process:
        log.info("Nothing to do — all images already processed")
        # Still regenerate outputs from existing
        all_results = list(existing.values())
        save_results(all_results, OUTPUT_DIR)
        log.info("Outputs refreshed at %s", OUTPUT_DIR)
        return

    # Process images
    all_results = list(existing.values())
    processed = 0
    accepted = sum(1 for r in all_results if r.get("accepted"))
    t0 = time.time()

    def process_one(img_path: Path) -> dict:
        return triage_image(img_path)

    if args.workers <= 1:
        # Sequential — simpler and safer for GPU
        for img_path in to_process:
            result = triage_image(img_path)
            all_results.append(result)
            processed += 1
            if result["accepted"]:
                accepted += 1

            # Progress
            elapsed = time.time() - t0
            rate = processed / elapsed if elapsed > 0 else 0
            total = len(existing) + processed
            rej_stage = result.get("rejection_stage", "accepted")
            log.info("[%d/%d] %s → %s (%.2f img/s, %d accepted)",
                     total, len(image_files), img_path.name[:40],
                     rej_stage, rate, accepted)

            # Checkpoint
            if processed % args.save_every == 0:
                save_results(all_results, OUTPUT_DIR)
                log.info("  Checkpoint saved (%d total)", len(all_results))
    else:
        # Parallel — use ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_one, p): p for p in to_process}
            for future in as_completed(futures):
                img_path = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    result = {"image": img_path.name, "accepted": False,
                              "rejection_stage": f"exception: {e}"}

                all_results.append(result)
                processed += 1
                if result.get("accepted"):
                    accepted += 1

                elapsed = time.time() - t0
                rate = processed / elapsed if elapsed > 0 else 0
                total = len(existing) + processed
                rej_stage = result.get("rejection_stage", "accepted")
                log.info("[%d/%d] %s → %s (%.2f img/s, %d accepted)",
                         total, len(image_files), img_path.name[:40],
                         rej_stage, rate, accepted)

                if processed % args.save_every == 0:
                    save_results(all_results, OUTPUT_DIR)
                    log.info("  Checkpoint saved (%d total)", len(all_results))

    # Final save
    save_results(all_results, OUTPUT_DIR)

    elapsed = time.time() - t0
    log.info("\n" + "=" * 60)
    log.info("TRIAGE COMPLETE")
    log.info("  Total processed: %d", len(all_results))
    log.info("  Accepted:        %d (%.1f%%)", accepted, accepted / len(all_results) * 100)
    log.info("  Rejected:        %d", len(all_results) - accepted)
    log.info("  Time:            %.0fs (%.2f img/s)", elapsed, processed / elapsed if elapsed > 0 else 0)
    log.info("  Output:          %s", OUTPUT_DIR)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
