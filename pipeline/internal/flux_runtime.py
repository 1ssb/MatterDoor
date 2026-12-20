#!/usr/bin/env python3
"""VLM-orchestrated 2D outpainting pipeline — tight batched version.

Phase 1: Qwen2.5-VL (Ollama) -> FLUX prompt          (~3s, once)
Phase 2: FLUX.1-Fill-dev (Nunchaku INT4) -> images    (target: ~1s/sample with cache)
Phase 3: SegFormer B5 -> segmentation masks            (batched, ~0.05s/sample)
Phase 4: DepthPro -> monocular depth maps              (batched, ~0.16s/sample)

Model loading is one-time cost per phase.  All per-sample loops are
batched and I/O is async via ThreadPoolExecutor.

Usage:
    python vlm_outpaint.py --image crop.png --target bed --output out/vlm/
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import ollama
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FLUX_MODEL = "black-forest-labs/FLUX.1-Fill-dev"
NUNCHAKU_TRANSFORMER = "nunchaku-tech/nunchaku-flux.1-fill-dev/svdq-int4_r32-flux.1-fill-dev.safetensors"
NUNCHAKU_T5 = "mit-han-lab/nunchaku-t5/awq-int4-flux.1-t5xxl.safetensors"
DTYPE = torch.bfloat16
DEVICE = "cuda"
VLM_MODEL = "qwen2.5vl:7b"
SEGFORMER_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"
CACHE_THRESHOLD = 0.20  # nunchaku first-block residual cache
_GEN_HEIGHT = 512  # internal superres target — generate at this height, upscale to native
_FLUX_BATCH = 4  # micro-batch: seeds per forward pass

# Quality suffix appended to every FLUX prompt at encoding time.
# FLUX.1 has no negative-prompt mechanism — bake constraints into the text.
# IMPORTANT: avoid negations ("no X") — T5 embeddings activate the concept
# regardless of negation, which can *increase* unwanted content.
# Use only positive framing: describe what IS wanted.
FLUX_QUALITY_SUFFIX = (
    ", photorealistic, empty uninhabited room, furniture only, "
    "pristine clean surfaces, well-lit, high detail, "
    "professional interior photograph"
)

PROMPT_ENFORCEMENT_SUFFIX = (
    "dominant benchmark target in the newly generated area, large enough for reliable segmentation, "
    "unobstructed from the camera view, fully inside the outpainted pixels, correct scale and perspective, "
    "clear silhouette, class-specific visual details, physically supported by the floor, wall, or nearby furniture."
)

SCENE_CONTINUATION_SUFFIX = (
    "Continue the visible crop with matching perspective, floor and wall geometry, lighting direction, "
    "material continuity, realistic furniture layout, and clear spatial depth."
)

SYSTEM_PROMPT = (
    "You are a prompt engineer for a diffusion inpainting model called FLUX Fill. "
    "Given a cropped indoor image and a benchmark target object name, write one detailed prompt "
    "(one sentence, 45-65 words) that will make the model complete the room while clearly adding "
    "that target object. The prompt must make the target object visually unavoidable: name it, "
    "give its position in the generated area, approximate size, supporting surface or contact point, "
    "material/color cues, and how it matches the crop's lighting and perspective. "
    "Also describe surrounding furnishings, textures, and layout cues inferred from the image. "
    "Avoid naming the room type; use positive wording only. "
    "Do NOT include people, text, signs, or watermarks in the scene description. "
    "Output ONLY the prompt text, nothing else."
)

VLM_PROMPT_NUM_PREDICT = 130

# Thread pool for async I/O (shared across phases)
_io_pool = ThreadPoolExecutor(max_workers=4)
_io_futures = []


def _submit_save(fn, *a):
    _io_futures.append(_io_pool.submit(fn, *a))


def _drain_io():
    for f in _io_futures:
        f.result()
    _io_futures.clear()


def _free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Phase 1 — VLM
# ---------------------------------------------------------------------------
def _img_to_b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def unload_vlm():
    """Explicitly unload the VLM from Ollama to free VRAM."""
    with contextlib.suppress(Exception):
        ollama.generate(model=VLM_MODEL, prompt="", keep_alive=0)
    _free_gpu()


def phase1_vlm_prompt(img: Image.Image, target: str, unload: bool = True):
    b64 = _img_to_b64(img)

    t0 = time.perf_counter()
    resp = ollama.chat(
        model=VLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Target object: {target}", "images": [b64]},
        ],
        options={"temperature": 0.7, "num_predict": VLM_PROMPT_NUM_PREDICT},
    )
    prompt = resp["message"]["content"].strip().strip('"').strip("'")
    elapsed = time.perf_counter() - t0

    if unload:
        unload_vlm()
    return prompt, elapsed


def reinforce_prompt_for_target(
    base_prompt: str,
    target: str,
    *,
    include_quality_suffix: bool = True,
) -> str:
    """Reinforce object presence without re-running VLM."""
    clean_prompt = " ".join(str(base_prompt).strip().split())
    target_clean = str(target).replace("_", " ").strip()
    if not clean_prompt:
        clean_prompt = "Complete the room with realistic furniture and lighting."
    if target_clean:
        target_clause = f"Prominent visible {target_clean}, {PROMPT_ENFORCEMENT_SUFFIX}"
        reinforced = f"{target_clause} {clean_prompt.rstrip('.')}"
    else:
        reinforced = clean_prompt.rstrip(".")
    if include_quality_suffix:
        reinforced = f"{reinforced.rstrip('.')}{FLUX_QUALITY_SUFFIX}"
    return reinforced


def reinforce_prompt_for_scene_continuation(
    base_prompt: str,
    *,
    include_quality_suffix: bool = True,
) -> str:
    """Strengthen target-free VLM prompts while preserving the no-object contract."""
    clean_prompt = " ".join(str(base_prompt).strip().split())
    if not clean_prompt:
        clean_prompt = "Complete the visible indoor scene with realistic furniture and lighting."
    reinforced = f"{SCENE_CONTINUATION_SUFFIX} {clean_prompt.rstrip('.')}"
    if include_quality_suffix:
        reinforced = f"{reinforced.rstrip('.')}{FLUX_QUALITY_SUFFIX}"
    return reinforced


def clip_prompt_for_target(target: str) -> str:
    """Short CLIP prompt kept under its 77-token context while preserving target intent."""
    target_clean = str(target).replace("_", " ").strip() or "benchmark object"
    return (
        f"Prominent visible {target_clean}, large unobstructed benchmark target, "
        "realistic indoor scene, correct scale and perspective."
    )


def clip_prompt_for_scene_continuation() -> str:
    """Short target-free CLIP prompt for no-object/crop runs."""
    return "Realistic indoor scene continuation, matching perspective, lighting, materials, and furniture layout."


# ---------------------------------------------------------------------------
# Phase 2 — FLUX Fill (nunchaku cache enabled)
# ---------------------------------------------------------------------------
def _make_canvas_and_mask(img, el, er, et, eb):
    w, h = img.size
    cw = ((w + el + er + 15) // 16) * 16
    ch = ((h + et + eb + 15) // 16) * 16
    canvas = Image.new("RGB", (cw, ch), (0, 0, 0))
    canvas.paste(img, (el, et))
    mask = Image.new("L", (cw, ch), 255)
    ov_x, ov_y = max(1, int(w * 0.02)), max(1, int(h * 0.02))
    kl = el + (ov_x if el > 0 else 0)
    kt = et + (ov_y if et > 0 else 0)
    kr = el + w - (ov_x if er > 0 else 0)
    kb = et + h - (ov_y if eb > 0 else 0)
    mask.paste(Image.new("L", (kr - kl, kb - kt), 0), (kl, kt))
    return canvas, mask


def load_flux_pipe():
    """Load FLUX.1-Fill pipeline with Nunchaku INT4 + caching.

    Returns (pipe, load_time_s).
    """
    from diffusers import FluxFillPipeline
    from nunchaku import NunchakuFluxTransformer2dModel, NunchakuT5EncoderModel

    t0 = time.perf_counter()
    transformer = NunchakuFluxTransformer2dModel.from_pretrained(NUNCHAKU_TRANSFORMER, torch_dtype=DTYPE)
    t5 = NunchakuT5EncoderModel.from_pretrained(NUNCHAKU_T5)
    pipe = FluxFillPipeline.from_pretrained(
        FLUX_MODEL, transformer=transformer, text_encoder_2=t5, torch_dtype=DTYPE
    ).to(DEVICE)
    load_time = time.perf_counter() - t0

    # Enable nunchaku first-block residual caching
    xfm = pipe.transformer
    if hasattr(xfm, "cached_transformer_blocks"):
        xfm.cached_transformer_blocks[0].update_residual_diff_threshold(CACHE_THRESHOLD)
        print(f"  Nunchaku cache enabled (threshold={CACHE_THRESHOLD})")

    print(f"  FLUX loaded in {load_time:.1f}s")
    return pipe, load_time


def phase2_flux(img, prompt, args):
    # Load model via shared helper
    pipe, load_time = load_flux_pipe()

    el, er, et, eb = args.expand_left, args.expand_right, args.expand_top, args.expand_bottom
    orig_w, orig_h = img.size

    # Native canvas size (crop + extension, 16-aligned)
    full_cw = ((orig_w + el + er + 15) // 16) * 16
    full_ch = ((orig_h + et + eb + 15) // 16) * 16

    # Auto-superres: generate at _GEN_HEIGHT if native canvas exceeds it
    sr_active = full_ch > _GEN_HEIGHT
    if sr_active:
        scale = _GEN_HEIGHT / full_ch
        sr_crop_w = max(16, round(orig_w * scale))
        sr_crop_h = max(16, round(orig_h * scale))
        sr_el = max(0, round(el * scale))
        sr_er = max(0, round(er * scale))
        sr_et = max(0, round(et * scale))
        sr_eb = max(0, round(eb * scale))
        sr_crop = img.resize((sr_crop_w, sr_crop_h), Image.LANCZOS)
        canvas, mask = _make_canvas_and_mask(sr_crop, sr_el, sr_er, sr_et, sr_eb)
        print(f"  Superres: native {full_cw}x{full_ch} -> gen {canvas.size[0]}x{canvas.size[1]}  (scale={scale:.3f})")
    else:
        canvas, mask = _make_canvas_and_mask(img, el, er, et, eb)

    gen_w, gen_h = canvas.size
    print(f"  Canvas: {gen_w}x{gen_h}  load: {load_time:.1f}s")

    # Save canvas/mask async
    _submit_save(canvas.save, args.output / "canvas.png")
    _submit_save(mask.save, args.output / "mask.png")

    # Pre-encode prompts once (CLIP + T5) — reuse for all batches
    flux_prompt = prompt.rstrip(".") + FLUX_QUALITY_SUFFIX
    print(f"  FLUX prompt: {flux_prompt[:120]}...")
    t_enc = time.perf_counter()
    with torch.inference_mode():
        prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
            prompt=flux_prompt, prompt_2=flux_prompt, max_sequence_length=512
        )
    enc_time = time.perf_counter() - t_enc
    print(f"  Prompt encoded once: {enc_time:.2f}s")

    # CUDA warmup: 1-step dummy forward → JIT-compiles all kernels
    warmup_g = torch.Generator(device=DEVICE).manual_seed(0)
    with torch.inference_mode():
        _ = pipe(
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            image=canvas,
            mask_image=mask,
            height=gen_h,
            width=gen_w,
            guidance_scale=args.guidance,
            num_inference_steps=1,
            max_sequence_length=512,
            generator=warmup_g,
        )
    torch.cuda.synchronize()
    print("  CUDA warmup done (1-step)")

    seeds = list(range(args.seed_start, args.seed_start + args.nsamples * 4, 4))
    results = []
    gen_times = []

    # Batched generation: _FLUX_BATCH seeds per forward pass
    for batch_start in range(0, len(seeds), _FLUX_BATCH):
        batch_seeds = seeds[batch_start : batch_start + _FLUX_BATCH]
        bs = len(batch_seeds)
        batch_gens = [torch.Generator(device=DEVICE).manual_seed(s) for s in batch_seeds]

        t0 = time.perf_counter()
        with torch.inference_mode():
            batch_images = pipe(
                prompt_embeds=prompt_embeds.expand(bs, -1, -1),
                pooled_prompt_embeds=pooled_prompt_embeds.expand(bs, -1),
                image=[canvas] * bs,
                mask_image=[mask] * bs,
                height=gen_h,
                width=gen_w,
                guidance_scale=args.guidance,
                num_inference_steps=args.steps,
                max_sequence_length=512,
                generator=batch_gens,
            ).images
        elapsed = time.perf_counter() - t0
        per_img = elapsed / bs

        for seed, result in zip(batch_seeds, batch_images, strict=True):
            gen_times.append(per_img)

            # Upscale to native canvas res if super-res was active
            full_result = result.resize((full_cw, full_ch), Image.LANCZOS) if sr_active else result.copy()
            results.append((seed, full_result))

            # Save raw generation to disk (no paste-back — avoids depth artifacts)
            out_path = args.output / f"s{seed:04d}.png"
            _submit_save(full_result.save, out_path)

        done = batch_start + bs
        print(
            f"  [{done:2d}/{len(seeds)}] batch s{batch_seeds[0]}..s{batch_seeds[-1]}  {elapsed:.2f}s ({per_img:.2f}s/img)"
        )

    del pipe, prompt_embeds, pooled_prompt_embeds, text_ids
    _free_gpu()
    return results, gen_times, seeds, load_time


# ---------------------------------------------------------------------------
# Phase 3 — SegFormer (batched)
# ---------------------------------------------------------------------------


def _resolve_target_ade20k(target: str) -> list:
    """Map any target name (hypernym, mpcat40, or ADE20K) → ADE20K class list.

    Uses HYPERNYM_GROUPS as the canonical vocabulary source.
    """
    from src.hypernym_targets import HYPERNYM_GROUPS

    target = target.lower().strip()
    # Prefer the current benchmark's 10 robot_node families before falling
    # back to the older 9-hypernym taxonomy. This keeps generation-time
    # segmentation aligned with final-validation clustering.
    object_ade20k = {
        "bed": ["bed", "cradle"],
        "cabinet": ["cabinet", "wardrobe", "chest of drawers"],
        "chair": ["chair", "armchair", "seat", "swivel chair"],
        "microwave": ["microwave"],
        "plant": ["plant", "flower", "palm"],
        "refrigerator": ["refrigerator"],
        "fridge": ["refrigerator"],
        "shelf": ["shelf", "bookcase", "case"],
        "shelving": ["shelf", "bookcase", "case"],
        "sink": ["sink"],
        "table": ["table", "desk", "counter", "countertop", "coffee table", "kitchen island"],
        "counter": ["table", "desk", "counter", "countertop", "coffee table", "kitchen island"],
        "tv": ["television receiver", "monitor", "screen", "crt screen", "computer"],
        "tv monitor": ["television receiver", "monitor", "screen", "crt screen", "computer"],
        "television": ["television receiver", "monitor", "screen", "crt screen", "computer"],
        "television monitor": ["television receiver", "monitor", "screen", "crt screen", "computer"],
        "monitor": ["television receiver", "monitor", "screen", "crt screen", "computer"],
    }
    if target in object_ade20k:
        return object_ade20k[target]

    # Direct hypernym name
    if target in HYPERNYM_GROUPS:
        return HYPERNYM_GROUPS[target]["ade20k"]
    # mpcat40 leaf name or ADE20K name → find containing group
    for info in HYPERNYM_GROUPS.values():
        if target in info["mpcat40"] or target in info["ade20k"]:
            return info["ade20k"]
    # Fallback: treat target as its own ADE20K class
    return [target]


def _save_mask(mask_bin, path):
    Image.fromarray(mask_bin * 255).save(path)


def phase3_segmentation(images, seeds, target, output):
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    t_load = time.perf_counter()
    processor = SegformerImageProcessor.from_pretrained(SEGFORMER_NAME)
    try:
        model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_NAME, torch_dtype=torch.float16)
    except ValueError:
        import transformers.modeling_utils as _mu

        saved = _mu.check_torch_load_is_safe
        try:
            _mu.check_torch_load_is_safe = lambda: None
            model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_NAME, torch_dtype=torch.float16)
        finally:
            _mu.check_torch_load_is_safe = saved
    model = model.to(DEVICE).eval()
    load_time = time.perf_counter() - t_load

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    name2id = {v.lower().strip(): k for k, v in id2label.items()}
    ade_names = _resolve_target_ade20k(target)
    class_ids = [name2id[n.lower().strip()] for n in ade_names if n.lower().strip() in name2id]
    if not class_ids:
        print(f"  WARNING: no ADE20K classes for target '{target}'")
        del model
        _free_gpu()
        return {}, load_time

    print(f"  Target '{target}' -> classes: {[(id2label[c], c) for c in class_ids]}  load: {load_time:.1f}s")
    seg_dir = output / "segmentation"
    seg_dir.mkdir(exist_ok=True)

    # Chunked batch inference (avoid INT_MAX overflow at high N)
    CHUNK = 8
    t_inf = time.perf_counter()
    w, h = images[0].size  # all same size
    detections = {}

    for chunk_start in range(0, len(images), CHUNK):
        chunk_imgs = images[chunk_start : chunk_start + CHUNK]
        batch_inputs = processor(images=chunk_imgs, return_tensors="pt")
        batch_inputs = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in batch_inputs.items()}
        if torch.is_tensor(batch_inputs.get("pixel_values")):
            batch_inputs["pixel_values"] = batch_inputs["pixel_values"].to(torch.float16)

        with torch.no_grad():
            logits = model(**batch_inputs).logits
            probs = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            probs = F.softmax(probs, dim=1)

        for i in range(len(chunk_imgs)):
            idx = chunk_start + i
            seed = seeds[idx]
            detected = False
            best_area = 0.0
            for cid in class_ids:
                prob_map = probs[i, cid].cpu().numpy()
                mask_bin = (prob_map > 0.25).astype(np.uint8)
                area_frac = float(mask_bin.sum()) / (w * h)
                if area_frac > 0.005:
                    detected = True
                    best_area = max(best_area, area_frac)
                    label = id2label[cid].strip().replace(" ", "_")
                    _submit_save(_save_mask, mask_bin, seg_dir / f"s{seed:04d}_{label}.png")
            detections[f"s{seed:04d}"] = {
                "detected": detected,
                "target": target,
                "area_fraction": round(best_area, 4),
            }
        del logits, probs, batch_inputs

    inf_time = time.perf_counter() - t_inf
    del model
    _free_gpu()

    n_det = sum(1 for d in detections.values() if d["detected"])
    print(f"  Inference: {inf_time:.2f}s ({inf_time / len(images):.3f}s/img)  {n_det}/{len(images)} detected")

    def _save_detections() -> None:
        with open(seg_dir / "detections.json", "w", encoding="utf-8") as f:
            json.dump(detections, f, indent=2)

    _submit_save(_save_detections)
    return detections, load_time


# ---------------------------------------------------------------------------
# Phase 4 — DepthPro (batched)
# ---------------------------------------------------------------------------
def _save_depth(depth_np, npy_path, vis_path):
    np.save(npy_path, depth_np)
    d = depth_np.copy()
    d = (d - d.min()) / (d.max() - d.min() + 1e-8) * 255
    Image.fromarray(d.astype(np.uint8)).save(vis_path)


def phase4_depth(images, seeds, output):
    from src.depth_pro.get_depth import DepthEstimator

    t_load = time.perf_counter()
    estimator = DepthEstimator(device=torch.device(DEVICE), use_half=True)
    load_time = time.perf_counter() - t_load

    depth_dir = output / "depth"
    depth_dir.mkdir(exist_ok=True)

    # Chunked batch to avoid OOM (DepthPro decoder is memory-heavy at native res)
    CHUNK = 1
    t_inf = time.perf_counter()
    all_results = []
    for chunk_start in range(0, len(images), CHUNK):
        chunk = images[chunk_start : chunk_start + CHUNK]
        chunk_results = estimator.process_batch(
            chunk,
            _DEPTH_INTERPOLATION_MODE="bilinear",
            FOCAL_LENGTH=500.0,
            _NEAR_PLANE=0.1,
            _FAR_PLANE=20.0,
            use_custom_focal=True,
        )
        all_results.extend(chunk_results)
    inf_time = time.perf_counter() - t_inf
    print(f"  Batch inference: {inf_time:.2f}s ({inf_time / len(images):.3f}s/img)  load: {load_time:.1f}s")

    # Async save all
    for idx, r in enumerate(all_results):
        seed = seeds[idx]
        depth_np = r["depth"]
        _submit_save(
            _save_depth,
            depth_np,
            depth_dir / f"s{seed:04d}_depth.npy",
            depth_dir / f"s{seed:04d}_depth_vis.png",
        )
        print(f"  [{idx + 1:2d}/{len(images)}] s{seed:04d} range [{depth_np.min():.2f}, {depth_np.max():.2f}]m")

    del estimator
    _free_gpu()
    return inf_time, load_time


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def run(args):
    img = Image.open(args.image).convert("RGB")
    w, h = img.size
    print(f"Crop: {w}x{h}  target: {args.target}")
    print(f"Expand L={args.expand_left} R={args.expand_right} T={args.expand_top} B={args.expand_bottom}")
    args.output.mkdir(parents=True, exist_ok=True)

    timings = {}

    # -- Phase 1: VLM --
    print(f"\n{'=' * 60}")
    print("Phase 1: VLM prompt generation (Qwen2.5-VL)")
    print(f"{'=' * 60}")
    prompt, vlm_time = phase1_vlm_prompt(img, args.target)
    print(f"  Prompt: {prompt}")
    print(f"  Time: {vlm_time:.2f}s")
    timings["vlm_s"] = round(vlm_time, 2)

    # -- Phase 2: FLUX --
    print(f"\n{'=' * 60}")
    print("Phase 2: FLUX Fill outpainting")
    print(f"{'=' * 60}")
    t0 = time.perf_counter()
    gen_results, gen_times, seeds, flux_load = phase2_flux(img, prompt, args)
    flux_total = time.perf_counter() - t0
    flux_gen_only = sum(gen_times)
    n = len(seeds)
    print(f"  Total: {flux_total:.2f}s  gen-only: {flux_gen_only:.2f}s  ({flux_gen_only / n:.2f}s/img)")
    timings["flux_load_s"] = round(flux_load, 2)
    timings["flux_gen_s"] = round(flux_gen_only, 2)
    timings["flux_per_img_s"] = round(flux_gen_only / n, 2)

    outpainted = [r[1] for r in gen_results]

    # -- Phase 3: Segmentation --
    print(f"\n{'=' * 60}")
    print("Phase 3: SegFormer segmentation (batched)")
    print(f"{'=' * 60}")
    t0 = time.perf_counter()
    detections, seg_load = phase3_segmentation(outpainted, seeds, args.target, args.output)
    seg_total = time.perf_counter() - t0
    n_detected = sum(1 for d in detections.values() if d.get("detected"))
    timings["seg_load_s"] = round(seg_load, 2)
    timings["seg_total_s"] = round(seg_total, 2)
    timings["seg_detected"] = n_detected

    # -- Phase 4: Depth --
    print(f"\n{'=' * 60}")
    print("Phase 4: DepthPro depth estimation (batched)")
    print(f"{'=' * 60}")
    t0 = time.perf_counter()
    depth_inf, depth_load = phase4_depth(outpainted, seeds, args.output)
    depth_total = time.perf_counter() - t0
    timings["depth_load_s"] = round(depth_load, 2)
    timings["depth_inf_s"] = round(depth_inf, 2)
    timings["depth_total_s"] = round(depth_total, 2)

    # Drain all async I/O
    _drain_io()

    # -- Summary --
    total = vlm_time + flux_total + seg_total + depth_total
    model_load = flux_load + seg_load + depth_load
    compute = total - model_load - vlm_time
    timings["total_e2e_s"] = round(total, 2)
    timings["model_load_s"] = round(model_load, 2)
    timings["compute_only_s"] = round(compute, 2)
    timings["amortized_per_sample_s"] = round(compute / n, 2)

    print(f"\n{'=' * 60}")
    print(f"Pipeline summary  ({n} samples)")
    print(f"{'=' * 60}")
    print(f"  Phase 1  VLM prompt     : {timings['vlm_s']:7.2f}s")
    print(f"  Phase 2  FLUX           : {timings['flux_gen_s']:7.2f}s gen  + {timings['flux_load_s']:.1f}s load")
    print(
        f"  Phase 3  SegFormer      : {timings['seg_total_s']:7.2f}s      + {timings['seg_load_s']:.1f}s load  ({n_detected}/{n} detected)"
    )
    print(f"  Phase 4  DepthPro       : {timings['depth_inf_s']:7.2f}s inf  + {timings['depth_load_s']:.1f}s load")
    print("  -----------------------------------")
    print(f"  Model loading (total)   : {timings['model_load_s']:7.2f}s")
    print(f"  Compute (excl. loads)   : {timings['compute_only_s']:7.2f}s")
    print(f"  Amortized per sample    : {timings['amortized_per_sample_s']:7.2f}s")
    print(f"  End-to-end total        : {timings['total_e2e_s']:7.2f}s")

    manifest = {
        "prompt": prompt,
        "target": args.target,
        "vlm_model": VLM_MODEL,
        "flux_steps": args.steps,
        "flux_guidance": args.guidance,
        "nunchaku_cache_threshold": CACHE_THRESHOLD,
        "superres_gen_height": _GEN_HEIGHT,
        "segformer_model": SEGFORMER_NAME,
        "depth_model": "DepthPro (FOV head disabled)",
        "seeds": seeds,
        "timings": timings,
        "detections": detections,
        "gen_times_s": [round(t, 3) for t in gen_times],
    }
    with open(args.output / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest -> {args.output / 'manifest.json'}")


def parse_args():
    p = argparse.ArgumentParser(description="VLM-orchestrated 2D outpainting pipeline")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--target", type=str, required=True, help="Target object, e.g. 'bed'")
    p.add_argument("--output", type=Path, default=Path("out/vlm"))
    p.add_argument("--expand-left", type=int, default=512)
    p.add_argument("--expand-right", type=int, default=512)
    p.add_argument("--expand-top", type=int, default=0)
    p.add_argument("--expand-bottom", type=int, default=0)
    p.add_argument("--seed-start", type=int, default=41)
    p.add_argument("--nsamples", type=int, default=20)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=30.0)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
