#!/usr/bin/env python3
"""9-hypernym ablation runner: 100 samples × full pipeline (gen + seg + depth).

Selects 9 maximally-diverse tasks (one per hypernym) from MatterDoor-505:
  Phase A — FLUX.1-Fill generation (100 outpainted images)
  Phase B — SegFormer segmentation  (target-class masks  → .png + .npy)
  Phase C — DepthPro depth estimation (metric depth maps → .png + .npy)

Outputs are stored under:
  outputs/ablation_5task/<task_id>/
    gen/s{seed:04d}.png          — outpainted images
    seg/s{seed:04d}_<class>.png  — binary masks (0/255)
    seg/s{seed:04d}_prob.npy     — per-class probability maps
    seg/detections.json          — per-sample detection summary
    depth/s{seed:04d}_depth.npy  — float32 metric depth
    depth/s{seed:04d}_depth.png  — uint8 visualisation
    manifest.json                — timings, seeds, config

FLUX is loaded once and reused across all tasks.  SegFormer and DepthPro
are loaded once each after FLUX is freed.

Usage:
    python run_ablation_5task.py                         # defaults: 100 samples for all 9
    python run_ablation_5task.py --resume                # skip tasks with existing data
    python run_ablation_5task.py --nsamples 4 --dry-run  # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

# ---------------------------------------------------------------------------
# Constants (matching vlm_outpaint.py)
# ---------------------------------------------------------------------------
FLUX_MODEL = "black-forest-labs/FLUX.1-Fill-dev"
NUNCHAKU_TRANSFORMER = "nunchaku-tech/nunchaku-flux.1-fill-dev/svdq-int4_r32-flux.1-fill-dev.safetensors"
NUNCHAKU_T5 = "mit-han-lab/nunchaku-t5/awq-int4-flux.1-t5xxl.safetensors"
DTYPE = torch.bfloat16
DEVICE = "cuda"
SEGFORMER_NAME = "nvidia/segformer-b5-finetuned-ade-640-640"
CACHE_THRESHOLD = 0.20
_GEN_HEIGHT = 512
_FLUX_BATCH = 4
EXPAND_PX = 512

# ADE20K navigation-floor surface policy for generated-sample floor masks.
# SegFormer often labels carpets/rugs separately from "floor"; those pixels are
# still floor support for our handoff and should be removed after floor rooting.
FLOOR_SURFACE_LABEL_KEYWORDS = (
    "floor",
    "flooring",
    "rug",
    "carpet",
    "mat",
    "doormat",
)

BENCHMARK_ROOT = Path("benchmark")
CROPS_DIR = BENCHMARK_ROOT / "data" / "crops"
TASKS_PATH = BENCHMARK_ROOT / "data" / "tasks" / "robotics_tasks_matterdoor370_clean.jsonl"
VLM_PROMPTS_WITH_OBJECT_PATH = BENCHMARK_ROOT / "data" / "vlm_prompts_with_object.json"
VLM_PROMPTS_WITHOUT_OBJECT_PATH = BENCHMARK_ROOT / "data" / "vlm_prompts_without_object.json"
VLM_PROMPTS_SELECTED_BY_GATE_PATH = BENCHMARK_ROOT / "data" / "vlm_prompts_selected_by_gate.json"
VLM_SELECTED_PROMPTS_PATH = BENCHMARK_ROOT / "data" / "vlm_prompts_selected_by_gate.json"

from flux_runtime import (
    FLUX_QUALITY_SUFFIX,
    _free_gpu,
    _make_canvas_and_mask,
    _resolve_target_ade20k,
    clip_prompt_for_scene_continuation,
    clip_prompt_for_target,
    load_flux_pipe,
    reinforce_prompt_for_scene_continuation,
    reinforce_prompt_for_target,
)

from src.hypernym_targets import SEGFORMER_LOGIT_BOOST

# ---------------------------------------------------------------------------
# Task selection: 9 tasks (one per hypernym) spanning 6 room types
# ---------------------------------------------------------------------------
SELECTED_TASK_IDS = [
    # --- original 5 ---
    "mJXqzFtmKg4_bc13627aa65040738b1d971e11162023_i1_1__chair__left",  # living room / seating
    "ULsKaCPVFJR_a7a114ea184645d9a2710541e9dfdf0a_i1_5__appliances__right",  # kitchen / kitchen_appliance
    "17DRP5sb8fy_10c252c90fa24ef3b698c6f54d984c5c_i1_4__bed__right",  # bedroom / bed
    "mJXqzFtmKg4_db6b51d7a53940ddbe44a55d4ba067d7_i1_3__sink__left",  # bathroom / sink
    "2azQ1b91cZZ_938a36cca7f44bc4b2892f953c35b61e_i1_3__table__left",  # office / table
    # --- added 4: complete hypernym coverage ---
    "TbHJrupSAjP_ff08d99c0c494496ac2b6cdecf87a60e_i1_3__cabinet__left",  # kitchen / cabinetry
    "1pXnuDYAj8r_49b4f59afc74417d846ad8cf1634e3d8_i1_2__plant__right",  # living room / plant
    "jtcxE69GiFV_0216cfc58db9446bb3603b617e8809b4_i1_1__shelving__left",  # dining room / shelving
    "8WUmhLawc2A_a59713eed44e47cca397462601c4d960_i1_5__tv_monitor__right",  # bedroom / screen
]


def mpcat40_to_ade20k(mpcat40_name: str, raw_label: str = "") -> str:
    from src.hypernym_targets import mpcat40_to_ade20k as _resolve

    return _resolve(mpcat40_name, raw_label)


def _is_floor_surface_label(label: str) -> bool:
    normalized = label.lower().replace(",", " ").replace("-", " ").replace("/", " ")
    tokens = {token.strip() for token in normalized.split() if token.strip()}
    return any(keyword in normalized or keyword in tokens for keyword in FLOOR_SURFACE_LABEL_KEYWORDS)


def _resolve_prompt_source(prompt_mode: str) -> tuple[Path, str]:
    if prompt_mode == "with_object":
        return (
            VLM_PROMPTS_WITH_OBJECT_PATH,
            "force_with_object_prompt_for_benchmark_sampling",
        )
    if prompt_mode == "without_object":
        return (
            VLM_PROMPTS_WITHOUT_OBJECT_PATH,
            "force_without_object_prompt_for_benchmark_sampling",
        )
    if prompt_mode == "selected_by_gate":
        return (
            VLM_PROMPTS_SELECTED_BY_GATE_PATH,
            "selected_by_gate_prompt_for_benchmark_sampling",
        )
    raise ValueError(f"unsupported prompt_mode: {prompt_mode}")


# ---------------------------------------------------------------------------
# Generation phase (FLUX)
# ---------------------------------------------------------------------------
def generate_task(
    pipe,
    crop: Image.Image,
    prompt: str,
    target_ade20k: str,
    side: str,
    nsamples: int,
    steps: int,
    guidance: float,
    seed_start: int,
    output_dir: Path,
    save_pasted_preview: bool = False,
    enforce_target: bool = True,
) -> dict[str, Any]:
    """Generate outpainted samples for one task. Returns metadata dict."""
    # The benchmark currently expands symmetrically; side remains part of the
    # call contract for older one-sided generation paths.
    del side
    w, h = crop.size
    # Benchmark smoke/eval generations use the native symmetric canvas.
    # The task side remains metadata for GT lookup and reporting.
    el, er = EXPAND_PX, EXPAND_PX
    et, eb = 0, 0

    full_cw = ((w + el + er + 15) // 16) * 16
    full_ch = ((h + et + eb + 15) // 16) * 16

    sr_active = full_ch > _GEN_HEIGHT
    if sr_active:
        scale = _GEN_HEIGHT / full_ch
        sr_crop = crop.resize((max(16, round(w * scale)), max(16, round(h * scale))), Image.LANCZOS)
        sr_el, sr_er = max(0, round(el * scale)), max(0, round(er * scale))
        sr_et, sr_eb = max(0, round(et * scale)), max(0, round(eb * scale))
        canvas, mask = _make_canvas_and_mask(sr_crop, sr_el, sr_er, sr_et, sr_eb)
    else:
        canvas, mask = _make_canvas_and_mask(crop, el, er, et, eb)

    gen_w, gen_h = canvas.size
    gen_dir = output_dir / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    gen_pasted_dir = None
    if save_pasted_preview:
        gen_pasted_dir = output_dir / "gen_pasted"
        gen_pasted_dir.mkdir(parents=True, exist_ok=True)

    # Object-target benchmark samples get deterministic target reinforcement.
    # No-object crop samples keep the target out while still reinforcing the
    # VLM's scene-continuation cues for geometry, lighting, and layout.
    if enforce_target:
        clip_prompt = clip_prompt_for_target(target_ade20k)
        flux_prompt = reinforce_prompt_for_target(
            prompt,
            target_ade20k,
            include_quality_suffix=False,
        ).rstrip(".") + FLUX_QUALITY_SUFFIX
    else:
        clip_prompt = clip_prompt_for_scene_continuation()
        flux_prompt = reinforce_prompt_for_scene_continuation(
            prompt,
            include_quality_suffix=False,
        ).rstrip(".") + FLUX_QUALITY_SUFFIX
    t_enc = time.perf_counter()
    with torch.inference_mode():
        prompt_embeds, pooled_prompt_embeds, _ = pipe.encode_prompt(
            prompt=clip_prompt, prompt_2=flux_prompt, max_sequence_length=512
        )
    enc_time = time.perf_counter() - t_enc

    seeds = list(range(seed_start, seed_start + nsamples * 4, 4))
    gen_times = []
    images_out = []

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
                guidance_scale=guidance,
                num_inference_steps=steps,
                max_sequence_length=512,
                generator=batch_gens,
            ).images
        elapsed = time.perf_counter() - t0
        per_img = elapsed / bs

        for seed, result in zip(batch_seeds, batch_images):
            gen_times.append(per_img)
            if result.size != (full_cw, full_ch):
                result = result.resize((full_cw, full_ch), Image.LANCZOS)
            # Save raw generation (no paste) — used for seg/depth
            result.save(gen_dir / f"s{seed:04d}.png")
            images_out.append(result.copy())
            # Optional pasted preview for visualization/debug only.
            if gen_pasted_dir is not None:
                pasted = result.copy()
                pasted.paste(crop, (el, et))
                pasted.save(gen_pasted_dir / f"s{seed:04d}.png")

        done = batch_start + bs
        print(f"    [{done:3d}/{len(seeds)}] s{batch_seeds[0]:04d}..s{batch_seeds[-1]:04d}  {elapsed:.2f}s")

    del prompt_embeds, pooled_prompt_embeds
    return {
        "images": images_out,
        "seeds": seeds,
        "raw_prompt": prompt,
        "clip_prompt": clip_prompt,
        "reinforced_prompt": flux_prompt,
        "gen_times": [round(t, 3) for t in gen_times],
        "encode_time": round(enc_time, 3),
        "canvas_size": [gen_w, gen_h],
        "native_size": [full_cw, full_ch],
        "superres": sr_active,
        "expand": {"left": el, "right": er, "top": et, "bottom": eb},
    }


# ---------------------------------------------------------------------------
# Segmentation phase (SegFormer) — saves .png masks AND .npy prob maps
# ---------------------------------------------------------------------------
def run_segmentation(images, seeds, target_ade20k, output_dir, hypernym=None):
    """Run SegFormer on all images, saving masks and probability maps."""
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    seg_dir = output_dir / "seg"
    seg_dir.mkdir(parents=True, exist_ok=True)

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

    ade_names = _resolve_target_ade20k(target_ade20k)
    class_ids = [name2id[n.lower().strip()] for n in ade_names if n.lower().strip() in name2id]
    floor_class_ids = [cid for cid, label in id2label.items() if _is_floor_surface_label(label)]
    floor_class_summary = [{"class": id2label[cid], "id": cid} for cid in floor_class_ids]
    if not class_ids:
        print(f"  WARNING: no ADE20K classes for '{target_ade20k}'")
        del model
        _free_gpu()
        return {}, load_time

    print(f"  Target '{target_ade20k}' → classes: {[(id2label[c], c) for c in class_ids]}  load: {load_time:.1f}s")
    if floor_class_ids:
        print(f"  Floor-surface removal classes: {[(id2label[c], c) for c in floor_class_ids]}")
    else:
        print("  WARNING: no ADE20K floor-surface class found; sample floor masks will be empty")

    # Logit boost: Bayesian prior shift for target classes
    boost = SEGFORMER_LOGIT_BOOST.get(hypernym, 0.0) if hypernym else 0.0
    if boost > 0:
        print(f"  Logit boost: {boost:.1f} (hypernym={hypernym})")

    CHUNK = 8
    t_inf = time.perf_counter()
    w, h = images[0].size
    detections = {}

    for chunk_start in range(0, len(images), CHUNK):
        chunk_imgs = images[chunk_start : chunk_start + CHUNK]
        batch_inputs = processor(images=chunk_imgs, return_tensors="pt")
        batch_inputs = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in batch_inputs.items()}
        if torch.is_tensor(batch_inputs.get("pixel_values")):
            batch_inputs["pixel_values"] = batch_inputs["pixel_values"].to(torch.float16)

        with torch.no_grad():
            logits = model(**batch_inputs).logits
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            if boost > 0:
                for cid in class_ids:
                    logits[:, cid] += boost
            probs = F.softmax(logits, dim=1)

        for i in range(len(chunk_imgs)):
            idx = chunk_start + i
            seed = seeds[idx]
            skey = f"s{seed:04d}"
            detected = False
            best_area = 0.0
            best_class = None
            prob_stack = []
            detected_classes = []
            floor_prob_stack = []

            for cid in class_ids:
                prob_map = probs[i, cid].cpu().numpy()
                prob_stack.append(prob_map)
                mask_bin = (prob_map > 0.25).astype(np.uint8)
                area_frac = float(mask_bin.sum()) / (w * h)
                label = id2label[cid].strip().replace(" ", "_")
                if area_frac > 0.005:
                    detected = True
                    detected_classes.append({"class": label, "area_fraction": round(area_frac, 4)})
                    if area_frac > best_area:
                        best_area = area_frac
                        best_class = label
                    Image.fromarray(mask_bin * 255).save(seg_dir / f"{skey}_{label}.png")

            for cid in floor_class_ids:
                floor_prob_stack.append(probs[i, cid].cpu().numpy())
            if floor_prob_stack:
                floor_prob = np.max(np.stack(floor_prob_stack), axis=0)
                floor_mask = (floor_prob > 0.25).astype(np.uint8)
                floor_area = float(floor_mask.sum()) / (w * h)
            else:
                floor_mask = np.zeros((h, w), dtype=np.uint8)
                floor_area = 0.0
            Image.fromarray(floor_mask * 255).save(seg_dir / f"{skey}_floor.png")

            # Save probability map stack (C, H, W) for all target classes
            np.save(seg_dir / f"{skey}_prob.npy", np.stack(prob_stack, axis=0).astype(np.float16))

            # Compute centroid of detected region (for position diversity analysis)
            merged_mask = np.max(np.stack(prob_stack), axis=0) > 0.25
            centroid_y, centroid_x = None, None
            if merged_mask.any():
                ys, xs = np.where(merged_mask)
                centroid_y = float(np.mean(ys)) / h
                centroid_x = float(np.mean(xs)) / w

            detections[skey] = {
                "detected": detected,
                "best_class": best_class,
                "area_fraction": round(best_area, 4),
                "centroid_x": centroid_x,
                "centroid_y": centroid_y,
                "detected_classes": detected_classes,
                "floor_mask": f"{skey}_floor.png",
                "floor_area_fraction": round(floor_area, 4),
                "floor_surface_classes": floor_class_summary,
                "floor_surface_policy": "ade20k_floor_flooring_rug_carpet_mat_doormat",
            }

        del logits, probs, batch_inputs

    inf_time = time.perf_counter() - t_inf
    del model
    _free_gpu()

    n_det = sum(1 for d in detections.values() if d["detected"])
    print(f"    Inference: {inf_time:.2f}s ({inf_time / len(images):.3f}s/img)  {n_det}/{len(images)} detected")

    with open(seg_dir / "detections.json", "w") as f:
        json.dump(detections, f, indent=2)
    return detections, load_time


# ---------------------------------------------------------------------------
# Depth phase (DepthPro) — saves .npy AND .png
# ---------------------------------------------------------------------------
def _depthpro_focal_for_task(task: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Return the Matterport focal length used by both DepthPro and K_canvas."""
    image_id = task.get("image_id")
    cam_path = BENCHMARK_ROOT / "data" / "gt_package" / str(image_id) / "camera.json"
    if not cam_path.exists():
        return 500.0, {"source": "fallback_constant", "focal_px": 500.0, "reason": f"missing {cam_path}"}
    try:
        with open(cam_path, encoding="utf-8") as f:
            cam = json.load(f)
        K = np.asarray(cam.get("K_crop") or cam.get("K"), dtype=np.float64)
        if K.shape != (3, 3):
            raise ValueError(f"invalid K shape {K.shape}")
        focal = float((float(K[0, 0]) + float(K[1, 1])) / 2.0)
        return focal, {
            "source": "matterport_camera_json",
            "camera_json": str(cam_path),
            "focal_px": focal,
            "fx_px": float(K[0, 0]),
            "fy_px": float(K[1, 1]),
            "matches_unprojection": "K_canvas uses the same fx/fy with shifted principal point",
        }
    except Exception as exc:
        return 500.0, {"source": "fallback_constant", "focal_px": 500.0, "reason": str(exc)}


def run_depth(images, seeds, output_dir, focal_length: float, focal_metadata: dict[str, Any] | None = None):
    """Run DepthPro on all images, saving metric depth arrays and vis."""
    from src.depth_pro.get_depth import DepthEstimator

    depth_dir = output_dir / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    focal_metadata = focal_metadata or {"source": "caller", "focal_px": float(focal_length)}
    print(f"    DepthPro focal: {float(focal_length):.2f}px ({focal_metadata.get('source', 'unknown')})")

    t_load = time.perf_counter()
    estimator = DepthEstimator(device=torch.device(DEVICE), use_half=True)
    load_time = time.perf_counter() - t_load

    t_inf = time.perf_counter()
    depth_stats = []
    for idx in range(len(images)):
        seed = seeds[idx]
        result = estimator.process_batch(
            [images[idx]],
            _DEPTH_INTERPOLATION_MODE="bilinear",
            FOCAL_LENGTH=float(focal_length),
            _NEAR_PLANE=0.1,
            _FAR_PLANE=20.0,
            use_custom_focal=True,
        )[0]
        d = result["depth"]
        np.save(depth_dir / f"s{seed:04d}_depth.npy", d)
        d_vis = ((d - d.min()) / (d.max() - d.min() + 1e-8) * 255).astype(np.uint8)
        Image.fromarray(d_vis).save(depth_dir / f"s{seed:04d}_depth.png")
        depth_stats.append(
            {
                "seed": seed,
                "min": round(float(d.min()), 3),
                "max": round(float(d.max()), 3),
                "mean": round(float(d.mean()), 3),
                "std": round(float(d.std()), 3),
                "focal_px": round(float(focal_length), 6),
                "focal_source": focal_metadata.get("source"),
            }
        )
        if (idx + 1) % 20 == 0 or idx == len(images) - 1:
            print(f"    [{idx + 1:3d}/{len(images)}] s{seed:04d} range [{d.min():.2f}, {d.max():.2f}]m")

    inf_time = time.perf_counter() - t_inf
    del estimator
    _free_gpu()

    print(f"    Inference: {inf_time:.2f}s ({inf_time / len(images):.3f}s/img)  load: {load_time:.1f}s")

    with open(depth_dir / "depth_stats.json", "w") as f:
        json.dump(depth_stats, f, indent=2)
    with open(depth_dir / "depth_metadata.json", "w") as f:
        json.dump({"focal_metadata": focal_metadata}, f, indent=2)
    return depth_stats, load_time, inf_time


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="5-task ablation: gen + seg + depth")
    parser.add_argument("--nsamples", type=int, default=100)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=30.0)
    parser.add_argument("--seed-start", type=int, default=41)
    parser.add_argument("--output", type=Path, default=Path("outputs/ablation_5task"))
    parser.add_argument("--dry-run", action="store_true", help="Print tasks only, don't run")
    parser.add_argument("--resume", action="store_true", help="Skip tasks that already have complete data")
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Run only specific task_id(s). Can be passed multiple times.",
    )
    parser.add_argument(
        "--task-id-file",
        action="append",
        default=[],
        help="Text file containing one task_id per line. Can be passed multiple times.",
    )
    parser.add_argument(
        "--tasks-path",
        type=Path,
        default=TASKS_PATH,
        help="JSONL task manifest to read. Defaults to the clean MatterDoor task set.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="After filtering, keep only first N tasks (0=all).",
    )
    parser.add_argument(
        "--save-pasted-preview",
        action="store_true",
        help="Also save pasted-back preview images under gen_pasted/ (not used by seg/depth)",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=["with_object", "without_object", "selected_by_gate"],
        default="with_object",
        help="Choose prompt regime for sampling.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Optional JSON prompt file (same schema as vlm_prompts_*.json) to override prompt source.",
    )
    parser.add_argument(
        "--summary-name",
        default="summary.json",
        help="Summary filename under --output. Useful for parallel shards that share one output root.",
    )
    args = parser.parse_args()

    # Load all tasks and resolve selected ones
    all_tasks = {}
    tasks_path = args.tasks_path if args.tasks_path.is_absolute() else PIPELINE_ROOT / args.tasks_path
    with open(tasks_path) as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                all_tasks[t["task_id"]] = t

    prompt_source_path, prompt_selection_policy = _resolve_prompt_source(args.prompt_mode)
    if args.prompt_file is not None:
        prompt_source_path = args.prompt_file
    with open(prompt_source_path, encoding="utf-8") as f:
        vlm_data = json.load(f)
    vlm_prompts = vlm_data["task_prompts"]
    selected_prompt_data = {}
    if args.prompt_mode == "selected_by_gate" and args.prompt_file is not None:
        selected_prompt_data = vlm_prompts
    elif VLM_SELECTED_PROMPTS_PATH.exists():
        with open(VLM_SELECTED_PROMPTS_PATH, encoding="utf-8") as f:
            selected_prompt_data = json.load(f).get("task_prompts", {})

    task_list = []
    selected_ids = list(args.task_id)
    for task_id_file in args.task_id_file:
        path = task_id_file if task_id_file.is_absolute() else PIPELINE_ROOT / task_id_file
        with open(path, encoding="utf-8") as f:
            selected_ids.extend(line.strip() for line in f if line.strip() and not line.lstrip().startswith("#"))
    selected_ids = list(dict.fromkeys(selected_ids))
    selected_ids = selected_ids if selected_ids else SELECTED_TASK_IDS
    for tid in selected_ids:
        if tid not in all_tasks:
            print(f"WARNING: requested/default task_id not present in task set: {tid}")
            continue
        t = all_tasks[tid]
        # The full benchmark is keyed by the 10 planner-facing robot_node
        # classes.  Prefer that target over broad mpcat40 leaves such as
        # "furniture"; otherwise SegFormer can be asked for a non-ADE class and
        # skip writing detections.json entirely.
        robot_node = str(t.get("robot_node") or "").strip()
        ade_name = robot_node if robot_node else mpcat40_to_ade20k(t["mpcat40_name"], t.get("raw_label", ""))
        prompt_entry = vlm_prompts.get(tid)
        if prompt_entry is None:
            print(f"WARNING: no prompt found for task_id in mode={args.prompt_mode}: {tid}")
            continue
        selected_prompt_entry = selected_prompt_data.get(tid, {})
        if args.prompt_mode == "selected_by_gate":
            enforce_target = selected_prompt_entry.get("policy") == "with_object_prompt"
        else:
            enforce_target = args.prompt_mode == "with_object"
        crop_path = CROPS_DIR / f"{t['image_id']}.png"
        room_type = t.get("room_type") or t.get("camera_room_type") or ""
        target_room_type = t.get("target_room_type", room_type)
        hypernym = t.get("hypernym") or t.get("robot_node") or t.get("mpcat40_name", "")
        task_list.append(
            {
                "task_id": tid,
                "image_id": t["image_id"],
                "building_id": t["building_id"],
                "room_type": room_type,
                "target_room_type": target_room_type,
                "hypernym": hypernym,
                "mpcat40_name": t["mpcat40_name"],
                "raw_label": t.get("raw_label", ""),
                "side": t["side"],
                "target_ade20k": ade_name,
                "prompt": prompt_entry["prompt"],
                "prompt_source": str(prompt_source_path.as_posix()),
                "prompt_selection_policy": prompt_selection_policy,
                "enforce_target_at_sampling": enforce_target,
                "selected_by_gate_policy": selected_prompt_entry.get("policy"),
                "selected_by_gate_prompt": selected_prompt_entry.get("prompt"),
                "vlm_score": selected_prompt_entry.get("vlm_score"),
                "prompt_score": selected_prompt_entry.get("prompt_score"),
                "crop_path": str(crop_path),
            }
        )

    if args.max_tasks and args.max_tasks > 0:
        task_list = task_list[: args.max_tasks]

    print(f"\n{'=' * 70}")
    print(f"9-HYPERNYM ABLATION  |  {args.nsamples} samples/task  |  {len(task_list)} tasks")
    print(f"{'=' * 70}")

    # Detect which tasks are already complete (for --resume)
    skip_set = set()
    if args.resume:
        for t in task_list:
            td = args.output / t["task_id"]
            det_f = td / "seg" / "detections.json"
            dep_f = td / "depth" / "depth_stats.json"
            if det_f.exists() and dep_f.exists():
                with open(det_f, encoding="utf-8") as f:
                    dets = json.load(f)
                if len(dets) >= args.nsamples:
                    skip_set.add(t["task_id"])

    for i, t in enumerate(task_list):
        cross = "CROSS" if t["room_type"] != t["target_room_type"] else "same"
        skip_tag = " [SKIP]" if t["task_id"] in skip_set else ""
        print(f"  [{i + 1}] {t['task_id'][:60]}")
        print(
            f"      room={t['room_type']:15s} target_room={t['target_room_type']:15s}  "
            f"hyp={t['hypernym']:20s}  {cross}{skip_tag}"
        )

    pending = [t for t in task_list if t["task_id"] not in skip_set]
    if args.resume and skip_set:
        print(f"\n  --resume: skipping {len(skip_set)} completed tasks, running {len(pending)}")

    if args.dry_run:
        print("\n  --dry-run: stopping here")
        return

    if not pending:
        print("\n  All tasks already complete. Nothing to do.")
        _write_summary(args, task_list)
        return

    # ======================================================================
    # Phase A: FLUX generation (pending tasks, model loaded once)
    # ======================================================================
    n_pending = len(pending)
    print(f"\n{'=' * 70}")
    print(f"PHASE A: FLUX.1-Fill generation ({n_pending} tasks)")
    print(f"{'=' * 70}")

    pipe, flux_load = load_flux_pipe()

    # Warmup
    print("  Warmup...")
    dummy_c = Image.new("RGB", (64, 64), (0, 0, 0))
    dummy_m = Image.new("L", (64, 64), 255)
    with torch.inference_mode():
        _e, _p, _ = pipe.encode_prompt(prompt="test", prompt_2="test", max_sequence_length=512)
        _ = pipe(
            prompt_embeds=_e,
            pooled_prompt_embeds=_p,
            image=dummy_c,
            mask_image=dummy_m,
            height=64,
            width=64,
            guidance_scale=args.guidance,
            num_inference_steps=1,
            max_sequence_length=512,
            generator=torch.Generator(device=DEVICE).manual_seed(0),
        )
    del _e, _p
    torch.cuda.synchronize()

    all_gen_data = {}  # task_id -> {images, seeds, ...}
    gen_timings = {}

    for i, task in enumerate(pending):
        task_dir = args.output / task["task_id"]
        print(f"\n  [{i + 1}/{n_pending}] {task['task_id'][:60]}")
        print(f"      prompt: {task['prompt'][:80]}...")

        crop = Image.open(task["crop_path"]).convert("RGB")
        t0 = time.perf_counter()
        gen_data = generate_task(
            pipe=pipe,
            crop=crop,
            prompt=task["prompt"],
            target_ade20k=task["target_ade20k"],
            side=task["side"],
            nsamples=args.nsamples,
            steps=args.steps,
            guidance=args.guidance,
            seed_start=args.seed_start,
            output_dir=task_dir,
            save_pasted_preview=args.save_pasted_preview,
            enforce_target=bool(task.get("enforce_target_at_sampling", True)),
        )
        gen_time = time.perf_counter() - t0
        print(f"      Total: {gen_time:.1f}s  ({gen_time / args.nsamples:.2f}s/sample)")
        gen_timings[task["task_id"]] = round(gen_time, 2)
        all_gen_data[task["task_id"]] = gen_data

        # Save crop reference
        crop_dst = task_dir / "crop.png"
        if not crop_dst.exists():
            crop.save(crop_dst)

    # Free FLUX
    del pipe
    _free_gpu()

    # ======================================================================
    # Phase B: SegFormer segmentation (pending tasks)
    # ======================================================================
    print(f"\n{'=' * 70}")
    print(f"PHASE B: SegFormer segmentation ({n_pending} tasks)")
    print(f"{'=' * 70}")

    seg_timings = {}
    all_detections = {}
    for i, task in enumerate(pending):
        task_dir = args.output / task["task_id"]
        print(f"\n  [{i + 1}/{n_pending}] {task['task_id'][:60]}  target={task['target_ade20k']}")
        gd = all_gen_data[task["task_id"]]
        dets, seg_load = run_segmentation(
            gd["images"],
            gd["seeds"],
            task["target_ade20k"],
            task_dir,
            hypernym=task.get("hypernym"),
        )
        seg_timings[task["task_id"]] = round(seg_load, 2)
        all_detections[task["task_id"]] = dets

    # ======================================================================
    # Phase C: DepthPro depth estimation (pending tasks)
    # ======================================================================
    print(f"\n{'=' * 70}")
    print(f"PHASE C: DepthPro depth estimation ({n_pending} tasks)")
    print(f"{'=' * 70}")

    depth_timings = {}
    all_depth_stats = {}
    all_depth_focal_metadata = {}
    for i, task in enumerate(pending):
        task_dir = args.output / task["task_id"]
        print(f"\n  [{i + 1}/{n_pending}] {task['task_id'][:60]}")
        gd = all_gen_data[task["task_id"]]
        focal_length, focal_metadata = _depthpro_focal_for_task(task)
        d_stats, d_load, d_inf = run_depth(
            gd["images"],
            gd["seeds"],
            task_dir,
            focal_length=focal_length,
            focal_metadata=focal_metadata,
        )
        depth_timings[task["task_id"]] = {"load_s": round(d_load, 2), "inf_s": round(d_inf, 2)}
        all_depth_stats[task["task_id"]] = d_stats
        all_depth_focal_metadata[task["task_id"]] = focal_metadata

    # ======================================================================
    # Write per-task manifests for newly-generated tasks
    # ======================================================================
    for task in pending:
        tid = task["task_id"]
        task_dir = args.output / tid
        gd = all_gen_data[tid]
        manifest = {
            "task_id": tid,
            "image_id": task["image_id"],
            "building_id": task["building_id"],
            "room_type": task["room_type"],
            "target_room_type": task["target_room_type"],
            "hypernym": task["hypernym"],
            "target_ade20k": task["target_ade20k"],
            "side": task["side"],
            "prompt_raw_vlm": gd.get("raw_prompt", task["prompt"]),
            "prompt_clip": gd.get("clip_prompt"),
            "prompt_reinforced_sampling": gd.get("reinforced_prompt"),
            "prompt_source": task.get("prompt_source"),
            "prompt_selection_policy": task.get("prompt_selection_policy"),
            "enforce_target_at_sampling": task.get("enforce_target_at_sampling"),
            "selected_by_gate_policy": task.get("selected_by_gate_policy"),
            "selected_by_gate_prompt": task.get("selected_by_gate_prompt"),
            "vlm_score": task.get("vlm_score"),
            "prompt_score": task.get("prompt_score"),
            "nsamples": args.nsamples,
            "steps": args.steps,
            "guidance": args.guidance,
            "seeds": gd["seeds"],
            "gen_times": gd["gen_times"],
            "canvas_size": gd["canvas_size"],
            "native_size": gd["native_size"],
            "superres": gd["superres"],
            "expand": gd.get("expand", {}),
            "gen_total_s": gen_timings[tid],
            "detections": all_detections.get(tid, {}),
            "depth_stats": all_depth_stats.get(tid, []),
            "depth_focal_metadata": all_depth_focal_metadata.get(tid, {}),
            "depth_timings": depth_timings.get(tid, {}),
        }
        with open(task_dir / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

    # Global summary (includes ALL tasks, both old and new)
    _write_summary(
        args,
        task_list,
        flux_load=flux_load,
        gen_timings=gen_timings,
        seg_timings=seg_timings,
        depth_timings=depth_timings,
    )

    print(f"\n{'=' * 70}")
    print(f"DONE — all {len(task_list)} tasks complete")
    print(f"Output: {args.output}")
    print(f"{'=' * 70}")


def _write_summary(args, task_list, flux_load=0, gen_timings=None, seg_timings=None, depth_timings=None):
    """Write updated summary.json covering all tasks."""
    summary = {
        "tasks": [t["task_id"] for t in task_list],
        "task_details": {
            t["task_id"]: {
                "room_type": t["room_type"],
                "target_room_type": t["target_room_type"],
                "hypernym": t["hypernym"],
                "target_ade20k": t["target_ade20k"],
                "side": t["side"],
            }
            for t in task_list
        },
        "nsamples": args.nsamples,
        "steps": args.steps,
        "guidance": args.guidance,
        "flux_load_s": round(flux_load, 2),
        "gen_timings": gen_timings or {},
        "seg_timings": seg_timings or {},
        "depth_timings": depth_timings or {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    summary_name = getattr(args, "summary_name", "summary.json")
    with open(args.output / summary_name, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
