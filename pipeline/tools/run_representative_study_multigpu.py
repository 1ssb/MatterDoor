#!/usr/bin/env python3
"""Multi-GPU final benchmark runner.

Parallelises FLUX generation (+seg+depth) across up to 4 GPUs using sharded
invocations of internal/generate_samples.py, then runs contract packaging
sequentially via build_final_validation_packages.

Covers all 10 objects × 5 room types in the MatterDoor-370 catalog.

Architecture:
  Phase A: Multi-GPU generation (FLUX + SegFormer + DepthPro per GPU shard)
           Each GPU gets ~93 tasks and runs the full gen pipeline independently.
           Tasks are split by prompt mode:
             A.1: with_object   (370 tasks sharded across N GPUs)
             A.2: without_object (370 tasks sharded across N GPUs)
  Phase B: Sequential packaging (planner package + contract export)
           Calls build_final_validation_packages with pre-existing intermediates.

Resumability:
  - generate_samples.py has --resume (checks seg/detections.json + depth/)
  - Packaging phase checks stage_gate_report.json existence.
  - SLURM job can be resubmitted safely; already-done work is skipped.

Usage (from pipeline/):
    python tools/run_representative_study_multigpu.py --gpus 4 --nsamples 100 --prompt-regimes with_object --resume
    python tools/run_representative_study_multigpu.py --gpus 2 --nsamples 100 --dry-run
    python tools/run_representative_study_multigpu.py --gpus 4 --nsamples 100 --gen-only
    python tools/run_representative_study_multigpu.py --gpus 4 --nsamples 100 --package-only
    python tools/run_representative_study_multigpu.py --gpus 4 --nsamples 100 --tasks representative
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

FULL_TASKS_JSONL = ROOT / "benchmark" / "data" / "tasks" / "robotics_tasks_matterdoor370_clean.jsonl"
REPR_TASKS_JSONL = ROOT / "benchmark" / "data" / "tasks" / "representative_study_31tasks.jsonl"
OUTPUT_ROOT_FULL = ROOT / "outputs" / "full_benchmark"
SCRATCH_ROOT_FULL = ROOT / "outputs" / "full_benchmark_intermediates"
OUTPUT_ROOT_REPR = ROOT / "outputs" / "deploy" / "representative_100s_final"
SCRATCH_ROOT_REPR = ROOT / "outputs" / "deploy" / "representative_100s_final_intermediates"
GENERATE_SCRIPT = ROOT / "internal" / "generate_samples.py"


def _load_tasks(task_set: str, task_manifest: Path | None = None) -> list[dict]:
    path = task_manifest if task_manifest is not None else (REPR_TASKS_JSONL if task_set == "representative" else FULL_TASKS_JSONL)
    tasks = []
    with open(path) as f:
        for line in f:
            if line.strip():
                tasks.append(json.loads(line))
    return tasks


def _get_roots(task_set: str) -> tuple[Path, Path]:
    if task_set == "representative":
        return OUTPUT_ROOT_REPR, SCRATCH_ROOT_REPR
    return OUTPUT_ROOT_FULL, SCRATCH_ROOT_FULL


def _shard_tasks(tasks: list[dict], n_gpus: int) -> list[list[dict]]:
    """Round-robin shard tasks across GPUs for balanced load."""
    shards: list[list[dict]] = [[] for _ in range(n_gpus)]
    for i, t in enumerate(tasks):
        shards[i % n_gpus].append(t)
    return shards


def _generation_done(task_id: str, nsamples: int, prompt_mode: str, scratch_root: Path) -> bool:
    """Check if generation (gen+seg+depth) is complete for a task+mode."""
    task_dir = scratch_root / "generated" / prompt_mode / task_id
    manifest = task_dir / "manifest.json"
    if not manifest.exists():
        return False
    try:
        m = json.loads(manifest.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    seeds = m.get("seeds") or []
    if m.get("nsamples", 0) < nsamples or len(seeds) < nsamples:
        return False
    det = task_dir / "seg" / "detections_corrected.json"
    if not det.exists():
        det = task_dir / "seg" / "detections.json"
    if not det.exists():
        return False
    if not (task_dir / "crop.png").exists():
        return False
    for seed in seeds[:nsamples]:
        stem = f"s{int(seed):04d}"
        if not (task_dir / "gen" / f"{stem}.png").exists():
            return False
        if not (task_dir / "depth" / f"{stem}_depth.npy").exists():
            return False
    return True


def _stage_gate_pass(report_path: Path) -> bool:
    if not report_path.exists():
        return False
    try:
        report = json.loads(report_path.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    return bool(report.get("stage_gate", {}).get("pass", False))


def _stage_gate_exists(report_path: Path) -> bool:
    """A package is "done" only when its structural stage gate passes.

    Tasks with stage_gate.pass == False have a real structural failure (file
    presence, sample count, transform composition) and must be repackaged;
    coverage-threshold metrics live in stage_gate.quality_metrics and never
    affect pass.
    """
    if not report_path.exists():
        return False
    try:
        report = json.loads(report_path.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    gate = report.get("stage_gate")
    if not isinstance(gate, dict):
        return False
    return bool(gate.get("pass"))


def _package_done(task: dict, output_root: Path, prompt_regimes: list[str], nsamples: int) -> bool:
    """Check if requested packaging outputs are complete for a task."""
    task_id = str(task.get("task_id") or "")
    image_id = str(task.get("image_id") or "")
    target_object = str(task.get("robot_node") or "")

    if "with_object" in prompt_regimes:
        with_report = output_root / "with_object" / task_id / "metadata" / "stage_gate_report.json"
        if not _stage_gate_exists(with_report):
            return False

    if "without_object" in prompt_regimes:
        without_dir = output_root / "without_object" / image_id
        without_report = without_dir / "metadata" / "stage_gate_report.json"
        if not _stage_gate_exists(without_report):
            return False
        object_index_path = without_dir / "metadata" / "object_index.json"
        if not object_index_path.exists():
            return False
        try:
            object_index = json.loads(object_index_path.read_text())
        except (json.JSONDecodeError, OSError):
            return False
        per_object = object_index.get("per_object_outputs")
        if not isinstance(per_object, dict):
            return False
        records = per_object.get(target_object)
        if not isinstance(records, list) or len(records) != nsamples:
            return False

    return True


# ── Phase A: Multi-GPU generation ─────────────────────────────────────

def _run_generation_shard(
    gpu_id: int,
    task_ids: list[str],
    prompt_mode: str,
    nsamples: int,
    scratch_root: Path,
    args,
) -> subprocess.Popen:
    """Launch generate_samples.py on a specific GPU for a shard of tasks."""
    output_dir = scratch_root / "generated" / prompt_mode

    cmd = [
        sys.executable,
        str(GENERATE_SCRIPT),
        "--nsamples", str(nsamples),
        "--output", str(output_dir),
        "--prompt-mode", prompt_mode,
        "--steps", str(args.steps),
        "--guidance", str(args.guidance),
        "--seed-start", str(args.seed_start),
    ]
    if args.prompt_file and prompt_mode == "with_object":
        cmd.extend(["--prompt-file", str(args.prompt_file)])
    if getattr(args, "task_manifest", None) is not None:
        cmd.extend(["--tasks-path", str(args.task_manifest)])
    if not args.force:
        cmd.append("--resume")
    for tid in task_ids:
        cmd.extend(["--task-id", tid])

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"  [GPU {gpu_id}] Launching {prompt_mode}: {len(task_ids)} tasks, {nsamples} samples each")
    return subprocess.Popen(cmd, env=env, cwd=str(ROOT))


def run_generation_phase(
    tasks: list[dict], n_gpus: int, nsamples: int, scratch_root: Path, prompt_regimes: list[str], args
):
    """Run generation across GPUs for both prompt modes."""
    for prompt_mode in prompt_regimes:
        print(f"\n{'─'*70}")
        print(f"  Generation: {prompt_mode} ({n_gpus} GPUs)")
        print(f"{'─'*70}")

        # Filter tasks that still need generation
        if args.resume:
            pending = [t for t in tasks if not _generation_done(t["task_id"], nsamples, prompt_mode, scratch_root)]
        else:
            pending = list(tasks)

        if not pending:
            print(f"  All {len(tasks)} tasks already generated for {prompt_mode}. Skipping.")
            continue

        print(f"  {len(pending)} tasks pending (of {len(tasks)} total)")

        shards = _shard_tasks(pending, n_gpus)
        processes = []

        for gpu_id, shard in enumerate(shards):
            if not shard:
                continue
            task_ids = [t["task_id"] for t in shard]
            proc = _run_generation_shard(gpu_id, task_ids, prompt_mode, nsamples, scratch_root, args)
            processes.append((gpu_id, proc))

        # Wait for all GPU processes to complete
        failed = []
        for gpu_id, proc in processes:
            retcode = proc.wait()
            if retcode != 0:
                failed.append(gpu_id)
                print(f"  WARNING: GPU {gpu_id} exited with code {retcode}")

        if failed:
            print(f"  {len(failed)} GPU(s) failed for {prompt_mode}: {failed}")
        else:
            print(f"  {prompt_mode}: all {n_gpus} GPUs completed successfully")


# ── Phase B: Parallel packaging ───────────────────────────────────────

def run_packaging_phase(
    tasks: list[dict],
    nsamples: int,
    output_root: Path,
    scratch_root: Path,
    force: bool,
    prompt_regimes: list[str],
    prompt_file: Path | None = None,
    n_workers: int = 1,
    n_gpus: int = 1,
    task_manifest: Path | None = None,
):
    """Run build_final_validation_packages for each task in parallel subprocesses.

    Each task loads DepthPro on the GPU during planner-package assembly (~6 GB).
    Workers are round-robin pinned to GPUs via CUDA_VISIBLE_DEVICES to avoid all
    of them stampeding GPU 0. With 4 L40s GPUs at 44 GB each, 2 workers per GPU
    fits comfortably. Already-completed tasks are filtered out via _package_done().
    """
    n_workers = max(1, int(n_workers))
    n_gpus = max(0, int(n_gpus))

    pending: list[dict] = []
    n_skip = 0
    for t in tasks:
        if _package_done(t, output_root, prompt_regimes, nsamples):
            n_skip += 1
        else:
            pending.append(t)

    total = len(pending)
    print(
        f"  {n_skip}/{len(tasks)} already packaged, {total} pending, "
        f"running with {n_workers} worker(s)",
        flush=True,
    )
    if total == 0:
        return 0

    base_cmd = [
        sys.executable, "-u",
        str(ROOT / "tools" / "build_final_validation_packages.py"),
        "--nsamples", str(nsamples),
        "--output-root", str(output_root),
        "--scratch-root", str(scratch_root),
        "--prompt-regimes", ",".join(prompt_regimes),
    ]
    if prompt_file is not None:
        base_cmd.extend(["--prompt-file", str(prompt_file)])
    if task_manifest is not None:
        base_cmd.extend(["--tasks-path", str(task_manifest)])
    if force:
        base_cmd.append("--force")

    pending_iter = iter(enumerate(pending, 1))
    running: list[tuple[int, dict, subprocess.Popen, float]] = []
    n_ok = 0
    n_fail = 0
    completed = 0
    launched = 0
    t0 = time.perf_counter()

    def _launch_next() -> bool:
        nonlocal launched
        try:
            idx, t = next(pending_iter)
        except StopIteration:
            return False
        cmd = base_cmd + ["--task-id", t["task_id"]]
        env = os.environ.copy()
        if n_gpus == 0:
            env["CUDA_VISIBLE_DEVICES"] = ""
            placement = "CPU"
        else:
            gpu_id = launched % n_gpus
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            placement = f"GPU {gpu_id}"
        print(
            f"  [{idx:3d}/{total}] {t['task_id'][:60]} — launching on {placement}",
            flush=True,
        )
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
        running.append((idx, t, proc, time.perf_counter()))
        launched += 1
        return True

    while len(running) < n_workers and _launch_next():
        pass

    while running:
        finished_at = -1
        for i, (_idx, _t, proc, _ts) in enumerate(running):
            if proc.poll() is not None:
                finished_at = i
                break
        if finished_at < 0:
            time.sleep(2.0)
            continue

        idx, t, proc, ts = running.pop(finished_at)
        dt = time.perf_counter() - ts
        completed += 1
        if proc.returncode == 0:
            n_ok += 1
            print(
                f"  [{idx:3d}/{total}] {t['task_id'][:60]} — done ✓ "
                f"({dt/60:.1f}m, {completed}/{total} so far)",
                flush=True,
            )
        else:
            n_fail += 1
            print(
                f"  [{idx:3d}/{total}] {t['task_id'][:60]} — FAILED "
                f"(exit {proc.returncode}, {dt/60:.1f}m)",
                flush=True,
            )
        _launch_next()

    elapsed = time.perf_counter() - t0
    print(
        f"\n  Packaging summary: {n_ok} new, {n_skip} pre-done, {n_fail} failed "
        f"({elapsed/60:.1f} min)",
        flush=True,
    )
    return n_fail


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Multi-GPU benchmark study (100 samples × 370 tasks, final with-object deploy by default)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--gpus", type=int, default=4, help="Number of GPUs for generation")
    parser.add_argument("--nsamples", type=int, default=100, help="Samples per task per mode")
    parser.add_argument("--steps", type=int, default=20, help="FLUX inference steps")
    parser.add_argument("--guidance", type=float, default=30.0, help="FLUX guidance scale")
    parser.add_argument("--seed-start", type=int, default=41, help="Starting seed")
    parser.add_argument("--resume", action="store_true", help="Skip completed generation/packaging")
    parser.add_argument("--force", action="store_true", help="Regenerate everything")
    parser.add_argument("--gen-only", action="store_true", help="Run generation only, skip packaging")
    parser.add_argument("--package-only", action="store_true", help="Skip generation, run packaging only")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and exit")
    parser.add_argument(
        "--prompt-regimes",
        default="with_object",
        help="Comma-separated list: with_object,without_object",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Optional JSON prompt file override passed to generate_samples.py",
    )
    parser.add_argument(
        "--tasks", default="full",
        choices=["full", "representative"],
        help="Task set: 'full' = all 370 tasks, 'representative' = 31 selected tasks",
    )
    parser.add_argument("--output-root", type=Path, default=None, help="Optional final output root override")
    parser.add_argument("--scratch-root", type=Path, default=None, help="Optional scratch root override")
    parser.add_argument(
        "--package-workers",
        type=int,
        default=1,
        help="Number of concurrent worker subprocesses for Phase B packaging (CPU-bound).",
    )
    parser.add_argument(
        "--task-manifest",
        type=Path,
        default=None,
        help="Optional JSONL manifest override. If set, uses this manifest instead of --tasks defaults.",
    )
    args = parser.parse_args()
    prompt_regimes = [r.strip() for r in str(args.prompt_regimes).split(",") if r.strip()]
    unknown = set(prompt_regimes) - {"with_object", "without_object"}
    if unknown:
        raise SystemExit(f"Unsupported prompt regimes: {sorted(unknown)}")
    if not prompt_regimes:
        raise SystemExit("At least one prompt regime is required")

    manifest_path = None
    if args.task_manifest is not None:
        manifest_path = args.task_manifest if args.task_manifest.is_absolute() else ROOT / args.task_manifest
        if not manifest_path.exists():
            raise SystemExit(f"Task manifest not found: {manifest_path}")

    tasks = _load_tasks(args.tasks, task_manifest=manifest_path)
    output_root, scratch_root = _get_roots(args.tasks)
    if args.output_root is not None:
        output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    if args.scratch_root is not None:
        scratch_root = args.scratch_root if args.scratch_root.is_absolute() else ROOT / args.scratch_root

    # Detect available GPUs. Dry-run may execute on a login node without CUDA;
    # in that case use the requested count only to print the sharding plan.
    if args.dry_run:
        n_available = args.gpus
        n_gpus = max(1, args.gpus)
    else:
        import torch

        n_available = torch.cuda.device_count()
        n_gpus = min(args.gpus, n_available)
    if n_gpus == 0 and not args.package_only:
        print("ERROR: No GPUs available for generation phase. Use --package-only for CPU-only packaging.")
        sys.exit(1)
    if n_gpus == 0:
        print("Running CPU-only packaging (no GPUs allocated). DepthPro will fall back to CPU.")
    elif n_gpus < args.gpus:
        print(f"WARNING: Requested {args.gpus} GPUs, only {n_available} visible. Using {n_available}.")

    # Summary
    total_flux = len(tasks) * args.nsamples * len(prompt_regimes)
    print("=" * 70)
    print(f"BENCHMARK STUDY — Multi-GPU ({args.tasks}, {len(tasks)} tasks)")
    print("=" * 70)
    print(f"  Task set:         {args.tasks} ({len(tasks)} tasks)")
    print(f"  Samples/task:     {args.nsamples}")
    print(f"  Prompt modes:     {', '.join(prompt_regimes)}")
    print(f"  Total FLUX calls: {total_flux:,d}")
    print(f"  GPUs:             {n_gpus}")
    if n_gpus > 0:
        print(f"  ~per GPU:         {total_flux // n_gpus:,d} calls")
    print(f"  Output:           {output_root}")
    print(f"  Scratch:          {scratch_root}")
    print(f"  Resume:           {args.resume}")
    print()

    if args.dry_run:
        shards = _shard_tasks(tasks, n_gpus)
        for gpu_id, shard in enumerate(shards):
            print(f"  GPU {gpu_id}: {len(shard)} tasks")
            for t in shard[:5]:
                print(f"    - {t['task_id'][:55]}")
            if len(shard) > 5:
                print(f"    ... ({len(shard) - 5} more)")
        return

    scratch_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()

    # ── Phase A ───────────────────────────────────────────────────────
    if not args.package_only:
        print(f"\n{'='*70}")
        print(f"PHASE A: Generation ({n_gpus} GPUs, {total_flux:,d} FLUX calls)")
        print(f"{'='*70}")

        t_gen = time.perf_counter()
        run_generation_phase(tasks, n_gpus, args.nsamples, scratch_root, prompt_regimes, args)
        gen_elapsed = time.perf_counter() - t_gen
        print(f"\n  Phase A complete: {gen_elapsed/60:.1f} min")
    else:
        print("Skipping generation (--package-only)")

    # ── Phase B ───────────────────────────────────────────────────────
    if not args.gen_only:
        print(f"\n{'='*70}")
        print(f"PHASE B: Packaging ({len(tasks)} tasks)")
        print(f"{'='*70}")

        n_fail = run_packaging_phase(
            tasks,
            args.nsamples,
            output_root,
            scratch_root,
            args.force,
            prompt_regimes,
            args.prompt_file,
            n_workers=args.package_workers,
            n_gpus=n_gpus,
            task_manifest=manifest_path,
        )
        if n_fail > 0:
            print(
                f"\n  ERROR: {n_fail} tasks failed packaging — exiting non-zero so "
                f"downstream steps don't run on partial data.",
                flush=True,
            )
            sys.exit(2)
    else:
        print("\nSkipping packaging (--gen-only)")

    total_elapsed = time.perf_counter() - t_total
    print(f"\n{'='*70}")
    print(f"COMPLETE — {total_elapsed/60:.1f} min ({total_elapsed/3600:.1f}h)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
