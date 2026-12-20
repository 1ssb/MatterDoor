# Inference and pipeline entrypoints

The source snapshot is `into_the_unknown` commit `35722ca42ffe3859633a01c8d3c0ae5e7d5b6048`. Local and cluster versions and the historical run pin are distinguished in `SOURCE_MANIFEST.json`. The release includes the final available inference core and selected final-package tooling; it does not merge the later fork-benchmark rework into the workshop method.

Paths and shell examples below start from the code repository root. Run each pipeline example in a fresh shell at that root.

## Dependencies

Use an existing compatible Linux/CUDA environment only after reviewing [security status](SECURITY.md). No environment was installed during release preparation or security remediation. `environments/requirements-historical.txt` retains its legacy filename but now contains a **maintained remediation candidate**, not the original historical pins or a validated install lock. The original file remains recoverable from base commit `c5c852e`. The candidate targets Python 3.11/CUDA 12.8, pairs torch 2.10.0 with torchvision 0.25.0, torchaudio 2.10.0 and the Nunchaku 1.2.1 torch2.10 binary, and updates affected image/locking/filesystem/ONNX/Transformers dependencies. Both data-tool packages now require Python 3.11 for Pillow 13.

Known issues remain in torch, Accelerate and custom-generation loading in Transformers; this candidate is not a security-clean environment. Do not load untrusted model repositories or checkpoints. Upstream checkpoint safety checks remain enabled, and a refusal must be resolved by using a compatible patched runtime and an authorized checkpoint rather than bypassing the check. See `SECURITY.md` for individual advisories and validation gates.

The inference imports additionally require Ollama, timm, requests and pillow-heif; these are still missing from the legacy requirements file. Core geometry uses NumPy, SciPy, Pillow and matplotlib; `dataset_utils` declares additional curation dependencies in its pyproject. A running preconfigured local Ollama service with `qwen2.5vl:7b` supplies the original VLM gate. The later Hugging Face Qwen snapshot is not automatically a substitute for this service. See `MODELS.md` for external weights and terms. Some older pipeline notes describe Python 3.10; the maintained candidate and data-tool metadata require 3.11.

## One image

The original standalone interface is retained:

```sh
cd pipeline
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline \
python internal/flux_runtime.py --image /path/to/authorized_crop.png --target chair \
  --output /path/to/new_output --nsamples 1 --steps 20 --guidance 30
```

This command performs GPU inference and contacts the configured local Ollama server. It has **not** been run in this release review. All referenced models must already be present in the local model cache. For DepthPro, place an authorized checkpoint at `pipeline/src/depth_pro/checkpoints/depth_pro.pt`; the bundled loader fails clearly if absent and does not download it. Do not run on a cluster login node.

## Dataset-conditioned package build

After reconstructing or obtaining the authorized complete benchmark layout described in `dataset/README.md`:

```sh
cd pipeline
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline \
python tools/build_final_validation_packages.py --tasks-path /path/to/full_tasks.jsonl \
  --task-id YOUR_TASK_ID --nsamples 1 --prompt-regimes with_object \
  --output-root /path/to/new_packages --scratch-root /path/to/new_intermediates
```

The builder calls `internal/generate_samples.py`, `tools/assemble_planner_package.py`, `tools/e2e_3d_pipeline.py` and `tools/export_smoke_test_contract.py`. Those files, the complete bundled DepthPro adapter/network and their local source imports are included. It needs source crop/calibration/GT packages and prompt JSON; no annotation-only indices or those dataset-conditioned inputs are supplied by this resource. The historical full benchmark uses 100 samples; test one sample first. Exported occupancy, semantic supports, camera/frame metadata and search-volume artifacts are available to downstream planners.

Later `pipeline/tools/` modules support aligned and strict GT/observation packages used by the workshop package lineage. Their names and source hashes are inventoried; none were executed on frozen packages in this preparation. Use a new output directory and inspect each CLI before execution. The workshop planner itself is not in the consolidated source and its published planning results are not certified by packaging the inference code.

## No-data checks

`python tools/reconstruct_crops.py --help` and `python tools/verify_local_dataset.py --help` require only the standard library at import; crop reconstruction needs Pillow when run. `python -B tools/check_release.py` parses the bundled sources, checks manifest integrity and runs a small synthetic crop reconstruction. It installs nothing, accesses no network and performs no model inference.

Metric/report source is included at `pipeline/tools/build_metric_tables.py`, `build_projection2d_metrics.py`, `build_final318_baseline_packet.py`, `build_final318_results_report.py` and `vlm_stage_metrics.py`. These implement the legacy metric families and do not supply the missing planning executor. The matching HF resource carries unchanged as-published result sources from the actual arXiv v2 archive.

`python -B tools/smoke_geometry_export.py` runs source-free CPU checks of frame conversion, rigid translation, empty clouds, PLY round-trip and polygon boundary behavior. This is not a GPU integration test.
