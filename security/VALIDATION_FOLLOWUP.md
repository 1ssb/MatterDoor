# Bounded validation follow-up — 20 December 2026

This is a local follow-up to the merged remediation, not a validated Linux/CUDA environment.
Evidence: [sanitized runtime receipt](validation-followup-20261220.json). The full
internal receipt and allocation record are ledgered separately. No dependency pins
were changed in this follow-up.

## Checks completed

- **Mac, actual selected CPU packages:** CPython 3.12.15, ARM64, Pillow 13.0.0 and
  NumPy 2.0.2 passed synthetic crop reconstruction, overwrite refusal, corruption
  detection and geometry/export checks. All existing offline release/dependency/
  checkpoint-loading checks also passed in that isolated environment. This does
  not test Python 3.11, Linux wheels, torch or CUDA.
- **Bounded cluster job:** one CPU, 2 GB RAM, five-minute limit, zero GPUs;
  completed in 12 seconds with exit 0. No installation, download or checkpoint load.
  System Python 3.12.3 had NumPy 1.26.4 but no Pillow, so image checks were skipped.
  The existing conda Python 3.13.9 had Pillow 12.0.0 / NumPy 2.3.4 and passed the
  synthetic CPU checks. Its torch 2.9.1 / torchvision 0.24.1 and other model packages
  differ from the candidate. Nunchaku and Ollama were absent in the inspected
  environments; the previously referenced gpu-dev interpreter was unavailable.
- **Cached Transformers source:** a test of the captured `load_custom_generate`
  function, with file download and module execution replaced by inert doubles,
  confirms consent precedes download in 5.20.0 for local and remote repositories.
  The captured current 5.10.1 source downloads first. No Transformers package was
  installed. This establishes a source-level candidate, not earliest fixed release,
  formal advisory resolution, dependency compatibility or full library behavior.

## Allocation and cleanup

Slurm job 217846 / run `20261220-171747-cluster-security-cpu-validation` completed;
there is no remaining allocation. The `registry-security-cpu` lease was released
promptly after completion. Harvest verified 11 files / 159,484 bytes. The remote
copy is retained and marked prunable, without deletion. Only synthetic temporary
fixtures were automatically cleaned by their test context. Existing environments,
models and frozen evidence were not changed.

## Package proposal — approval required, no download or install performed

The smallest next package step would validate the selected CPU versions on the
existing Linux system interpreter; it would not validate the GPU stack:

| Package | Exact version | Source | Proposed target | Purpose |
| --- | --- | --- | --- | --- |
| Pillow | 13.0.0 | [Official PyPI](https://pypi.org/project/pillow/13.0.0/) | Fresh isolated Linux x86_64 CPython 3.12 environment | Repeat image/crop/overwrite tests with the candidate Linux wheel |
| NumPy | 2.0.2 | [Official PyPI](https://pypi.org/project/numpy/2.0.2/) | Same environment | Repeat geometry/export tests at the candidate array version |

If specifically approved, select binary wheels matching CPython 3.12 / Linux x86_64
from official PyPI metadata, verify the published artifact hashes, download on the
Mac, stage only those artifacts, and install offline into a fresh isolated cluster
environment using existing Python/pip. No global package changes, source builds,
extra tools or model downloads are proposed. Exact wheel filenames/hashes still
need metadata review before execution; no additional package artifacts were fetched after
the user's hold. Continued use of the already installed Mac pair is approved.

## Still required for Linux/CUDA validation

1. A usable isolated **Linux x86_64 CPython 3.11** environment matching the recorded
   inference target. Neither inspected Linux interpreter matches that target;
   this is a bounded check, not an exhaustive machine-wide environment census.
2. An explicitly reviewed and approved complete artifact/installation plan for
   the pinned inference requirements plus missing runtime dependencies. The key
   binary set remains torch 2.10.0+cu128, torchvision 0.25.0+cu128,
   torchaudio 2.10.0+cu128 and Nunchaku 1.2.1 cu12.8/torch2.10/cp311. No GPU-stack
   download or installation is approved by the small CPU-package proposal above.
3. Full target-platform transitive resolution and audit, then selected-version CPU
   regressions, binary imports and driver/glibc compatibility checks. The current
   metadata-edge checker does not establish a resolved installation lock.
4. Existing authorized weights, an Ollama service/model matching the VLM gate, a
   synthetic or authorized test crop and a fresh output directory. Confirm paths
   and licensing before loading models; cached files are not automatically trusted.
5. A separately declared/approved bounded GPU smoke job covering generation,
   segmentation, depth and export, with schema and baseline comparisons. The CPU
   authorization did not launch or approve that GPU job.
6. Retain torch #6 and Accelerate #22 as unresolved; review the Transformers source
   candidate and its companion dependency constraints before proposing a version
   change for #23. No unknown-fixed-version upgrade or alert dismissal is justified.

The user requires specific approval for any further downloads or installations.
