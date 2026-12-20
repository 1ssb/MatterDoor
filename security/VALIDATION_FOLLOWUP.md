# Completed bounded validation — 20 December 2026

Evidence: [sanitized runtime receipts](validation-followup-20261220.json).
The selected CPU pair passed the checks below. The full inference environment,
Python 3.11 target and CUDA/model pipeline remain unvalidated. No dependency pins
were changed by this follow-up.

## Completed checks

| Environment | Actual packages | Result |
| --- | --- | --- |
| macOS ARM64, CPython 3.12.15 | Pillow 13.0.0, NumPy 2.0.2 | Synthetic crop reconstruction, overwrite refusal, corruption detection and geometry/export passed; existing offline release/dependency/checkpoint-loading checks also passed |
| Existing Linux conda, CPython 3.13.9 | Pillow 12.0.0, NumPy 2.3.4 | Synthetic CPU checks passed; these versions differ from the candidate |
| **Approved isolated Linux x86_64, CPython 3.12.3** | **Pillow 13.0.0, NumPy 2.0.2** | **Synthetic crop reconstruction, overwrite refusal, corruption detection and geometry/export passed** |

The initial system Linux Python 3.12.3 had NumPy 1.26.4 but no Pillow, so its image
checks were skipped. The existing conda runtime had torch 2.9.1 / torchvision 0.24.1,
not the proposed binary set. Nunchaku and Ollama were absent in the inspected
runtimes, and the previously referenced gpu-dev interpreter was unavailable. These
were bounded checks, not an exhaustive machine-wide environment census.

## Approved Linux wheel provenance and method

Only [Pillow 13.0.0](https://pypi.org/project/pillow/13.0.0/) and
[NumPy 2.0.2](https://pypi.org/project/numpy/2.0.2/) were downloaded from official
PyPI for this run. The receipt records their exact CPython 3.12 Linux x86_64 wheel
filenames, source URLs, sizes and published SHA-256 hashes. Both artifacts matched
those hashes before staging and again on the cluster. Neither distribution declared
an additional default runtime dependency in the reviewed metadata.

The cluster job stayed offline. Existing Python's standard library created an
isolated venv and unpacked the two verified wheel distributions into its site-packages.
No pip/setuptools/tool package or extra dependency was installed. Console entrypoints
were not generated. This validates the named package imports and CPU fixtures; it
is not a complete installer/entrypoint test or a test of every image codec.

## Allocation, leases and cleanup

| Job / run | Allocation | Outcome |
| --- | --- | --- |
| 217846 / `20261220-171747-cluster-security-cpu-validation` | 1 CPU, 2 GB, five-minute limit, zero GPUs | Completed in 12 seconds, exit 0; existing-runtime diagnostic; harvest verified 11 files / 159,484 bytes |
| 217847 / `20261220-173222-cluster-linux-py312-cpu` | 1 CPU, 2 GB, five-minute limit, zero GPUs | Completed in 3 seconds, exit 0; approved selected-version Linux checks passed; harvest verified 6 files / 8,350 bytes |

Both allocations ended and their validation leases were released promptly. No
allocation is held for this work. Synthetic temporary fixtures were cleaned by the
tests' context managers. Staged wheels, harvested/remote receipt copies and the
job-created node-local environment were retained without deletion; verified result
copies are marked prunable. Existing global environments, models and frozen evidence
were unchanged. No model/checkpoint was loaded and no GPU job was launched.

## Outstanding issues and acceptance gates

- **torch #6:** the declared repair needs torch 2.13; a matching Nunchaku binary
  pairing has not been established. Current torch 2.10 remains affected by this
  tracked low-severity advisory.
- **Accelerate #22:** no confirmed patched release was established. Keep the
  checkpoint-index path traversal/DoS issue open; an out-of-range bump alone would
  not establish repair.
- **Transformers #23:** GitHub's version-range matcher closed it, but the current
  5.10.1 source still fetches custom generation code before consent. Cached 5.20.0
  source passed a test of that function with inert download/module-loading doubles
  for local/remote identifiers and trust true/false/none. This is a source-level
  candidate, not earliest fixed release, formal advisory resolution, full installed
  library behavior or a compatibility-approved upgrade. No version change was made.
- **Full runtime:** still requires a usable isolated Linux x86_64 Python 3.11
  environment, complete transitive dependency resolution/audit, and validation of
  torch 2.10.0+cu128 / torchvision 0.25.0+cu128 / torchaudio 2.10.0+cu128 /
  Nunchaku 1.2.1 cu12.8/torch2.10/cp311, including driver/glibc and binary imports.
- **Model integration:** still requires existing authorized weights, the matching
  Ollama VLM service/model, authorized input, fresh outputs, adequate storage and a
  separately declared/approved bounded GPU sample through generation, segmentation,
  depth and export, with schema and baseline comparisons.

**Stop boundary:** the approved package downloads, isolated installation and bounded
CPU job are complete. All further downloads, installations and compute jobs are
paused. This publication records existing results and outstanding issues only.
