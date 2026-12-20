# Validation boundaries

This release is research software with limited validation; it is not a verified scientific reproduction. Source-free CPU checks passed for integrity, synthetic cropping/overwrite protection, checksum corruption detection and geometry/export behavior. `tools/check_release.py` provides repeatable local integrity and synthetic crop checks.

The code was inspected before any entrypoint execution. Feasible checks use the existing standard library, NumPy and Pillow only. No dependency installation, inference, training, model load, raw-data scan or cluster compute job was run. GPU inference and depth/segmentation integration require an existing CUDA environment and external models and remain untested here. Dataset builders retain their real Slurm requirement.

Historical evidence is preserved as history: Final318's run metadata points to pipeline commit `256573710ecae91b23694c15587118b7b510faea` and job 105236; v2's saved audit job 133317 reports a pass for build 132549. Reading these does not establish fresh correctness or paper-metric reproduction. The current v2 checksum manifest matches the saved manifest digest, but payload digests have not been rerun.

Remaining limitations: incomplete environment lock, unrecovered workshop planner and exact 173-task rebuild provenance, unmeasured v2 total payload size, no demonstrated bitwise v2 reconstruction, and GitHub Pages deployment on this SHA-256 repository not exercised. The historical license file is preserved verbatim, accompanied by full prior Apache grants/notices and a scoped grant map; no new license decision is required for this release under the owner’s authorization. No workflow/deployment settings were changed.


## Security remediation candidate (2026-12-20)

The isolated security branch updates dependency declarations and removes the three SegFormer loading fallbacks that disabled Transformers checkpoint validation. `tools/check_checkpoint_loading.py` exercises the original load statements with fake processors/models: normal loading succeeds, while safety refusals and missing-checkpoint errors propagate without a second attempt. It does not import or execute the GPU pipeline.

`tools/check_security_dependencies.py` checks all captured Dependabot records against selected pins, validates recorded Python 3.11 metadata and overlapping direct dependency constraints, and reports unresolved items explicitly. It requires the already installed `packaging` library. This is an offline snapshot check, not a full transitive solver, live vulnerability scan or independent exploitation test. All alert records, package metadata sources and per-alert dispositions are in `security/`; see `SECURITY.md`.

Local checks use Python 3.14, NumPy 2.4.2 and Pillow 12.3.0 already installed on the Mac. They do not validate the candidate Pillow 13 or the target Linux/CUDA binary stack. No packages, models or GPU runtimes were installed. Full dependency resolution, candidate-version CPU regressions, binary imports and one-sample model integration still need a fresh Python 3.11 Linux/CUDA environment. Existing integrity/crop and geometry checks cover packaging behavior only.


## Completed selected-version CPU follow-up

The [bounded follow-up](security/VALIDATION_FOLLOWUP.md) and its sanitized JSON
receipt record the actual Pillow 13.0.0 / NumPy 2.0.2 pair passing CPU fixtures on
macOS ARM64 Python 3.12.15 and Linux x86_64 Python 3.12.3. The approved Linux run
used an isolated stdlib venv with only the two hash-verified PyPI wheels. Wheel
contents were unpacked into that venv; no pip/setuptools tools or console entrypoints
were installed. This checks imports and the named fixtures, not a complete pip
installation, all image codecs, a resolved transitive environment or model behavior.

The completed CPU allocations ended, their leases were released and results were
harvested. Full Python 3.11/CUDA binary and model integration remain pending. The
unresolved torch/Accelerate issues and the current Transformers source issue remain
tracked in SECURITY.md. All further downloads, installations and compute jobs are
paused pending a new instruction.
