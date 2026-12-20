# Validation boundaries

This release is research software with limited validation; it is not a verified scientific reproduction. Source-free CPU checks passed for integrity, synthetic cropping/overwrite protection, checksum corruption detection and geometry/export behavior. `tools/check_release.py` provides repeatable local integrity and synthetic crop checks.

The code was inspected before any entrypoint execution. Feasible checks use the existing standard library, NumPy and Pillow only. No dependency installation, inference, training, model load, raw-data scan or cluster compute job was run. GPU inference and depth/segmentation integration require an existing CUDA environment and external models and remain untested here. Dataset builders retain their real Slurm requirement.

Historical evidence is preserved as history: Final318's run metadata points to pipeline commit `256573710ecae91b23694c15587118b7b510faea` and job 105236; v2's saved audit job 133317 reports a pass for build 132549. Reading these does not establish fresh correctness or paper-metric reproduction. The current v2 checksum manifest matches the saved manifest digest, but payload digests have not been rerun.

Remaining limitations: incomplete environment lock, unrecovered workshop planner and exact 173-task rebuild provenance, unmeasured v2 total payload size, no demonstrated bitwise v2 reconstruction, and GitHub Pages deployment on this SHA-256 repository not exercised. The historical license file is preserved verbatim, accompanied by full prior Apache grants/notices and a scoped grant map; no new license decision is required for this release under the owner’s authorization. No workflow/deployment settings were changed.
