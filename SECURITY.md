# Dependency security status

The remediation was merged in PR #7. The full inference runtime remains unvalidated
and is not security-clean. No GitHub alert was dismissed. The recorded post-merge
GitHub snapshot had two open alerts; a third issue remains source-unverified. The static project page has no Python runtime; the image,
model and dataset tools are the relevant Python exposure.

## Inventory and proposed changes

The paginated [open-alert API](https://docs.github.com/en/rest/dependabot/alerts#list-dependabot-alerts-for-a-repository)
returned **101 open Dependabot records** (5 critical, 40 high, 30 medium/moderate,
26 low), all on `environments/requirements-historical.txt`, at base main `c5c852e`.
The exact timestamp, source URLs and individual advisories are in
[the captured inventory](security/github-alerts-open.json).
Eight package-name spellings normalize to seven distributions (Pillow/pillow).
All returned relationships are direct/runtime. These labels describe declarations,
not confirmed installed packages or successful attacks.

| Distribution | Alerts | Original pin → candidate | Disposition |
| --- | ---: | --- | --- |
| Pillow | 56 | 12.2.0 → 13.0.0 | Declared fixed versions cover all captured ranges, including all critical alerts |
| filelock | 29 | 3.20.3 → 4.3.0 | Declared fixed versions cover all captured ranges, including low severity |
| fsspec | 1 | 2025.3.0 → 2026.6.0 | Declared fixed version selected |
| onnx | 6 | 1.21.0 → 1.22.0 | Declared fixed version selected |
| torch | 4 | 2.8.0+cu128 → 2.10.0+cu128 | Three covered; one low remains |
| transformers | 4 | 5.0.0rc3 → 5.10.1 | Three declared fixes; custom-generation issue remains unverified |
| accelerate | 1 | 1.10.0 retained | No confirmed patched release |

[The per-alert assessment](security/alert-assessment.json) accounts for every
record: **98 select a declared patched version**, two remain within affected ranges,
and one is outside its advisory range but has no confirmed fix. These are projected
manifest outcomes, not claims that live GitHub alerts have closed or vulnerabilities
have been independently reproduced or ruled out.

The legacy requirements filename remains so existing references keep working.
Its header now identifies a maintained candidate, with the original snapshot
recoverable from base main; historical evidence is not silently relabelled as a
successful new run. Both data-tool pyprojects raise Pillow's floor to 13 and Python's
to 3.11. `dataset_utils` raises torch/vision floors and also constrains its transitive
filelock/fsspec dependencies to avoid reintroducing these captured vulnerable ranges.
Python 3.10 environments need migration before using these updated declarations.

## Compatibility and transitive dependencies

The coordinated binary set is torch 2.10.0, torchvision 0.25.0, torchaudio 2.10.0,
all CUDA 12.8, with the **Nunchaku 1.2.1 torch2.10 cp311 Linux wheel**.
The [CUDA index](https://download.pytorch.org/whl/cu128/) lists the matching
[torch](https://download.pytorch.org/whl/cu128/torch/),
[torchvision](https://download.pytorch.org/whl/cu128/torchvision/) and
[torchaudio](https://download.pytorch.org/whl/cu128/torchaudio/) artifacts.
[Nunchaku release assets](https://github.com/nunchaku-ai/nunchaku/releases/tag/v1.2.1)
were checked and captured in `security/nunchaku-release.json`; no wheel was installed.
Do not replace this binary with the unrelated PyPI project also named `nunchaku`.

[Version-specific PyPI metadata](security/candidate-metadata.json) establishes:

- torchvision 0.25 and torchaudio 2.10 require torch 2.10; updating torch alone
  would leave the original binary packages incompatible.
- Transformers 5.10.1 requires huggingface-hub >=1.5,<2. The candidate uses 1.7.2,
  within diffusers 0.38's >=0.34,<2 range. This changes HTTP/cache dependencies;
  model integration and offline-cache behavior still need validation.
- diffusers 0.38 already requires safetensors >=0.8.0-rc.0, conflicting with the
  original 0.6.2 pin. Selecting stable 0.8.0 repairs that direct constraint.
- filelock is also pulled by torch, diffusers and huggingface-hub; fsspec by torch
  and huggingface-hub. Their explicit pins/floors protect those transitive paths.
- Nunchaku's [runtime declarations](https://github.com/nunchaku-ai/nunchaku/blob/v1.2.1/pyproject.toml)
  additionally require Accelerate, diffusers, Hub, PEFT, protobuf, sentencepiece,
  torchvision and Transformers. The binary ABI is a stronger constraint than its
  broad source requirements. Optional old PyG torch2.8 wheels remain commented out
  and must not be enabled against this new stack.

The offline checker validates Python 3.11 and overlapping edges among the captured
selected pins. It is **not a full transitive resolver**: PEFT and other unpinned
packages, platform wheel tags, glibc, NVIDIA driver/runtime compatibility and all
indirect vulnerabilities still require a fresh target-environment resolve/audit.
Merging this maintenance candidate does not establish successful model integration.
The file remains incomplete (Ollama, timm, requests and pillow-heif are used but not
all pinned); this change does not invent a tested complete environment lock.

## Exposure and unresolved items

Pillow opens input images in inference, crop reconstruction and mining. Image
parsers are therefore directly relevant. Filelock and fsspec are dependency-level
exposure; there is no direct repository use of their locking or reference-filesystem
APIs. Many filelock advisories concern Windows/local-filesystem races, but all are
covered rather than dismissed on the basis of the Linux target. ONNX is declared
for model tooling; no direct `onnx` Python import was found in the released source.
Model-library use can still be transitive. Lack of a direct call is not proof of
non-exposure.

Torch handles model loading, and DepthPro uses `torch.load`. SegFormer loaders
previously caught any ValueError, disabled Transformers' checkpoint safety check
and retried. That fallback is removed from all three entrypoints; successful loads
keep the same arguments and safety errors now propagate. This is a deliberate
change for runtimes/checkpoints previously relying on the bypass.

Three records need continued tracking:

- **#6, low: [GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47)**,
  torch.jit.script memory corruption. GitHub declares torch 2.13.0 fixed. The
  inspected Nunchaku release has torch2.8–2.11 wheels, no torch2.13 wheel. Upgrading
  the declaration to 2.13 alone would break the binary pairing. Keep this open until
  a supported binary or validated rebuild exists; no advisory backport was assumed.
- **#22, moderate: [GHSA-4j2p-28q2-5m79](https://github.com/advisories/GHSA-4j2p-28q2-5m79)**,
  Accelerate sharded-checkpoint path traversal/DoS. No patched version is declared.
  [Accelerate 1.16 source](https://github.com/huggingface/accelerate/blob/v1.16.0/src/accelerate/utils/modeling.py#L1910-L1913)
  still joins index values to the checkpoint directory without validation in that
  sequence. A bump beyond the reported range would not establish a repair. Retain
  1.10 pending an upstream fix and validation; load only authorized, reviewed local
  checkpoint files. Offline mode alone does not sanitize malicious cached files.
- **#23, high: [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39)**,
  Transformers custom generation downloads before consent. No patched version is
  declared. 5.10.1 is outside its stated <=5.8.1 range, but
  [its loader source](https://github.com/huggingface/transformers/blob/v5.10.1/src/transformers/generation/utils.py#L463-L486)
  still fetches before checking consent. The pipeline does not directly call
  `load_custom_generate`, but do not treat this as a repair. Avoid custom-generation
  repositories, retain offline execution and trusted local models, and recheck the
  upstream fix before marking resolved.

Other Transformers advisories concern malicious configuration/model loading, which
is relevant to model libraries even when the application's direct class is SegFormer.
`trust_remote_code=False` and `weights_only=True` alone do not repair affected
library versions. Trusted inputs are containment guidance, not patched dependencies.

## Verification and remaining gates

Run with existing installed tools:

```sh
python3 -B tools/check_security_dependencies.py
python3 -B tools/check_checkpoint_loading.py
python3 -B tools/check_release.py
python3 -B tools/smoke_geometry_export.py
```

These cover snapshot accounting, overlapping pin metadata, failure propagation,
release integrity, crop behavior and geometry/export. See [validation limits](VALIDATION.md).
The original host checks used Pillow 12.3. Later bounded checks below exercised
Pillow 13.0.0 and NumPy 2.0.2 on Mac and Linux Python 3.12; they do not validate
the full inference dependency set or CUDA. No dependency installation, GPU inference, checkpoint load,
cluster job, push, alert dismissal or security-setting change was performed.

Before deployment or claiming a validated runtime: resolve the whole environment in a fresh Python 3.11
Linux environment without `--no-deps`; audit the resolved transitive graph; check
binary imports and target driver/glibc; exercise Pillow 13 crop/geometry behavior;
then run one authorized sample through generation, segmentation, depth and export
with existing licensed weights. Record output/schema and numerical differences
against an authorized baseline. Do not update frozen evidence. GPU jobs require the
project's declaration and approval workflow. Requery GitHub after merging; retain
the unresolved records above even if range-only automation stops reporting one.

The code-scanning API returned `404: no analysis found`; that is no scan evidence,
not a clean scan. The secret-scanning open-alert query returned an empty list with
a scope warning; this does not certify an exhaustive credential audit. Access scopes
were not changed. This task covers the reported dependency inventory, plus the
related checkpoint-safety bypass found during source review.


## Later bounded validation

The [20 December follow-up](security/VALIDATION_FOLLOWUP.md) records actual selected-version Mac CPU checks, a completed bounded Linux CPU job, allocation/cleanup, a source-level Transformers candidate, and the completed specifically approved Linux CPU-package validation. It supersedes the earlier host-version limit for the named Mac/Linux Python 3.12 CPU checks; full Python 3.11/CUDA acceptance remains open. No dependency pins changed.
