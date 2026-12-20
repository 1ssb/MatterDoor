# MatterDoor

**Sampling Zero-shot Spatio-semantic Priors using Generative Models**  
Subhransu S. Bhattacharjee · Hao Lu · Dylan Campbell · Rahul Shome

[DOI: 10.48550/arXiv.2510.11014](https://doi.org/10.48550/arXiv.2510.11014) · [arXiv preprint](https://arxiv.org/abs/2510.11014) · [Project page](https://1ssb.github.io/MatterDoor/) · [Code](https://github.com/1ssb/MatterDoor) · [HF access, source and results](https://huggingface.co/datasets/Rudra1ssb/MatterDoor)

A separate workshop paper, [“Zero-Shot Generative World Priors for Planning and Object Reaching in Partially Observed Rooms”](https://openreview.net/pdf?id=WIfD3UBuWv), by Hao Lu, Subhransu S. Bhattacharjee, Dylan Campbell and Rahul Shome, appears at **RSS 2026 FM4RoboPlan**. It has its own [OpenReview record](https://openreview.net/forum?id=WIfD3UBuWv). The DOI above identifies the MatterDoor arXiv preprint. See [attribution and citations](ATTRIBUTION.md).

MatterDoor studies priors for the unseen room beyond a doorway. Its reference inference pipeline combines VLM-guided image outpainting, segmentation, monocular depth, 3D lifting and package export. The code is research software; this release does not claim a fresh reproduction of published performance.

This release includes:

- `pipeline/`: final available generation, depth, segmentation, geometry, packaging and audit source, including later aligned-package tools.
- `dataset_utils/`: source curation, annotation interface and ground-truth construction tools.
- `doorway_miner/`: later cross-dataset mining and v2 build tools; separate from the workshop dataset.
- `dataset/`: access, version and rights documentation. The matching [Hugging Face resource](https://huggingface.co/datasets/Rudra1ssb/MatterDoor) contains access/provenance instructions, reconstruction and inference source, and the same published results. It contains no annotation/index payloads or upstream scene assets.
- `results/`: publicly published paper-result sources and plots with their original license/attribution.
- `docs/`: a static project page with no build or external font dependency.

Review [dependency security and unresolved advisories](SECURITY.md) before loading images or models.

Start with [inference instructions](INFERENCE.md), [dataset access](dataset/README.md), [dataset redistribution assessment](dataset/RIGHTS.md), [model requirements](MODELS.md), and [validation limits](VALIDATION.md). Per-file source versions and modifications are in `SOURCE_MANIFEST.json`.

No pretrained weights, source images, scene meshes, depth maps, point clouds, private ground truth, infrastructure configuration or private Git history are included. The workshop planner implementation has not been recovered; this is an inference/data-tool release, not a complete reproduction of its planning experiment.

The owner's release authorization is implemented using existing grants and preserved notices, not a newly chosen blanket license. See [LICENSES/README.md](LICENSES/README.md), [NOTICE.md](NOTICE.md), and the per-file grant/provenance map in `SOURCE_MANIFEST.json`.

`results/` includes unchanged publicly published arXiv v2 result tables, ablation plots, VLM TikZ plots and metric/bibliographic source for interpretation. They are as-reported results, not newly rerun measurements. The HF resource is an access/source/results package, not a raw dataset mirror. Source-free CPU integrity, crop and geometry checks passed. The offline GPU smoke test was not run because the required existing Ollama runtime/model configuration could not be verified. Full model integration and exact dataset reconstruction remain unverified; see [VALIDATION.md](VALIDATION.md).
