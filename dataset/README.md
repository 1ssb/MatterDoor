# MatterDoor dataset access

The matching [Hugging Face resource](https://huggingface.co/datasets/Rudra1ssb/MatterDoor) contains access/provenance instructions, reconstruction and inference source, and publicly published paper-result files. It is not the complete MatterDoor dataset: all scene-specific annotation/index tables and source/derived scene assets are excluded.

The GitHub code bundle includes no per-scene annotation rows, source images, depth, meshes or point clouds. It includes generic reconstruction tools, dataset-building source and the rights assessment in [RIGHTS.md](RIGHTS.md). `versions.json` describes the distinct Final318, workshop173 and frozen-v2 lineages without redistributing scene-specific payload.

Authorized source datasets are obtained from [Matterport3D](https://niessner.github.io/Matterport/) and [Structured3D](https://structured3d-dataset.org/). Their terms remain separate from MatterDoor’s authored code/metadata rights. No generic Hugging Face gate or MIT tag alone establishes compliance with upstream conditions.

The HF access guide explains upstream access and reconstruction limitations without publishing those tables. Authorized users can obtain upstream data through the official processes and run the supplied curation/reconstruction source, but exact reconstruction requires withheld historical records and has not been demonstrated. Dataset access alone does not recover those records.
