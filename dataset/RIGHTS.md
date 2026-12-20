# Dataset redistribution boundary

This source/results/access resource includes no scene-specific annotation/index tables or upstream scene payloads. Code grants and paper licenses do not establish rights to those excluded materials.

## Referenced terms and unresolved applicability

The [Matterport3D project/access page](https://niessner.github.io/Matterport/) links [academic-use terms](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf). The referenced dataset-linked snapshot is dated 29 August 2017. It defines derived information broadly. Sections 2.2 and 2.4(a) restrict use to non-commercial academic purposes and preserve attribution/notices. Section 2.4(b) requires the agreement or its link with distributed derived information; substantial direct/derived distribution requires affirmative acceptance before access and a retained recipient record. Section 2.4(c) adds reasonable-efforts recipient name/email/institution, consent for collection/sharing with Matterport and its internal/outreach use, and prompt provision of the collected information, subject to applicable law. No definition of substantial was found.

A separate [Matterport academic EULA page](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data) is dated 18 May 2021. Referencing either public version does not establish which terms govern every source cohort or a proposed annotation distribution. Complete source-specific acquisition/derivation provenance, applicable redistribution terms and access conditions have not been established for all excluded annotation/index records. Those materials remain excluded.

The [Structured3D site](https://structured3d-dataset.org/) separates its code license from its [data terms](https://drive.google.com/file/d/13ZwWpU_557ZQccwOUJ8H5lvXD7MeZFMa/view). The referenced terms limit use to non-commercial research/education, prohibit redistribution of downloaded data in whole or part and require citation. They do not explicitly settle every independently authored derivative-annotation scenario. No scene-specific Structured3D or mixed-source table is supplied, and a gate would not override these terms.

## Included and excluded components

| Component | Resource scope | Conditions and limitations |
|---|---|---|
| Inference, geometry/package/export, metrics/audit, dataset-construction and generic reconstruction source | Included. | Existing grants, historical attributions and separate vendor notices are retained. See [license scope](../LICENSES/README.md) and SOURCE_MANIFEST.json. No new blanket data license is granted. |
| Publicly published arXiv v2 result sources/plots | Included. | As-reported scholarly results with paper attribution; not scene payloads or new measurements. See [results and caveats](../results/README.md). |
| Generic schema/version descriptions, aggregate historical counts and checksum-manifest digest | Included as documentation. | These do not supply membership tables or validate the underlying payload afresh. |
| Task/source-image/GT identifiers, room/class/visibility labels, doorway crop rectangles and curation/keep-drop indices | Excluded in full. | Authored metadata grants do not clear all source-derived information. Complete per-record provenance and applicable terms/access conditions remain unresolved. No non-substantial exemption is asserted from file size or absence of pixels. |
| Source/cropped/generated imagery, camera calibration/poses, OBBs, depth, meshes, room inventories and point clouds | Excluded. | Authorized users obtain upstream data through official access; this resource supplies no mirror or access bypass. |
| Structured3D downloaded assets, transformed copies and scene-specific/mixed-source annotations | Excluded. | Upstream non-redistribution terms and unresolved derivative scope remain separate from code rights. |
| Generated world/sample/package archives and pretrained weights/caches | Excluded. | Input/model terms are independent. Refer to [model inventory](../MODELS.md) for official sources and recorded versions. |
| Private evaluation truth, infrastructure, reviewer records and personal material | Excluded. | Outside the source/results/access resource. |

## Access and later distribution conditions

Use the official source-dataset workflows and accept the applicable provider terms. Source access alone does not supply missing historical calibration/task/GT/prompt intermediates or establish exact raw-to-paper reconstruction. See [dataset access](README.md) and [validation boundaries](../VALIDATION.md).

Any later annotation distribution must first establish its exact source provenance, applicable terms and authorized scope. A conservative potentially-substantial option requires version-bound pre-access affirmative agreement, retained recipient/version records and lawful recipient-information/consent/onward handling. A generic HF gate or an authored metadata MIT notice alone is insufficient. This resource configures no such recipient workflow and includes no annotation payload. A numerical substantiality ruling is not claimed; conservatively applying the stricter controls would not by itself establish compliance.

For authorized Matterport3D use, cite Angel Chang, Angela Dai, Thomas Funkhouser, Maciej Halber, Matthias Niessner, Manolis Savva, Shuran Song, Andy Zeng and Yinda Zhang, *Matterport3D: Learning from RGB-D Data in Indoor Environments*, 3DV 2017. For the separate later Structured3D lineage, cite Jia Zheng, Junfei Zhang, Jing Li, Rui Tang, Shenghua Gao and Zihan Zhou, *Structured3D: A Large Photo-realistic Dataset for Structured 3D Modeling*, ECCV 2020. Preserve upstream terms and attribution with permitted derived publications; direct users to official access rather than mirrors.
