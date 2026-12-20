# MatterDoor media and result provenance

The presentation material comes from the author-supplied `into_the_unknown_paper/CoRL_2026.pptx`, not newly invented replacement artwork. Original deck: 15 slides, 187,669,015 bytes, SHA-256 `a4d2008b7b3f72c039fdd97fc553fcf756233091437a6a69375b7ad2f39cdb65`. The original file is preserved.

## Presentation material

The original orange MatterDoor wordmark and cute robot are from slide 1 (`ppt/media/image2.png` and `image1.png`). The waving-robot animation is the existing closing clip from slide 15 (`media6.mov`), remuxed without video re-encoding to MP4. All five saved planning/replay clips from slides 9–14 are available in the planning selector. Both embedded GIF animations from slides 4–5 are converted to H.264 MP4 for browser playback. The two qualitative image groups retain the original observation/sample order determined from slide picture positions. The source images are unmodified; the web layout shows full frames.

The authors supplied these licensed presentation materials. Their use does not license redistribution of raw upstream datasets or change existing source/data terms. Numerical results are sourced separately to the published paper. The supplied clips are existing presentation material, not new runs or a verified recording of the workshop talk. The deck filename/submission text is not a claim of CoRL acceptance or publication.

The page video is now the original author-supplied CoRL supplementary `MatterDoor_video.mp4`, with the opening CoRL-submission line removed and its AAC audio retained. It replaces the optional short illustrated summary. The original presentation clips remain available elsewhere on the page. No model inference was performed to create these assets.

## Published paper figures and numerical results

All seven ablation plots are the unchanged official arXiv v2 source PDFs rendered to SVG with Poppler. The published pipeline composite (Figure 3) is rendered in full from the same actual source archive. Archive SHA-256: `97b2caed26419deee91445fc21c0e34bc975e6927c48139cd70af1c2e3ac8de6`.

Attribution: Subhransu S. Bhattacharjee, Hao Lu, Dylan Campbell and Rahul Shome, *MatterDoor: Sampling Zero-shot Spatio-semantic Priors using Generative Models*, [arXiv:2510.11014v2](https://arxiv.org/abs/2510.11014v2), [CC BY 4.0 paper grant](https://creativecommons.org/licenses/by/4.0/). Underlying dataset elements retain their original conditions; the paper grant does not relicense them. Their use here does not change the public dataset-access scope.

The table selects best OPR@1m and placement energy from published Table 1 (`results/arxiv-v2/sections/result_tables_current.tex`). OPR fractions are displayed as percentages; energy values are unchanged. “Ours” is labelled MatterDoor, and the GT oracle is explicitly non-deployable. No result was rerun or newly certified. The mean-OPR/formula-audit and original side-conditioned protocol caveats remain linked beside the results.

## Service marks and citations

The arXiv, GitHub, Hugging Face and OpenReview marks are unmodified official-source assets identifying their linked services. They are secondary to MatterDoor and do not imply endorsement. Exact source URLs and hashes are in `MEDIA_PROVENANCE.json`.

- [arXiv brand-use guidance](https://info.arxiv.org/brand/brand-guidelines.html): acknowledge and link the arXiv corpus source used for the paper material. This project was not reviewed or approved by, nor does it necessarily express or reflect the policies or opinions of, arXiv.
- [GitHub permitted project/social linking](https://brand.github.com/foundations/logo).
- [Official Hugging Face project brand assets](https://huggingface.co/brand).
- OpenReview mark: official `openreview/openreview-web`, revision `0a5580a786ac8e8d5dbaa9331f042a133636f062`, `public/images/openreview_logo_512.png`; its upstream AGPL-3.0 notice is retained verbatim in `assets/brands/OpenReview-AGPL-3.0.txt`. No new ownership or trademark endorsement is claimed.

MatterDoor remains the primary project/citation. The page says Hao Lu presented the work at RSS 2026 FM4RoboPlan, and separately links the workshop paper in its own published title/author order. The single MatterDoor BibTeX entry is unchanged.

## Scope retained

The public v0.1.0/HF source/results/access resources remain unchanged and do not supply the complete benchmark. The page includes selected existing presentation examples; it does not add scene-specific annotation/index tables, full source/derived scene packages, weights, recovered workshop planner code, newer BeliefMapNav results or private agreement/recipient records. Existing copyright/grant notices are preserved.

`MEDIA_PROVENANCE.json` gives each asset's source member, version, hash and transformation, and every displayed numerical value. The presentation redesign was published at code commit `d3817e4dfcd996f68de48a4eed1c1a18e6a2714576baff44dc68cf3a259d89fa`. This subsequent narrative revision is local only.

## Narrative and planning-source revision

World variations and their uses precede the planning application. The object/occupancy conceptual panel is unmodified slide-3 `ppt/media/image8.png`. The workshop paper was read in full from the authors’ accepted eight-page PDF (SHA-256 `0acbc6f240d9f339cf76069d44ccf05584a11c7caca1e2280f612b2ba63d404e`); the current automated OpenReview PDF request is challenged, so no fresh remote byte comparison is claimed. Planning text follows its paired occupancy/target construction and Eqs. 3–6. The selected planning table uses Table II, p. 5, without a rerun. Target success and collision are separate GT replay metrics. The paper’s 0.25 m sampled-target test and 1 m GT evaluation threshold are distinguished. Observed visible GT geometry is explicitly fused into the samples (p. 4), so the page does not assert that every use of GT happens only during replay.

The seven generative plots and selected generative table remain sourced to MatterDoor arXiv v2; planning table values are separately sourced to the workshop paper. The single primary MatterDoor citation and both published author orders are unchanged. The source, image and clip hashes in MEDIA_PROVENANCE.json preserve traceability without repeating provenance labels throughout the narrative. This new page revision has not been committed, pushed or deployed.


## Original CoRL video correction

The full original supplementary video is the active page player, with native controls and audio. The source identity, title-card edit, duration and poster extraction are recorded in `MEDIA_PROVENANCE.json`. Repeated source/license labels and attribution links were removed from the rendered page; these provenance and grant records remain available in the repository.


## Venue-neutral opening

At the owner’s instruction, the opening “Submitted to the 10th Conference on Robot Learning, 2026” line is removed from the active page video. The rest of the footage and original AAC audio remain; video frames are re-encoded for this targeted edit. The original source remains unchanged. The current public video uses a new asset URL to avoid serving the prior cached title card.
