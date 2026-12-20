# External model inventory

No model weights are included. The source defaults are preserved; Hugging Face caches and the local Ollama model must be prepared independently under their respective terms. Sizes below are named-file observations, not fresh weight checksums.

| Component | Source / recorded revision | Observed weight bytes | Redistribution / use terms |
|---|---|---:|---|
| FLUX.1-Fill-dev base components | [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), snapshot `358293da0354175698b67ec8299acf928313a78a` | Base directory total not measured. | [FLUX dev non-commercial license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/blob/main/LICENSE.md); do not treat it as MIT. |
| Nunchaku FLUX transformer | [nunchaku-tech/nunchaku-flux.1-fill-dev](https://huggingface.co/nunchaku-tech/nunchaku-flux.1-fill-dev), revision `bd9090363fdf5ad9fee222e8d9ef5f0dd8060682`, `svdq-int4_r32-flux.1-fill-dev.safetensors` | 6,770,275,936 | Current official model card explicitly lists the FLUX dev non-commercial license and BFL attribution. Snapshot-specific complete notice not recovered. |
| Nunchaku T5 | [mit-han-lab/nunchaku-t5](https://huggingface.co/mit-han-lab/nunchaku-t5), revision `0578552b77c770ac982ecf631d3c06af9f290d85`, `awq-int4-flux.1-t5xxl.safetensors` | 2,986,819,952 | Separate model/quantization notices; do not infer weight license from Nunchaku runtime code. No redistribution proposed. |
| DepthPro | [Apple](https://github.com/apple/ml-depth-pro), checkpoint `depth_pro.pt`; no checkpoint revision/digest verified here | 1,904,446,787 | Apple sample-code/weight license; vendored source has separate Apple notice and acknowledgements. |
| SegFormer B5 ADE20K | [NVIDIA](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640), snapshot revision unverified | 338,983,700 | Model card labels license “other”; exact applicable pretrained-weight terms need review before redistributing weights. |
| Qwen2.5-VL 7B Instruct | [Qwen](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` | 16,584,414,560 across five safetensors shards | Model card Apache-2.0. This observed HF snapshot is distinct from the inference core's Ollama `qwen2.5vl:7b` deployment; Ollama conversion/version not pinned. |

The referenced FLUX dev license distinguishes outputs from model derivatives and allows output uses subject to its conditions. This does not authorize republishing source-dataset content preserved by an outpainting. Generated imagery and 3D predictions are not included in this resource.
