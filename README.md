## BiA-FSVLM: Gain-Guided Bidirectional Alignment Enhanced Vision-Language Model for Remote Sensing Farmland Segmentation

This repository contains the reference implementation of **BiA-FSVLM**, submitted to an IEEE journal special issue (paper currently under anonymous review). BiA-FSVLM extends [FSVLM](https://github.com/WithoutOcean/FSVLM-A-Vision-Language-Model-for-Remote-Sensing-Farmland-Segmentation) with a **gain-guided bidirectional alignment** mechanism that lets SAM image embeddings and segmentation-prompt embeddings explicitly condition each other *before* mask decoding, instead of only combining them implicitly inside a single `[SEG]` token.

> This repository is anonymized for double-blind review. Author names, the paper link, and the citation entry will be added after the review process concludes.

### Abstract

Accurate segmentation of farmland parcels is an important basis for agricultural remote sensing monitoring, crop mapping, yield estimation and land resource management. Existing vision-language segmentation methods such as FSVLM combine a multimodal large language model with a segmentation model to achieve text-guided farmland extraction, but remote sensing farmland images generally have irregular plot shapes, fuzzy boundaries, broken distribution, and mixed backgrounds (grassland, bare soil, water bodies, buildings), which makes it difficult to establish fine-grained correspondence between linguistic cues and local image regions. BiA-FSVLM moves cross-modal interaction from the final mask-decoding stage into the pre-decoding feature space: lightweight **VisualFeatureRefiner** and **PromptRefiner** modules refine the SAM image embedding and the `[SEG]` prompt embedding respectively, each estimating a proxy gain from feature stability, energy consistency, and residual magnitude. The core **BiAlign** (BidirectionalSAMTextAligner) module then uses these gains to gate image-to-prompt and prompt-to-image correction: a branch with non-positive estimated gain is closed, and an active branch is applied with a norm-limited residual update, so unreliable refinements cannot over-perturb the frozen SAM feature space.

### Method overview

```
image ──► frozen SAM image encoder ──► VisualFeatureRefiner ──► X^v, visual gain g_v
                                                                        │
text (with [SEG]) ──► LLaVA/LLaMA ──► text_hidden_fcs ──► PromptRefiner ──► P^r, prompt gain g_p
                                                                        │
                                        gain-guided BiAlign (image-to-prompt / prompt-to-image)
                                                                        │
                                        X*, P* ──► frozen SAM prompt encoder ──► SAM mask decoder ──► mask
```

- **VisualFeatureRefiner**: pre-norm, multi-scale dilated-convolution (dilations 1/2/4) residual branch with a zero-initialized, conservatively-gated output — an exact identity map at initialization.
- **PromptRefiner**: lightweight two-layer feedforward residual block over the projected `[SEG]` prompt embedding.
- **BiAlign**: converts the two proxy gains into non-negative branch weights; the image-to-prompt branch lets the prompt query image tokens, the prompt-to-image branch lets image tokens query the *original* projected prompt tokens (not the image-corrected prompt, to keep the two corrections independent); both residuals are norm-limited before being added back.

All three modules are always active in this repository — this is the single "full" configuration reported as the paper's main result. SAM's image/prompt encoder stay frozen throughout; only the SAM mask decoder and the three added modules are trained, together with a LoRA adapter on the LLM backbone.

### Results on FarmSeg-VL (held-out test split)

| Model | mAcc | mIoU | mDice | mRecall |
|---|---|---|---|---|
| **BiA-FSVLM (this repo)** | 88.07 | 79.64 | **89.24** | **90.03** |
| MaskFormer | 87.84 | **80.04** | 87.39 | 87.83 |
| SegNeXt | 86.82 | 78.95 | 86.68 | 86.82 |
| Deeplabv3+ | 86.62 | 77.25 | 86.64 | 86.60 |
| SegFormer | 73.08 | 59.09 | 73.16 | 73.10 |
| UGFF-VLM | **88.66** | **80.98** | 88.92 | 88.76 |
| FarmSeg_VLM | 87.53 | 76.05 | 86.34 | 86.71 |
| FSVLM | 81.22 | 63.03 | 78.44 | 81.47 |

BiA-FSVLM is not the top method on mIoU/mAcc (MaskFormer and UGFF-VLM are each slightly ahead), but obtains the best mDice and mRecall among all compared models, and improves mIoU over the original FSVLM baseline by +16.61 points. See the paper for the full module-level and BiAlign-internal ablations, regional analysis, and efficiency comparison.

## Installation

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation   # optional, speeds up attention
```

## Pre-trained backbones

This repository does **not** bundle any model weights. Two backbones are required and are not included:

**LLaVA / LLM backbone.** `--version` is passed straight to Hugging Face's `from_pretrained`, so it accepts either a local directory or a public Hugging Face Hub repo id, e.g.:
```bash
--version liuhaotian/llava-v1.5-7b
```
No code change is needed to use the Hub — `transformers` downloads and caches it automatically.

**SAM ViT-H checkpoint.** `build_sam_vit_h()` (vendored, unmodified Meta SAM code) only loads a local `.pth` file, so `model/bia_fsvlm.py` adds a small resolver (`_resolve_sam_checkpoint`) that accepts:
- a local path (default), e.g. `./checkpoints/sam_vit_h_4b8939.pth` — download it from
  [Meta's official link](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth), or
- `hf://<repo_id>/<filename>` — downloaded and cached via `huggingface_hub.hf_hub_download` the first time it's used, e.g.:
  ```bash
  --vision_pretrained hf://<your-mirror-repo>/sam_vit_h_4b8939.pth
  ```
  (fill in a Hub repo that hosts a copy of the original Meta checkpoint; requires `pip install huggingface_hub`, already listed in `requirements.txt`).

## Training data preparation

1. FarmSeg-VL image-text-mask dataset: [Zenodo](https://zenodo.org/records/15860191)

Organize it as follows:
```
dataset/
├── train/
│   ├── img/
│   ├── lbl/
│   └── json/
├── val/
│   ├── img/
│   ├── lbl/
│   └── json/
└── test/
    ├── img/
    ├── lbl/
    └── json/
```

## Training

```bash
chmod +x train.sh
GPUS=1 bash train.sh
```
or call `train.py` directly; every hyperparameter in `train.sh` is overridable via an environment variable (see the comments at the top of the script). Defaults match the paper's Implementation Details: LLaVA-v1.5-7B + CLIP ViT-L/14 + frozen SAM ViT-H, bf16, 512×512 input, 10 epochs × 1,000 steps, LoRA (rank 8, α=16, dropout 0.05, applied to `q_proj`/`v_proj`), DeepSpeed ZeRO-2 with per-GPU batch size 1 and 5 gradient-accumulation steps.

### Merge LoRA weights into a Hugging Face checkpoint

```bash
cd ./runs/bia_fsvlm_full/iter_train && python zero_to_fp32.py . ../pytorch_model.bin
cd -
python merge_lora_weights_and_save_hf_model.py \
  --version liuhaotian/llava-v1.5-7b \
  --weight ./runs/bia_fsvlm_full/pytorch_model.bin \
  --save_path ./BiA-FSVLM_model
```
Pass the same `--bidir_num_queries` / `--bidir_num_heads` / `--bidir_dropout` / LoRA arguments used during training if you changed them from the defaults, or the merged state dict's keys won't line up.

## Inference / evaluation

```bash
python test.py \
  --version liuhaotian/llava-v1.5-7b \
  --ckpt_dir ./runs/bia_fsvlm_full/iter_train \
  --base_dir ./dataset/ \
  --vision_pretrained ./checkpoints/sam_vit_h_4b8939.pth
```
`--ckpt_dir` accepts a DeepSpeed checkpoint directory (it will locate the latest `mp_rank_00_model_states.pt` automatically) or a direct path to that file. Predicted masks, overlays, and a metrics CSV (Accuracy, Accuracy_Class, mIoU, fwIoU, Dice, Recall) are written under `--vis_save_path` / `--metrics_csv`.

## Repository structure

```
model/
  bia_fsvlm.py           # VisualFeatureRefiner + PromptRefiner + BiAlign + FSVLMForCausalLM
  llava/                 # vendored LLaVA backbone (unmodified)
  segment_anything/      # vendored SAM (unmodified)
utils/
  dataset.py              # HybridDataset / ValDataset / collate_fn
  orgin_dataset.py         # base Dataset class + FarmSeg-VL loader
  metrics.py               # Evaluator (Acc, mIoU, fwIoU, Dice, Recall)
  ...
train.py, train.sh        # training entry point
test.py                   # inference / evaluation entry point
merge_lora_weights_and_save_hf_model.py
```

This repository intentionally ships only the final model and the scripts needed to train and evaluate it — the module-level and BiAlign-internal ablation variants reported in the paper's tables were produced with separate, unpublished experiment scripts built on the same `model/bia_fsvlm.py` architecture.

## Citation

The paper is currently under anonymous review; a full citation (with the DOI/arXiv link) will be added here once it is public. If you use this code before then, please cite it as:

```
@misc{bia-fsvlm,
  title  = {BiA-FSVLM: Gain-Guided Bidirectional Alignment Enhanced Vision-Language Model for Remote Sensing Farmland Segmentation},
  note   = {Under anonymous review},
  year   = {2026}
}
```

## License

Released under the [MIT License](LICENSE).

## Acknowledgement

This work is built upon [LLaVA](https://github.com/haotian-liu/LLaVA), [SAM](https://github.com/facebookresearch/segment-anything), and [FSVLM](https://github.com/WithoutOcean/FSVLM-A-Vision-Language-Model-for-Remote-Sensing-Farmland-Segmentation), and evaluated on the [FarmSeg-VL](https://zenodo.org/records/15860191) dataset.
