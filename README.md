# IF-Self-DPO: Influence-Guided Pairing for Self-Supervised Diffusion DPO

Rafid Ahmed, Wenrui Bao, Zixin Lin. University of Central Florida.

Self-DPO trains a diffusion model to prefer a training image (the winner) over a loser image that it draws at random. IF-Self-DPO instead picks the loser from a DataInf influence ranking of the training images:

- **IF-Least**: the image at rank j is paired with the image at rank N+1−j.
- **IF-Second**: the image at rank j is paired with the image at rank j+1.

Everything else is unchanged from Self-DPO. The same ranking can also select a subset of the training data: the top 50% or top 30% of samples.

```
Pick-a-Pic v2 ──► SFT (SD1.5 only) ──► influence ranking ──► IF-Self-DPO training ──► generation + scoring
                                        (DataInf, target =       (least / second,          (Pick-a-Pic test,
                                         validation_unique)       optional top-k subset)     PartiPrompts, HPDv2)
```

## Contents

| Path | What it does |
|---|---|
| `compute_influence.py` | DataInf influence ranking in four stages: `manifest`, `prepare`, `score` and `merge` |
| `influence/datainf.py` | Per-sample LoRA gradients and the DataInf estimator (SD1.5 and SDXL) |
| `influence/parquet_data.py` | Reads the Pick-a-Pic parquet shards in place, without copying the dataset |
| `influence/pairs.py` | Training pair loader: the `least`, `second` and `random` rules, and top-k subsets (`keep`) |
| `train.py` | The official Self-DPO training script, extended with `--influence_run_dir`, `--pair_rule` and `--influence_keep` |
| `utils/` | Scorers from the official repository: PickScore, Aesthetics, CLIP and HPS |
| `prompts/` | Evaluation prompts: `pickapic_test`, `parti`, `hpdv2` (and `pickapic_val`, the influence target prompts) |
| `requirements.txt` | Python dependencies, with the versions used for all results |
| `scripts/download_pickapic.sh` | Downloads Pick-a-Pic v2 |
| `scripts/prefetch_models.py` | Downloads the pretrained models and scorer weights |
| `scripts/prepare_prompts.py` | Rebuilds `prompts/` from the original sources (optional, already included) |
| `scripts/run_influence.sh` | Influence ranking end to end, then `expand_influence.py` |
| `scripts/expand_influence.py` | Expands the ranking from 237,530 distinct rows back to all 851,293 training rows |
| `scripts/train.sh` | Trains SFT, Self-DPO or IF-Self-DPO, for SD1.5 or SDXL, with the settings below |
| `scripts/eval.sh` | Generates images (`generate.py`) and scores them (`score.py`) on the three prompt sets |
| `scripts/unet_to_fp16.py` | Saves a UNet in fp16 to save disk space (optional) |

## 1. Installation

Python 3.10, CUDA 12.1 and Linux with NVIDIA GPUs. All results were produced on H100 80GB GPUs.

```bash
conda create -n ifselfdpo python=3.10 -y && conda activate ifselfdpo
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 2. Data and pretrained models

Nothing large is included. The scripts below download it into this folder by default. Set `PROJ=/path` to put data, models and outputs elsewhere.

```bash
bash scripts/download_pickapic.sh     # Pick-a-Pic v2 -> data/pickapic_v2/data
python scripts/prefetch_models.py     # models -> Hugging Face cache; HPS / ImageReward weights -> assets/
```

**Pick-a-Pic v2**
- The original `yuvalkirstain/pickapic_v2` was removed from Hugging Face. The script downloads the full mirror `liuhuohuo2/pick-a-pic-v2`, which has the same files.
- We use all 645 training shards, plus `validation_unique` (the influence target set) and `test_unique` (evaluation).
- Pairs with a tie are dropped. This leaves 851,293 training pairs, and we use the preferred image and caption of each.

**Evaluation prompts**
- Already in `prompts/`. `scripts/prepare_prompts.py` rebuilds them from Pick-a-Pic, `nateraw/parti-prompts` and `zhwang/HPDv2`.

**Pretrained models** (downloaded by `prefetch_models.py`)

| Role | Model |
|---|---|
| Base models | `stable-diffusion-v1-5/stable-diffusion-v1-5` (the official copy of the removed `runwayml/stable-diffusion-v1-5`); `stabilityai/stable-diffusion-xl-base-1.0` |
| SDXL VAE | `madebyollin/sdxl-vae-fp16-fix` |
| DPO baselines | `mhdang/dpo-sd1.5-text2image-v1`; `mhdang/dpo-sdxl-text2image-v1` |
| Scorers | `yuvalkirstain/PickScore_v1`; `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`; LAION aesthetic predictor (in `utils/aesthetics_model/`); HPSv2 (`xswu/HPSv2`); ImageReward (`THUDM/ImageReward`) |

**Trained checkpoints and influence rankings** are not included because of their size: about 3.4 GB per SD1.5 UNet and 10 GB per SDXL UNet. They are available from the authors on request. Otherwise, the commands below reproduce them.

## 3. Training and influence ranking (main experiments, SD1.5)

```bash
METHOD=sft     bash scripts/train.sh                 # SFT model; the SD1.5 ranking is computed at this UNet
METHOD=selfdpo bash scripts/train.sh                 # Self-DPO baseline (random losers)
MODEL=sd15     bash scripts/run_influence.sh         # influence ranking -> influence/sd15_851k/influence.parquet
METHOD=if RULE=least  bash scripts/train.sh          # IF-Least  -> outputs/if_img_least
METHOD=if RULE=second bash scripts/train.sh          # IF-Second -> outputs/if_img_second
METHOD=if RULE=least  KEEP=0.5 bash scripts/train.sh # top-50% subset -> outputs/if_top50_least
METHOD=if RULE=second KEEP=0.3 bash scripts/train.sh # top-30% subset -> outputs/if_top30_second
```

**SDXL.** The ranking is computed at the base UNet, since there is no SDXL SFT model.

```bash
MODEL=sdxl bash scripts/run_influence.sh             # -> influence/sdxl_851k
SDXL=1 METHOD=if RULE=random bash scripts/train.sh   # Self-DPO baseline -> outputs/sdxl_selfdpo
SDXL=1 METHOD=if RULE=least  bash scripts/train.sh   # -> outputs/sdxl_if_least
SDXL=1 METHOD=if RULE=second bash scripts/train.sh   # -> outputs/sdxl_if_second
```

- `train.sh` uses every visible GPU and adjusts gradient accumulation so the total batch stays fixed.
- It saves a checkpoint every 500 steps, and re-running the same command resumes from the latest one.
- `run_influence.sh` runs one scoring process per GPU and skips work that is already done.

## 4. Evaluation

```bash
NAME=base UNET=base                           bash scripts/eval.sh
NAME=dpo  UNET=mhdang/dpo-sd1.5-text2image-v1 bash scripts/eval.sh
for m in sft selfdpo if_img_least if_img_second if_top50_least if_top30_second; do NAME=$m bash scripts/eval.sh; done
NAME=if_top50_least_s1500 UNET=outputs/if_top50_least/checkpoint-1500 bash scripts/eval.sh   # intermediate step
SDXL=1 NAME=sdxl_if_least bash scripts/eval.sh
```

`eval.sh` generates one image per prompt for Pick-a-Pic test, PartiPrompts and HPDv2, then scores each image with five metrics: PickScore, Aesthetics, CLIP, HPSv2 and ImageReward.

**Computing the reported numbers.** The average score is the mean over prompts, scaled × 100 (Aesthetics × 10). The win rate against the base model counts ties as half:

```python
import pandas as pd
a = pd.read_csv("eval_scores/pickapic_test/if_img_second.csv").set_index("id")
b = pd.read_csv("eval_scores/pickapic_test/base.csv").set_index("id").loc[a.index]
for m, s in [("pickscore", 100), ("aes", 10), ("clip", 100), ("hps", 100), ("imagereward", 100)]:
    win = 100 * ((a[m] > b[m]).mean() + 0.5 * (a[m] == b[m]).mean())
    print(f"{m:12s} avg {s * a[m].mean():6.2f}   win rate vs base {win:5.1f}")
```

## 5. Inference

Generate an image from a single prompt with a trained model:

```python
import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel

unet = UNet2DConditionModel.from_pretrained("outputs/if_img_second", subfolder="unet", torch_dtype=torch.float16)
pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", unet=unet,
                                               torch_dtype=torch.float16, safety_checker=None).to("cuda")
image = pipe("a red fox in the snow, oil painting", num_inference_steps=50, guidance_scale=7.5,
             generator=torch.Generator("cuda").manual_seed(0)).images[0]
image.save("fox.png")
```

- A checkpoint directory such as `outputs/if_img_second/checkpoint-1500` also works as the UNet path.
- For a whole prompt file, use `python scripts/generate.py --unet <path> --name <name> --prompts prompts/parti.jsonl`. Add `--sdxl` for SDXL.

## 6. Final configuration and seeds

| | SD1.5 | SDXL |
|---|---|---|
| Initialization | base model; frozen base model as reference | same |
| Trained parameters | full UNet; VAE and text encoders frozen | same |
| Loss | 0.5 · Self-DPO loss + 0.5 · denoising loss on the winner, β = 5000 | same |
| Optimizer | AdamW (β = 0.9 / 0.999, weight decay 0.01), grad-norm clip 1.0 | Adafactor (weight decay 0.01, clip 1.0) |
| Schedule | 2000 steps, lr 1e-6, constant after 500 linear warm-up steps | same |
| Batch | 2048 pairs (8 per GPU × GPUs × accumulation), fp16 mixed precision | 96 pairs (3 per GPU), 1024 px, fp16-fix VAE |
| Prompt dropout | 20% of prompts replaced by the empty prompt | same |
| Influence | rank-4 LoRA on all attention projections; 6 timesteps (25, 225, 425, 525, 725, 925) with noise shared by all samples; curvature from 5,000 training samples; target = 429 `validation_unique` pairs; computed at the SFT UNet | same, at the base UNet |
| Evaluation | 1 image per prompt, 50 steps, CFG 7.5, 512 px, safety checker off | CFG 5.0, 1024 px |

**Seeds**

| What | Seed |
|---|---|
| Influence (shared noise, LoRA initialization, curvature sample) | `--seed 0` |
| Pair order | `--pair_seed 0` |
| Evaluation | prompt `i` uses seed `i` for every model |
| Training | not fixed in our runs; `SEED=<int> bash scripts/train.sh` sets one |

GPU kernels are not deterministic, so retrained models will differ slightly from ours.

## 7. Expected outputs

**Outputs**

| Path | Contents |
|---|---|
| `influence/<model>/influence.parquet` | Ranking of the 237,530 distinct training rows: shard and row, caption, score, rank (1 = most beneficial) |
| `influence/<model>_851k/influence.parquet` | The same ranking expanded to all 851,293 rows; this is what `train.sh` reads |
| `influence/<model>/influence_summary.json` | Ranking summary. For SD1.5: 237,530 ranked rows, 0 unscored, 87.1% positive scores |
| `outputs/<run>/` | `checkpoint-<step>/` every 500 steps, TensorBoard logs in `logs/`, and the final diffusers pipeline (`model_index.json`, `unet/`, …) |
| `eval_images/<set>/<name>/<id>.png` | Generated images |
| `eval_scores/<set>/<name>.csv` | One row per prompt: `id`, `prompt`, `category`, `pickscore`, `aes`, `clip`, `hps`, `imagereward` |
