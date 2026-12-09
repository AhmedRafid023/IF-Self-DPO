#!/bin/bash
# Generate one image per prompt and score it with PickScore, Aesthetics, CLIP (ViT-H-14), HPSv2 and
# ImageReward. Seed = prompt id for every model; 50 steps; CFG 7.5 (SD1.5) or 5.0 (SDXL).
#
#   NAME=base         UNET=base                            bash scripts/eval.sh
#   NAME=dpo          UNET=mhdang/dpo-sd1.5-text2image-v1  bash scripts/eval.sh
#   NAME=if_img_least UNET=outputs/if_img_least            bash scripts/eval.sh
#   NAME=if_img_least_s1000 UNET=outputs/if_img_least/checkpoint-1000 bash scripts/eval.sh
#   SDXL=1 NAME=sdxl_if_least UNET=outputs/sdxl_if_least   bash scripts/eval.sh
#
# UNET is 'base', a Hugging Face repo id, or a directory holding unet/.
# Output: $PROJ/eval_images/<set>/<NAME>/*.png and $PROJ/eval_scores/<set>/<NAME>.csv
# Both steps skip finished work, so re-running resumes.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PROJ=${PROJ:-$ROOT}
cd "$ROOT"

NAME=${NAME:?set NAME}
UNET=${UNET:-$PROJ/outputs/$NAME}
[[ $UNET == base || $UNET == /* || ! -d $PROJ/$UNET ]] || UNET=$PROJ/$UNET
DATASETS=${DATASETS:-pickapic_test parti hpdv2}
GEN_ARGS=()
[[ ${SDXL:-0} == 1 ]] && GEN_ARGS+=(--sdxl)

for ds in $DATASETS; do
  python scripts/generate.py --unet "$UNET" --name "$NAME" --prompts "prompts/$ds.jsonl" ${GEN_ARGS[@]+"${GEN_ARGS[@]}"}
  python scripts/score.py --prompts "prompts/$ds.jsonl" --names "$NAME"
done
