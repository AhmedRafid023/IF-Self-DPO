#!/bin/bash
# Train one model with train.py. Settings are those of our runs (and of the Self-DPO paper):
# 2000 steps, lr 1e-6 with 500 warmup steps, beta 5000, fp16 mixed precision, from the base model.
# SD1.5: 512 px, total batch 2048. SDXL: 1024 px with the fp16-fix VAE, total batch 96.
#
#   METHOD=sft                    bash scripts/train.sh   # SD1.5 SFT (the SD1.5 ranking is scored at it)
#   METHOD=selfdpo                bash scripts/train.sh   # SD1.5 Self-DPO baseline (random in-batch losers)
#   METHOD=if RULE=least          bash scripts/train.sh   # SD1.5 IF-Least
#   METHOD=if RULE=second         bash scripts/train.sh   # SD1.5 IF-Second
#   METHOD=if RULE=least KEEP=0.5 bash scripts/train.sh   # IF-Least on the top 50% of the ranking (or 0.3, positive)
#   SDXL=1 METHOD=if RULE=random  bash scripts/train.sh   # SDXL Self-DPO baseline (random losers, same loader)
#   SDXL=1 METHOD=if RULE=least   bash scripts/train.sh   # SDXL IF-Least (RULE=second for IF-Second)
#
# Uses every visible GPU; gradient accumulation keeps the total batch fixed. A checkpoint is saved
# every CKPT steps (checkpoint-N/unet can be evaluated directly) and re-running resumes from the
# latest one. Output: $PROJ/outputs/$RUN (final pipeline when finished).
# SEED=<int> fixes the training seed (our reported runs did not set one); the pair order uses --pair_seed 0.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PROJ=${PROJ:-$ROOT}

METHOD=${METHOD:?set METHOD=sft, selfdpo or if}
SDXL=${SDXL:-0}
RULE=${RULE:-least}
KEEP=${KEEP:-}
DATA=${DATA:-$PROJ/data/pickapic_v2}
STEPS=${STEPS:-2000}; LR=${LR:-1e-6}; WARMUP=$(( STEPS / 4 )); CKPT=${CKPT:-500}

if [[ $SDXL == 1 ]]; then
  MODEL=stabilityai/stable-diffusion-xl-base-1.0
  TOTAL_BS=${TOTAL_BS:-96}; LBS=${LBS:-3}
  INFLUENCE=${INFLUENCE:-$PROJ/influence/sdxl_851k}
  PREFIX=sdxl_
  EXTRA=(--sdxl --pretrained_vae_model_name_or_path madebyollin/sdxl-vae-fp16-fix)   # Adafactor + checkpointing
else
  MODEL=stable-diffusion-v1-5/stable-diffusion-v1-5
  TOTAL_BS=${TOTAL_BS:-2048}; LBS=${LBS:-8}
  INFLUENCE=${INFLUENCE:-$PROJ/influence/sd15_851k}
  PREFIX=
  EXTRA=()
fi

case $METHOD in
  sft)     RUN=${RUN:-${PREFIX}sft}; EXTRA+=(--sft) ;;
  selfdpo) RUN=${RUN:-${PREFIX}selfdpo}; EXTRA+=(--downgrade random) ;;
  if)
    [[ -f $INFLUENCE/influence.parquet ]] || { echo "No ranking at $INFLUENCE (scripts/run_influence.sh)" >&2; exit 1; }
    if [[ -n $KEEP ]]; then
      case $KEEP in positive) tag=pos ;; *) tag=top$(python3 -c "print(round(100 * $KEEP))") ;; esac
    else tag=img; fi
    if [[ $RULE == random ]]; then default_run=${PREFIX}selfdpo; else default_run=${PREFIX}if_${tag}_$RULE; fi
    RUN=${RUN:-$default_run}
    EXTRA+=(--influence_run_dir "$INFLUENCE" --pair_rule "$RULE" --pref_level image)
    [[ -n $KEEP ]] && EXTRA+=(--influence_keep "$KEEP")
    ;;
  *) echo "METHOD must be sft, selfdpo or if" >&2; exit 1 ;;
esac

NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
ACCUM=$(( TOTAL_BS / (LBS * NGPU) ))
(( ACCUM * LBS * NGPU == TOTAL_BS )) || { echo "TOTAL_BS=$TOTAL_BS is not divisible by LBS*NGPU=$((LBS * NGPU))" >&2; exit 1; }
# The influence loader reads images in process 0 only; its pair order depends on the worker count, so keep 6.
if [[ $METHOD == if ]]; then NW=6; else NW=${NW:-4}; fi
GPU_MEM=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits)
(( GPU_MEM < 60000 )) && [[ $SDXL != 1 ]] && EXTRA+=(--gradient_checkpointing)   # same result, less memory

OUT=$PROJ/outputs/$RUN
mkdir -p "$OUT"
[[ -f $OUT/model_index.json ]] && { echo "$RUN already finished"; exit 0; }
echo "$RUN: $METHOD rule=$RULE keep=${KEEP:-all} steps=$STEPS total_bs=$TOTAL_BS = $LBS x $NGPU GPU x $ACCUM accum"

cd "$ROOT"
accelerate launch --num_processes "$NGPU" $( (( NGPU > 1 )) && echo --multi_gpu) --mixed_precision fp16 \
  train.py \
  --pretrained_model_name_or_path="$MODEL" \
  --dataset_name="$DATA" \
  --cache_dir="$PROJ/data/hf_datasets_cache" \
  --train_batch_size="$LBS" \
  --gradient_accumulation_steps="$ACCUM" \
  --dataloader_num_workers="$NW" \
  --max_train_steps="$STEPS" \
  --lr_scheduler=constant_with_warmup --lr_warmup_steps="$WARMUP" \
  --learning_rate="$LR" \
  --beta_dpo 5000 \
  --checkpointing_steps "$CKPT" \
  --resume_from_checkpoint latest --hard_skip_resume \
  --report_to tensorboard \
  --output_dir="$OUT" \
  "${EXTRA[@]}" ${SEED:+--seed "$SEED"}
