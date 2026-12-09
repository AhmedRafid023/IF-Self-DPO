#!/bin/bash
# Influence ranking for IF-Self-DPO: manifest -> prepare -> score -> merge -> expand.
#
#   MODEL=sd15 bash scripts/run_influence.sh   # SD1.5, scored at the SFT UNet (train it first)
#   MODEL=sdxl bash scripts/run_influence.sh   # SDXL, scored at the base UNet
#
# The score stage runs one process per visible GPU, each on its share of the 645 shards.
# Every stage is resumable: re-running skips finished stages and finished shards.
# Result: $PROJ/influence/<model>_851k/influence.parquet, the ranking that train.sh reads.
#
# Our runs (H100 80GB): SD1.5 about 13 h on 2 GPUs; SDXL about 26 h on 4 GPUs.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PROJ=${PROJ:-$ROOT}
cd "$ROOT"

MODEL=${MODEL:-sd15}
DATA=${DATA:-$PROJ/data/pickapic_v2/data}
RUN=${RUN:-$PROJ/influence/$MODEL}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
NW=${NW:-4}   # JPEG decoding threads per score process

if [[ $MODEL == sdxl ]]; then
  # 1024 px, fp16-fix VAE, both text encoders, as train.py --sdxl. 2 images per batch with their 6
  # timesteps in one UNet pass fits an 80 GB GPU; on smaller GPUs add --gradient_checkpointing.
  # No memory setting changes the scores.
  PREPARE_ARGS=(--pretrained_model_name_or_path stabilityai/stable-diffusion-xl-base-1.0
                --sdxl --vae madebyollin/sdxl-vae-fp16-fix --tf32)
  MEMORY_ARGS=(--batch_size 2 --unet_chunk 6)
elif [[ $MODEL == sd15 ]]; then
  UNET_INIT=${UNET_INIT:-$PROJ/outputs/sft}   # scored at the SFT UNet with a fresh LoRA on top
  [[ -d $UNET_INIT/unet ]] || { echo "No SFT model at $UNET_INIT (METHOD=sft bash scripts/train.sh)" >&2; exit 1; }
  PREPARE_ARGS=(--pretrained_model_name_or_path stable-diffusion-v1-5/stable-diffusion-v1-5 --unet_init "$UNET_INIT")
  MEMORY_ARGS=(--batch_size 4)
else
  echo "MODEL must be sd15 or sdxl" >&2; exit 1
fi

mkdir -p "$RUN"
[[ -f $RUN/manifest.parquet ]] || python compute_influence.py manifest --data_dir "$DATA" --run_dir "$RUN"
[[ -f $RUN/state.pt ]] || python compute_influence.py prepare --run_dir "$RUN" "${PREPARE_ARGS[@]}" "${MEMORY_ARGS[@]}"

pids=()
for (( i = 0; i < NGPU; i++ )); do
  CUDA_VISIBLE_DEVICES=$i python compute_influence.py score --run_dir "$RUN" --task_id "$i" --num_tasks "$NGPU" \
    --num_workers "$NW" "${MEMORY_ARGS[@]}" > "$RUN/score_$i.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

python compute_influence.py merge --run_dir "$RUN"
# Put the duplicate (caption, image) rows back: 237,530 scored rows -> all 851,293 training rows
[[ -f ${RUN}_851k/influence.parquet ]] || python scripts/expand_influence.py "$RUN" "${RUN}_851k"
echo "Ranking: ${RUN}_851k/influence.parquet"
