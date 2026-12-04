#!/usr/bin/env bash
# Fine-tune, predict on the validation split and score. Everything read or written is on the shared volume.
# Run it again with the same RUN_NAME to continue: finished steps are not repeated.
set -euo pipefail

shared=${SHARED:-/mnt/shared}
run=${RUN_NAME:?set RUN_NAME}
workers=${NUM_WORKERS:?set NUM_WORKERS}
model=${MODEL_ID:-google/gemma-4-E2B-it}
predictions="$shared/outputs/hf__${run}__val.jsonl"
cd "$(dirname "$0")"

# TRAIN_ARGS and PREDICT_ARGS add options, such as --per-class 0, or --load-in-4bit (give it to both)
python finetune_ray.py train --model-id "$model" --num-workers "$workers" --run-name "$run" \
  --crops-dir "$shared/data/crops" --storage-path "$shared/ray" --adapter "$shared/adapters/$run" \
  ${TRAIN_ARGS:-}
python finetune_ray.py predict --num-workers "$workers" --adapter "$shared/adapters/$run" \
  --crops-dir "$shared/data/crops" --out "$predictions" ${PREDICT_ARGS:-}
python score.py "$predictions"
