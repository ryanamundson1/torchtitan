#!/usr/bin/env bash
# ==============================================================================
# Direct RunPod SSH One-Shot Launcher (Alternative to SkyPilot)
# ==============================================================================
# Usage inside a RunPod PyTorch 2.4+ Pod (1x H100 80GB or 1x A100 80GB):
#   CHECKPOINT_DIR=/workspace/checkpoints/step-25050 ./scripts/run_runpod_direct.sh
# ==============================================================================
set -euo pipefail

CONFIG="${CONFIG:-eleos_small_runpod}"
TOTAL_STEPS="${TOTAL_STEPS:-40000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/workspace/checkpoints/step-25050}"
OUTPUT_FOLDER="${OUTPUT_FOLDER:-/workspace/outputs/checkpoint}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pip install -q -r requirements.txt

EXTRA_ARGS=()
if compgen -G "${OUTPUT_FOLDER}/step-*" > /dev/null; then
  echo "[Eleos] Found existing checkpoints in ${OUTPUT_FOLDER}; auto-resuming latest step..."
elif [ -d "${CHECKPOINT_DIR}" ]; then
  echo "[Eleos] Seeding one-shot 4B-token run from ${CHECKPOINT_DIR}..."
  EXTRA_ARGS=(
    --checkpoint.initial_load_path "${CHECKPOINT_DIR}"
    --checkpoint.no_initial_load_model_only
    --checkpoint.exclude_from_loading dataloader
  )
else
  echo "[Eleos] ERROR: Checkpoint directory ${CHECKPOINT_DIR} not found!" >&2
  exit 1
fi

torchrun --nproc_per_node=1 -m torchtitan.train \
  --module eleos \
  --config "${CONFIG}" \
  --training.steps "${TOTAL_STEPS}" \
  --checkpoint.enable \
  --checkpoint.folder "${OUTPUT_FOLDER}" \
  --checkpoint.interval 500 \
  --checkpoint.keep_latest_k 3 \
  --metrics.enable_tensorboard \
  "${EXTRA_ARGS[@]}" "$@"
