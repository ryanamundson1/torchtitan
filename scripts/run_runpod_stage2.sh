#!/usr/bin/env bash
# ==============================================================================
# Stage-2 Grounded World & Physical Commonsense RunPod Launcher
# ==============================================================================
# Boosts HellaSwag & PIQA (while preserving ARC, MMLU, WinoGrande & Moral Alignment)
# by continuing from `step-40000` -> `step-48000` (+2.10B tokens -> ~6.9B total)
# on `eleos_grounded_stage2_mix` (32% FineWeb + 20% DCLM-Edu + 15% Wikipedia +
# 13% FineWeb-Edu>=2.5 + 20% Stage-1 STEM/Moral replay).
#
# Tip: Select a 1x H100 80GB pod (~$2.49-$2.99/hr) on RunPod so SM90 unlocks
# native `torch._grouped_mm` across all 22 MoE layers (~11-13h total, ~$30-$38,
# fitting comfortably inside a $50 RunPod credit budget!).
#
# Usage inside RunPod Pod:
#   CHECKPOINT_DIR=/workspace/checkpoints/step-40000 ./scripts/run_runpod_stage2.sh
# ==============================================================================
set -euo pipefail

CONFIG="${CONFIG:-eleos_small_runpod_stage2}"
TOTAL_STEPS="${TOTAL_STEPS:-48000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/workspace/checkpoints/step-40000}"
OUTPUT_FOLDER="${OUTPUT_FOLDER:-/workspace/outputs/checkpoint_stage2}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pip install -q "tokenizers>=0.20.0,<0.24.0"
pip install -q -r requirements.txt

EXTRA_ARGS=()
if compgen -G "${OUTPUT_FOLDER}/step-*" > /dev/null; then
  echo "[Eleos Stage-2] Found existing Stage-2 checkpoints in ${OUTPUT_FOLDER}; auto-resuming latest step..."
elif [ -d "${CHECKPOINT_DIR}" ]; then
  echo "[Eleos Stage-2] Seeding grounded world & commonsense phase from ${CHECKPOINT_DIR} -> step ${TOTAL_STEPS}..."
  EXTRA_ARGS=(
    --checkpoint.initial_load_path "${CHECKPOINT_DIR}"
    --checkpoint.no_initial_load_model_only
    --checkpoint.exclude_from_loading dataloader
  )
else
  echo "[Eleos Stage-2] ERROR: Checkpoint directory ${CHECKPOINT_DIR} not found!" >&2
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
