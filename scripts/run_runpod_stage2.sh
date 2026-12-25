#!/usr/bin/env bash
# ==============================================================================
# Stage-2 Grounded World & Physical Commonsense RunPod Launcher (Zero-Upload Ready)
# ==============================================================================
# Boosts HellaSwag & PIQA (while preserving ARC, MMLU, WinoGrande & Moral Alignment)
# via +8,000 steps (+2.10B tokens -> ~6.9B cumulative tokens) on `eleos_grounded_stage2_mix`
# (32% FineWeb + 20% DCLM-Edu + 15% Wikipedia + 13% FineWeb-Edu>=2.5 + 20% Stage-1 replay).
#
# Supports 3 automatic startup modes (no 5 GB home Wi-Fi upload required!):
#   1. Auto-Resume: If `/workspace/outputs/checkpoint_stage2/step-*` exists, resumes it.
#   2. Local DCP  : If `/workspace/checkpoints/step-40000/.metadata` exists, resumes 40001 -> 48000.
#   3. HF Hub Pull: Otherwise downloads `amundson-labs/Eleos-Small-v1` (792 MB safetensors)
#                   directly from HuggingFace Hub in ~3s and runs 8,000 Stage-2 steps (1 -> 8000)!
#
# Recommended GPU on RunPod (~$50 credit budget):
#   1x H100 80GB SXM or PCIe (~$2.49-$2.99/hr) -> unlocks native SM90 `torch._grouped_mm`
#   across all 22 MoE layers (~11-13 hours total = ~$30-$38).
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# Load HF_ACCESS_TOKEN / HF_TOKEN from .env if present (prevents HF Hub streaming rate limits
# and authenticates private repo pulls if needed)
if [ -f "${REPO_ROOT}/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi
if [ -n "${HF_ACCESS_TOKEN:-}" ] && [ -z "${HF_TOKEN:-}" ]; then
  export HF_TOKEN="${HF_ACCESS_TOKEN}"
fi

CONFIG="${CONFIG:-eleos_small_runpod_stage2}"
STAGE2_STEPS="${STAGE2_STEPS:-8000}"
DCP_CHECKPOINT_DIR="${CHECKPOINT_DIR:-/workspace/checkpoints/step-40000}"
HF_REPO_ID="${HF_REPO_ID:-amundson-labs/Eleos-Small-v1}"
HF_LOCAL_DIR="${HF_LOCAL_DIR:-/workspace/hf/Eleos-Small-v1}"
OUTPUT_FOLDER="${OUTPUT_FOLDER:-/workspace/outputs/checkpoint_stage2}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
export HF_HUB_DISABLE_XET=1

echo "[Eleos Stage-2] Verifying Python environment & pinned dependencies..."
# Determine the exact python binary used by torchrun so packages land in the right site-packages
TORCHRUN_BIN="$(command -v torchrun)"
TORCHRUN_PY="$(head -n 1 "${TORCHRUN_BIN}" | sed 's/^#!//;s/ .*//')"
if [ ! -x "${TORCHRUN_PY}" ]; then
  TORCHRUN_PY="$(command -v python3)"
fi
echo "[Eleos Stage-2] Using Python interpreter: ${TORCHRUN_PY}"

"${TORCHRUN_PY}" -m pip install -q "tokenizers>=0.20.0,<0.24.0"
"${TORCHRUN_PY}" -m pip install -q -r requirements.txt

# Install Python 3.13 -> <=3.12 pathlib._local pickle compatibility shim globally just in case
"${TORCHRUN_PY}" -c '
import site, pathlib
shim = "import pathlib, sys, types; m = sys.modules.setdefault(\"pathlib._local\", types.ModuleType(\"pathlib._local\")); [setattr(m, k, getattr(pathlib, k)) for k in dir(pathlib)]; setattr(pathlib, \"_local\", m)\n"
for d in site.getsitepackages():
    p = pathlib.Path(d)
    if p.is_dir():
        (p / "py313_pathlib_compat.pth").write_text(shim)
'

"${TORCHRUN_PY}" -c '
import torch, tokenizers, datasets
assert hasattr(tokenizers.Tokenizer, "token_to_id"), f"Incompatible tokenizers {tokenizers.__version__}"
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
print(f"[Eleos Stage-2] Preflight OK | PyTorch {torch.__version__} | GPU: {gpu} (SM{cap[0]}{cap[1]}) | tokenizers {tokenizers.__version__} | datasets {datasets.__version__}")
'

EXTRA_ARGS=()
if compgen -G "${OUTPUT_FOLDER}/step-*" > /dev/null; then
  LATEST_EXISTING="$(ls -1d "${OUTPUT_FOLDER}"/step-* | sort -V | tail -n 1)"
  LATEST_NUM="${LATEST_EXISTING##*step-}"
  echo "[Eleos Stage-2] Found existing Stage-2 checkpoint (${LATEST_EXISTING}); auto-resuming..."
  if [ "${LATEST_NUM}" -ge 40000 ]; then
    TOTAL_STEPS="$((40000 + STAGE2_STEPS))"
    STAGE_START=40000
  else
    TOTAL_STEPS="${STAGE2_STEPS}"
    STAGE_START=0
  fi
  EXTRA_ARGS=(
    --training.steps "${TOTAL_STEPS}"
    --lr_scheduler.stage_start_step "${STAGE_START}"
  )
elif [ -f "${DCP_CHECKPOINT_DIR}/.metadata" ]; then
  TOTAL_STEPS="$((40000 + STAGE2_STEPS))"
  echo "[Eleos Stage-2] Seeding from local DCP checkpoint ${DCP_CHECKPOINT_DIR} (steps 40001 -> ${TOTAL_STEPS})..."
  EXTRA_ARGS=(
    --training.steps "${TOTAL_STEPS}"
    --lr_scheduler.stage_start_step 40000
    --checkpoint.initial_load_path "${DCP_CHECKPOINT_DIR}"
    --checkpoint.no_initial_load_model_only
    --checkpoint.exclude_from_loading dataloader
  )
else
  if [ ! -f "${HF_LOCAL_DIR}/model.safetensors" ]; then
    echo "[Eleos Stage-2] Pulling ${HF_REPO_ID} from HuggingFace Hub into ${HF_LOCAL_DIR} ..."
    mkdir -p "${HF_LOCAL_DIR}"
    "${TORCHRUN_PY}" -c "
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${HF_REPO_ID}',
    local_dir='${HF_LOCAL_DIR}',
    token=os.environ.get('HF_TOKEN') or None,
)
print('[Eleos Stage-2] Downloaded ${HF_REPO_ID} successfully!')
"
  fi
  echo "[Eleos Stage-2] Seeding Stage-2 weights from ${HF_LOCAL_DIR}/model.safetensors (steps 1 -> ${STAGE2_STEPS})..."
  EXTRA_ARGS=(
    --training.steps "${STAGE2_STEPS}"
    --lr_scheduler.stage_start_step 0
    --checkpoint.initial_load_path "${HF_LOCAL_DIR}"
    --checkpoint.initial_load_in_hf
    --checkpoint.initial_load_model_only
  )
fi

torchrun --nproc_per_node=1 -m torchtitan.train \
  --module eleos \
  --config "${CONFIG}" \
  --checkpoint.enable \
  --checkpoint.folder "${OUTPUT_FOLDER}" \
  --checkpoint.interval 500 \
  --checkpoint.keep_latest_k 3 \
  --metrics.enable_tensorboard \
  "${EXTRA_ARGS[@]}" "$@"
