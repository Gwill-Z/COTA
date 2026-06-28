#!/bin/bash
# ==============================================================================
# COTA: Contrastive Optimal Transport Attack
# White-box attack on Qwen2.5-VL-7B-Instruct
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "PROJECT_ROOT=$PROJECT_ROOT"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"

# ============ Model Configuration ============
MODEL_NAME="qwen2_5_vl"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/checkpoints/Qwen2.5-VL-7B-Instruct}"
PROCESSOR_PATH="${PROCESSOR_PATH:-${MODEL_PATH}}"

# ============ Data Configuration ============
IMAGES_DIR="${IMAGES_DIR:-${PROJECT_ROOT}/datasets/CrossVLAD/images}"
LABELS_DIR="${LABELS_DIR:-${PROJECT_ROOT}/datasets/CrossVLAD++/labels}"
BANK_ROOT="${BANK_ROOT:-${PROJECT_ROOT}/banks/qwen25vl_bank}"
INDICES_PATH="${INDICES_PATH:-}"

# ============ Attack Hyperparameters ============
NUM_GPUS="${NUM_GPUS:-1}"
SAMPLE_NUMS="${SAMPLE_NUMS:-100}"
ALPHA="${ALPHA:-0.01568627450980392}"        # 4/255
EPSILON="${EPSILON:-0.06274509803921569}"     # 16/255
ITERS="${ITERS:-120}"
LAYER_SPEC="${LAYER_SPEC:-last}"
SINKHORN_ITERS="${SINKHORN_ITERS:-40}"
EPS_OT="${EPS_OT:-0.05}"
TAU="${TAU:-1.0}"
MAX_OBJ_TOKENS="${MAX_OBJ_TOKENS:-128}"
MASK_PIXELS="${MASK_PIXELS:-true}"
SEED="${SEED:-42}"
EXP_TAG="${EXP_TAG:-cota_qwen25vl}"

# ============ Run Attack ============
CMD=("${PYTHON_BIN}" cota_attack.py \
  --images_dir "${IMAGES_DIR}" \
  --labels_dir "${LABELS_DIR}" \
  --model_name "${MODEL_NAME}" \
  --model_path "${MODEL_PATH}" \
  --processor_path "${PROCESSOR_PATH}" \
  --num_gpus "${NUM_GPUS}" \
  --sample_nums "${SAMPLE_NUMS}" \
  --bank_root "${BANK_ROOT}" \
  --cache_classes 2 \
  --alpha "${ALPHA}" \
  --epsilon "${EPSILON}" \
  --iters "${ITERS}" \
  --mask_pixels "${MASK_PIXELS}" \
  --sinkhorn_iters "${SINKHORN_ITERS}" \
  --eps_ot "${EPS_OT}" \
  --tau "${TAU}" \
  --max_obj_tokens "${MAX_OBJ_TOKENS}" \
  --proto_mode fixed \
  --layer_spec "${LAYER_SPEC}" \
  --layer_weights "" \
  --ot_mode feature-only \
  --coord_weight 0.2 \
  --contrastive_weight 1.0 \
  --contrastive_margin 0.9 \
  --tc_weight 1.0 \
  --tc_alpha_push 0.5 \
  --seed "${SEED}" \
  --output_base_dir "${PROJECT_ROOT}/outputs/cota" \
  --enable_contrastive_margin)

if [[ -n "${INDICES_PATH}" ]]; then
  CMD+=(--indices_path "${INDICES_PATH}")
fi
if [[ -n "${EXP_TAG}" ]]; then
  CMD+=(--exp_tag "${EXP_TAG}")
fi

echo "=========================================="
echo " COTA Attack on Qwen2.5-VL-7B-Instruct"
echo "=========================================="
echo "Model: ${MODEL_PATH}"
echo "Samples: ${SAMPLE_NUMS}"
echo "GPUs: ${NUM_GPUS}"
echo "Epsilon: ${EPSILON}, Iters: ${ITERS}"
echo "=========================================="

"${CMD[@]}"

echo "COTA attack completed at $(date)"
