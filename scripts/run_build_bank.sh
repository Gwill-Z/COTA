#!/bin/bash
# ==============================================================================
# Build Prototype Bank for COTA
# Extracts per-layer vision-encoder token prototypes from COCO images.
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"

# ============ Configuration ============
MODEL_NAME="${MODEL_NAME:-qwen2_5_vl}"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/checkpoints/Qwen2.5-VL-7B-Instruct}"
PROCESSOR_PATH="${PROCESSOR_PATH:-${MODEL_PATH}}"
IMAGES_DIR="${IMAGES_DIR:-${PROJECT_ROOT}/datasets/CrossVLAD/images}"
LABELS_DIR="${LABELS_DIR:-${PROJECT_ROOT}/datasets/CrossVLAD++/labels}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/banks/qwen25vl_bank}"
DEVICE="${DEVICE:-cuda:0}"
MAX_PER_CAT="${MAX_PER_CAT:-10}"

echo "=========================================="
echo " Building Prototype Bank for COTA"
echo "=========================================="
echo "Model: ${MODEL_PATH}"
echo "Output: ${OUT_ROOT}"
echo "=========================================="

"${PYTHON_BIN}" build_coco_florence2_offline_bank.py \
  --model_name "${MODEL_NAME}" \
  --model_path "${MODEL_PATH}" \
  --processor_path "${PROCESSOR_PATH}" \
  --images_dir "${IMAGES_DIR}" \
  --labels_dir "${LABELS_DIR}" \
  --out_root "${OUT_ROOT}" \
  --device "${DEVICE}" \
  --max_per_cat "${MAX_PER_CAT}"

echo "Bank built successfully at ${OUT_ROOT}"
