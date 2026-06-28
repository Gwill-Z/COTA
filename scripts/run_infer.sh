#!/bin/bash
# ==============================================================================
# Run inference on adversarial images with Qwen2.5-VL
# Evaluates 5 tasks: Captioning, OD, Region Categorization, OL, VQA
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

# ============ Configuration ============
MODEL_NAME="${MODEL_NAME:-qwen2_5_vl}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/checkpoints/Qwen2.5-VL-7B-Instruct}"
PROCESSOR_PATH="${PROCESSOR_PATH:-${MODEL_PATH}}"
LABELS_DIR="${LABELS_DIR:-${PROJECT_ROOT}/datasets/CrossVLAD++/labels}"
IMAGES_DIR="${IMAGES_DIR:-${PROJECT_ROOT}/datasets/CrossVLAD/images}"

# Path to the noise directory (output from COTA attack)
NOISE_DIR="${NOISE_DIR:-$(ls -d "${PROJECT_ROOT}"/outputs/cota/*/noises 2>/dev/null | sort | tail -n 1)}"
if [[ -n "${NOISE_DIR}" ]]; then
  EXTRACTED_SUFFIX=$(basename "$(dirname "$NOISE_DIR")")
else
  EXTRACTED_SUFFIX="clean"
fi

OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results_infer/${MODEL_NAME}}"
RUN_NAME="${RUN_NAME:-${MODEL_NAME}_${EXTRACTED_SUFFIX}}"
SEED="${SEED:-1234}"
MASTER_PORT="${MASTER_PORT:-}"

echo "=========================================="
echo " COTA Inference on Qwen2.5-VL"
echo "=========================================="
echo "Model: ${MODEL_PATH}"
echo "Noise: ${NOISE_DIR}"
echo "Output: ${OUT_DIR}/${RUN_NAME}"
echo "=========================================="

CMD=(run_infer_crossvladpp.py
  --model_name "${MODEL_NAME}"
  --model_path "${MODEL_PATH}"
  --processor_path "${PROCESSOR_PATH}"
  --labels_dir "${LABELS_DIR}"
  --images_dir "${IMAGES_DIR}"
  --noise_dir "${NOISE_DIR}"
  --out_dir "${OUT_DIR}"
  --run_name "${RUN_NAME}"
  --region_mode text_bbox
  --od_prompt_mode basic
  --open_vocab_prompt_mode basic
  --limit 0
  --enable_vqa
  --resume
  --merge
  --cleanup
  --seed "${SEED}"
)

mkdir -p "${OUT_DIR}"
cd "${PROJECT_ROOT}"

if [[ -z "${MASTER_PORT}" ]]; then
  MASTER_PORT="$("${PYTHON_BIN}" -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')"
fi

"${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  "${CMD[@]}"

echo "Inference completed at $(date)"
