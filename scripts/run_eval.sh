#!/bin/bash
# ==============================================================================
# Evaluate COTA attack results
# Computes CTSR-3/4/5 cross-task success rates
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

# ============ Configuration ============
# Path to merged inference result JSON
RESULT_PATH="${RESULT_PATH:-$(ls -t "${PROJECT_ROOT}"/results_infer/qwen2_5_vl/*.json 2>/dev/null | head -n 1)}"
EVAL_PROFILE="${EVAL_PROFILE:-vlm5}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results_eval}"

echo "=========================================="
echo " COTA Evaluation"
echo "=========================================="
echo "Results: ${RESULT_PATH}"
echo "Profile: ${EVAL_PROFILE}"
echo "=========================================="

mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" evaluate/evaluate_from_results.py \
  --result_path "${RESULT_PATH}" \
  --eval_profile "${EVAL_PROFILE}" \
  --out_dir "${OUT_DIR}"

echo "Evaluation completed. Check ${OUT_DIR} for reports."
