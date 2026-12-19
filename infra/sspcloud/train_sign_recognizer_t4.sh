#!/usr/bin/env bash
# End-to-end PopSign/GISLR VRM 1.0 Sign Recognizer training & ONNX export on SSPCloud NVIDIA T4
# (also compatible with WSL2 ROCm / local CUDA GPUs).
#
# Usage:
#   bash infra/sspcloud/train_sign_recognizer_t4.sh
#   MAX_PER_SIGN=40 EPOCHS=25 bash infra/sspcloud/train_sign_recognizer_t4.sh  # fast prototype
#
# All cached tensors and trained weights remain under gitignored `datasets/`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PIPELINE_DIR="${REPO_ROOT}/tools/motion-pipeline"

DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/datasets/gislr}"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/datasets/gislr_fk_cache}"
MODEL_DIR="${MODEL_DIR:-${REPO_ROOT}/datasets/models}"

MAX_PER_SIGN="${MAX_PER_SIGN:-}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WORKERS="${WORKERS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
SEED="${SEED:-42}"

if [ ! -f "${DATASET_ROOT}/train.csv" ]; then
  echo "[Youtube4All] ERROR: GISLR dataset not found at ${DATASET_ROOT}/train.csv" >&2
  echo "Download PopSign ASL v1.0 / GISLR (CC-BY-4.0) into ${DATASET_ROOT} first." >&2
  exit 1
fi

echo "[Youtube4All] Syncing motion-pipeline + ML training extras..."
uv sync --directory "${PIPELINE_DIR}" --extra popsign
uv pip install --python "${PIPELINE_DIR}/.venv/bin/python" \
  numpy torch onnx onnxruntime

echo "[Youtube4All] Step 1/2: Building VRM 1.0 FK tensor cache -> ${CACHE_DIR}"
PREP_ARGS=(
  --dataset-root "${DATASET_ROOT}"
  --output-dir "${CACHE_DIR}"
  --workers "${WORKERS}"
)
if [ -n "${MAX_PER_SIGN}" ]; then
  PREP_ARGS+=(--max-per-sign "${MAX_PER_SIGN}")
fi

"${PIPELINE_DIR}/.venv/bin/python" -m motion_pipeline.recognition.prepare_gislr_fk "${PREP_ARGS[@]}"

echo "[Youtube4All] Step 2/2: Training SignSkeletonTransformer (${EPOCHS} epochs, batch=${BATCH_SIZE})..."
"${PIPELINE_DIR}/.venv/bin/python" -m motion_pipeline.recognition.train \
  --cache-dir "${CACHE_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --seed "${SEED}" \
  --device auto

echo "[Youtube4All] Exported ONNX model and metrics:"
ls -lh "${MODEL_DIR}/sign_recognizer_vrm.onnx" "${MODEL_DIR}/sign_recognizer_labels.json"
