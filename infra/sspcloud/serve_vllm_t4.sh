#!/usr/bin/env bash
# Launch vLLM with llguidance structured outputs tuned for SSPCloud NVIDIA T4 (16 GB VRAM, sm_75).
# IMPORTANT: NVIDIA T4 (Turing) does NOT support bfloat16 or FP8 natively.
# Always use --dtype half (FP16) with 4-bit AWQ/GPTQ quantized weights.

set -euo pipefail

MODEL_ID="${VLLM_MODEL:-Qwen/Qwen3-8B-AWQ}"
PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.88}"

echo "[Youtube4All] Starting vLLM on NVIDIA T4: model=${MODEL_ID} port=${PORT}"

exec vllm serve "${MODEL_ID}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --dtype half \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --structured-outputs-config.backend llguidance \
  --served-model-name youtube4all-t4
