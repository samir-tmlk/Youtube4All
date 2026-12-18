#!/usr/bin/env bash
# Setup and run full ASL Citizen (~2,700 signs) extraction on AMD Radeon RX 7800 XT
# via Windows 11 WSL2 (Ubuntu 22.04/24.04) + ROCm + WiLoR-mini 3D hands + MediaPipe Pose.
#
# Usage (from repository root inside WSL2 Ubuntu):
#   bash tools/motion-pipeline/scripts/setup_and_run_wsl_rx7800xt.sh
#   LIMIT=50 bash tools/motion-pipeline/scripts/setup_and_run_wsl_rx7800xt.sh   # quick 50-sign pilot
#   HAND_BACKEND=mediapipe WORKERS=8 bash tools/motion-pipeline/scripts/setup_and_run_wsl_rx7800xt.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VENV_DIR="${REPO_ROOT}/datasets/.venv-rocm"
OUT_PACK="${REPO_ROOT}/datasets/packs/asl-citizen-local"
CACHE_DIR="${REPO_ROOT}/datasets/asl-citizen"
MODEL_PATH="${REPO_ROOT}/datasets/models/holistic_landmarker.task"
STARTER_PACK="${REPO_ROOT}/packs/asl-starter"

HAND_BACKEND="${HAND_BACKEND:-wilor}"
MAX_WIDTH="${MAX_WIDTH:-0}"
CANDIDATES="${CANDIDATES:-3}"
WORKERS="${WORKERS:-2}"
LIMIT="${LIMIT:-}"
ROCM_INDEX_URL="${ROCM_INDEX_URL:-https://download.pytorch.org/whl/rocm6.2}"

echo "================================================================"
echo " Youtube4All — ASL Citizen Extraction Setup (RX 7800 XT / ROCm)"
echo " Repo: ${REPO_ROOT}"
echo " Backend: ${HAND_BACKEND} | MaxWidth: ${MAX_WIDTH} | Workers: ${WORKERS}"
echo "================================================================"

# 1. Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/5] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

# 2. Create isolated Python 3.12 capture venv inside gitignored datasets/
if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[2/5] Creating Python 3.12 venv at ${VENV_DIR}..."
  uv venv "${VENV_DIR}" --python 3.12
else
  echo "[2/5] Reusing existing venv at ${VENV_DIR}."
fi

PY="${VENV_DIR}/bin/python"

echo "[3/5] Installing motion-pipeline, MediaPipe, OpenCV, RemoteZip..."
uv pip install --python "${PY}" \
  -e "${REPO_ROOT}/packages/sign-dsl/python" \
  -e "${REPO_ROOT}/tools/motion-pipeline" \
  "mediapipe>=0.10.18,<0.11" \
  "opencv-python-headless>=4.10" \
  "remotezip>=0.12"

if [[ "${HAND_BACKEND}" == "wilor" ]]; then
  echo "[3b/5] Installing PyTorch ROCm (${ROCM_INDEX_URL}) + WiLoR-mini..."
  uv pip install --python "${PY}" \
    --index-url "${ROCM_INDEX_URL}" \
    torch torchvision
  uv pip install --python "${PY}" "git+https://github.com/warmshao/WiLoR-mini"

  echo "[4/5] Verifying RX 7800 XT ROCm GPU visibility..."
  export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.0}"
  "${PY}" - <<'PY'
import torch
print("PyTorch:", torch.__version__, "| ROCm/CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit(
        "ERROR: GPU not visible to PyTorch ROCm inside WSL2.\n"
        "Verify AMD Adrenalin WSL driver is installed on Windows 11 and ROCm WSL runtime is installed in Ubuntu,\n"
        "or rerun with HAND_BACKEND=mediapipe WORKERS=8 for fast i5-12600K CPU extraction."
    )
print("Detected GPU:", torch.cuda.get_device_name(0))
PY
else
  echo "[4/5] Skipping ROCm/WiLoR install (HAND_BACKEND=${HAND_BACKEND})."
fi

echo "[5/5] Launching resumable HTTP-Range ASL Citizen extraction..."
ARGS=(
  -m motion_pipeline.importers.fetch_asl_citizen
  --accept-noncommercial-license
  --output-pack "${OUT_PACK}"
  --cache-dir "${CACHE_DIR}"
  --model "${MODEL_PATH}"
  --merge-starter "${STARTER_PACK}"
  --candidates-per-sign "${CANDIDATES}"
  --workers "${WORKERS}"
  --max-width "${MAX_WIDTH}"
  --hand-backend "${HAND_BACKEND}"
)
if [[ -n "${LIMIT}" ]]; then
  ARGS+=(--limit "${LIMIT}")
fi

GLOG_minloglevel=2 "${PY}" "${ARGS[@]}"

ARCHIVE="${REPO_ROOT}/datasets/asl-citizen-local.tar.gz"
echo "[Done] Archiving pack to ${ARCHIVE} for easy transfer to macOS..."
tar -czf "${ARCHIVE}" -C "${REPO_ROOT}/datasets/packs" "asl-citizen-local"
ls -lh "${ARCHIVE}"
echo "All done! Extract ${ARCHIVE} into <MacRepo>/datasets/packs/ to use it locally."
