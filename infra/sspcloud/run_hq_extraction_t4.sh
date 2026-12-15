#!/usr/bin/env bash
# Batch HQ pose extraction -> VRM 1.0 retargeting -> biomechanical QC on SSPCloud NVIDIA T4.
#
# Expected inputs:
#   - Pre-extracted SMPLer-X + WiLoR + MediaPipe Face JSON files in ${INPUT_DIR}/*.json
#     (each file named <SIGN_ID>.json)
#   - Output pack directory ${OUTPUT_PACK_DIR}
#
# IMPORTANT: If processing non-commercial datasets (WLASL, ASL Citizen), ALWAYS set
# OUTPUT_PACK_DIR inside a gitignored `datasets/` folder (e.g. datasets/wlasl-pack).

set -euo pipefail

INPUT_DIR="${1:-datasets/raw_smplerx_json}"
OUTPUT_PACK_DIR="${2:-datasets/asl-hq-pack}"
PACK_ID="${3:-asl-hq-local}"
LICENSE_ID="${4:-Non-Commercial-Research-Only}"

if [ ! -d "${INPUT_DIR}" ]; then
  echo "Input directory not found: ${INPUT_DIR}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_PACK_DIR}/clips"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="${SCRIPT_DIR}/../../tools/motion-pipeline"

echo "[Youtube4All] Retargeting SMPLer-X + WiLoR exports from ${INPUT_DIR} -> ${OUTPUT_PACK_DIR}"

count=0
for json_file in "${INPUT_DIR}"/*.json; do
  [ -e "${json_file}" ] || continue
  sign_id="$(basename "${json_file}" .json | tr '[:lower:]- ' '[:upper:]__')"
  uv run --directory "${PIPELINE_DIR}" youtube4all-extract \
    --mode smplerx-wilor \
    --input "${json_file}" \
    --output "${OUTPUT_PACK_DIR}/clips/${sign_id}.signclip.json" \
    --sign-id "${sign_id}" \
    --language ASL \
    --license "${LICENSE_ID}"
  count=$((count + 1))
done

echo "[Youtube4All] Rebuilding validated manifest (${count} clips)..."
uv run --directory "${PIPELINE_DIR}" youtube4all-build-pack \
  --pack-dir "${OUTPUT_PACK_DIR}" \
  --pack-id "${PACK_ID}" \
  --language ASL \
  --display-name "ASL HQ Local Pack (${PACK_ID})" \
  --license "${LICENSE_ID}"
