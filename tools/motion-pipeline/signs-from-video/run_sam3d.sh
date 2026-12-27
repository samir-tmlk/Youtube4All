#!/usr/bin/env bash
# Youtube4All: read signs from video on an SSPCloud GPU, body with SAM 3D Body and hands with WiLoR.
# Run it again to resume.
# Clone this repository on the GPU machine first: the script uses the files next to it.
#   TAKES=5 bash run_sam3d.sh               up to five signers for each sign of the pack (SIGNS=ours, the default)
#   SIGNS=test FIRST=list.json bash ...     only the recordings of list.json
#   SIGNS=all bash run_sam3d.sh             one recording of every ASL Citizen sign
#   SIGNS=all TAKES=3 bash run_sam3d.sh     up to three recordings of every sign (TAKES=99: everything)
# On Google Colab: SAVE=/content/drive/MyDrive/sam3d keeps the zips and the progress on Google Drive.
# WORKERS=3 runs three readers per graphics card (for cards with 40 GB). BATCH is how many frames each reads at once.
# RESTART=1 stops a run that is still going and continues it with these settings.
# Several services at once: add SHARD=0/2 in one and SHARD=1/2 in the other.
set -euo pipefail
export SIGNS="${SIGNS:-ours}"
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT="${ROOT:-$HOME/work/sam3d}"
COMMIT=b5c765a0d89d789985e186d396315e7590887b94
# A public copy of facebook/sam-3d-body-dinov3, shared under Meta's SAM License. The checksums are the
# ones Meta publishes for its own files, so a changed copy is refused before anything loads it.
MODEL=https://huggingface.co/jetjodh/sam-3d-body-dinov3/resolve/1f026b2cc9076fd460243dae553cff9b0dcd199d
mkdir -p "$ROOT"

# Without this check, an unconnected Drive is just a normal folder that disappears with the machine.
case "${SAVE:-}" in /content/drive/*)
  python3 -c "import os, sys; sys.exit(not os.path.ismount('/content/drive'))" || {
    echo "STOPPED: Google Drive is not connected, so nothing would be saved."
    echo "Run this first: from google.colab import drive; drive.mount('/content/drive')"; exit 1; }
  mkdir -p "$SAVE" && echo ok > "$SAVE/drive-check.txt"
  echo "Google Drive is connected." ;;
esac

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || {
  echo "No graphics card here. Start a vscode-pytorch-gpu service with 1 GPU."; exit 1; }

if [ ! -f "$ROOT/.installed" ]; then
  FREE=$(df -Pk "$ROOT" | awk 'NR==2 {print int($4 / 1048576)}')
  if [ "$FREE" -lt "${MIN_FREE_GB:-35}" ]; then
    echo "Only $FREE GB free here. Start a service with a persistent volume of 50 GB or more."; exit 1; fi
  echo "Installing..."
  [ -d "$ROOT/code" ] || git clone -q https://github.com/facebookresearch/sam-3d-body.git "$ROOT/code"
  git -C "$ROOT/code" checkout -q "$COMMIT"
  # Own environment with fixed versions: the newest PyTorch dropped a function this model needs.
  command -v uv >/dev/null || python3 -m pip install -q uv
  uv venv -q --allow-existing --python 3.12 "$ROOT/env"
  uv pip install -q --python "$ROOT/env/bin/python" \
    braceexpand==0.1.7 einops==0.8.2 ftfy==6.3.1 numpy==2.5.5 omegaconf==2.4.0 opencv-python-headless==5.1.0.95 pytorch-lightning==2.6.6 regex==2026.12.19 remotezip==0.12.6 roma==1.8.1 termcolor==3.4.0 timm==1.0.32 torch==2.8.0 torchmetrics==1.9.0 torchvision==0.23.0 yacs==0.1.8
  "$ROOT/env/bin/python" -c "import torch; assert torch.cuda.is_available(), 'PyTorch does not see the graphics card'"
  touch "$ROOT/.installed"
fi

if [ ! -f "$ROOT/.installed-hands" ]; then
  echo "Installing the hand model..."
  [ -d "$ROOT/wilor" ] || git clone -q https://github.com/warmshao/WiLoR-mini.git "$ROOT/wilor"
  git -C "$ROOT/wilor" checkout -q ebec42f94c389070cdd7dda6fd1bf0b4a659c960
  uv venv -q --allow-existing --python 3.12 "$ROOT/env-hands"
  uv pip install -q --python "$ROOT/env-hands/bin/python" torch==2.8.0 torchvision==0.23.0 numpy==1.26.4 \
    setuptools==84.2.1 wheel==0.48.0 pip==26.3.1 scipy==1.16.3 scikit-image==0.24.0 pandas==3.0.6 \
    matplotlib==3.11.2 requests==2.34.2 pyyaml==6.0.5 psutil==7.2.2 py-cpuinfo==9.0.0 seaborn==0.13.2 \
    tqdm==4.70.2 six==1.17.0 dill==0.4.1 einops==0.8.2 timm==1.0.32 huggingface-hub==2.8.0 opencv-python-headless==4.10.0.84
  # Without their own dependency lists, which ask for an OpenCV that needs a screen.
  uv pip install -q --python "$ROOT/env-hands/bin/python" --no-deps smplx==0.1.28 roma==1.5.2 \
    ultralytics==8.1.34 thop==0.1.1.post2209072238
  uv pip install -q --python "$ROOT/env-hands/bin/python" --no-deps --no-build-isolation \
    "chumpy @ git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da"
  touch "$ROOT/.installed-hands"
fi

if [ ! -d "$ROOT/dinov3" ]; then  # The model's image backbone (code only)
  rm -rf "$ROOT/dinov3.part"
  git clone -q https://github.com/facebookresearch/dinov3.git "$ROOT/dinov3.part"
  git -C "$ROOT/dinov3.part" checkout -q 6876159a11b4df116f30f667f8c9888617df0751
  mv "$ROOT/dinov3.part" "$ROOT/dinov3"
fi

fetch() {  # file, sha256
  local file="$ROOT/model/$1"
  [ -f "$file" ] && return
  mkdir -p "$(dirname "$file")"
  echo "Downloading $1..."
  curl -fsSL --retry 3 -C - -o "$file.part" "$MODEL/$1"
  echo "$2  $file.part" | sha256sum -c --quiet - || { rm -f "$file.part"; echo "$1 is not Meta's file: stopped."; exit 1; }
  mv "$file.part" "$file"
}
fetch LICENSE b3a5a0e2d973ab80e6610ccf1cffc40756050d0ace3cd4fec879b3ec290b2e9b
fetch model_config.yaml 1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d
fetch assets/mhr_model.pt 352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc
fetch model.ckpt b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf

fetch_hands() {  # file, sha256 (the same files as in the authors' own release)
  local file="$ROOT/wilor/wilor_mini/pretrained_models/$1"
  [ -f "$file" ] && return
  mkdir -p "$(dirname "$file")"
  echo "Downloading $1..."
  curl -fsSL --retry 3 -C - -o "$file.part" "$WILOR/$1"
  echo "$2  $file.part" | sha256sum -c --quiet - || { rm -f "$file.part"; echo "$1 is not the authors' file: stopped."; exit 1; }
  mv "$file.part" "$file"
}
WILOR=https://huggingface.co/warmshao/WiLoR-mini/resolve/b00adea9a6843bbb4c9042109c5eb29ab2a59dea/pretrained_models
fetch_hands MANO_RIGHT.pkl 45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767
fetch_hands mano_mean_params.npz efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988
fetch_hands detector.pt 5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033
fetch_hands wilor_final.ckpt 3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2

# The signs of the pack, and recordings to put first if FIRST names a JSON file {"SIGN~GLOSS~SIGNER": "video file"}.
python3 - "${PACK:-$HERE/../../../packs/asl-starter}/manifest.json" "$ROOT/takes.json" "${FIRST:-}" <<'TAKES'
import json, sys
pack = [s["sign_id"] for s in json.load(open(sys.argv[1]))["signs"]]
json.dump({"test": json.load(open(sys.argv[3])) if sys.argv[3] else {}, "pack": pack}, open(sys.argv[2], "w"))
TAKES
cp "$HERE/body.py" "$ROOT/run.py"
cp "$HERE/wilor_worker.py" "$ROOT/wilor_worker.py"

if [ -n "${RESTART:-}" ]; then
  for pid in $(cat "$ROOT/jobs" 2>/dev/null); do kill "$pid" 2>/dev/null || true; done
  for ((i = 0; i < 20; i++)); do pgrep -f "$ROOT/(run|wilor_worker).py" >/dev/null || break; sleep 1; done
fi
for pid in $(cat "$ROOT/jobs" 2>/dev/null); do
  if kill -0 "$pid" 2>/dev/null; then echo "Already running. See it with: tail -f $ROOT/log-*.txt"; exit 1; fi
done
export PYTHONPATH="$ROOT/code" MOMENTUM_ENABLED=0 PYTHONWARNINGS=ignore MPLBACKEND=Agg
# WORKERS processes per graphics card. With SHARD=1/2 and 3 readers, this service takes shards 1, 3 and 5 of 6.
CARDS=$(nvidia-smi --list-gpus | wc -l)
READERS=$((CARDS * ${WORKERS:-1}))
# Without a limit every process starts one thread per core, and they slow each other down.
THREADS=$(( $(nproc) / (2 * READERS) )); [ "$THREADS" -ge 1 ] || THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
IFS=/ read -r PART PARTS <<< "${SHARD:-0/1}"
rm -f "$ROOT"/log-*.txt; : > "$ROOT/jobs"
for ((n = 0; n < READERS; n++)); do
  CUDA_VISIBLE_DEVICES=$((n % CARDS)) SHARD="$((PART + PARTS * n))/$((PARTS * READERS))" \
    nohup "$ROOT/env/bin/python" "$ROOT/run.py" "$ROOT" > "$ROOT/log-$n.txt" 2>&1 &
  echo $! >> "$ROOT/jobs"
done
echo "Running $READERS reader(s) on $((CARDS)) card(s). See progress again with: tail -f $ROOT/log-*.txt"
[ -n "${SAVE:-}" ] && echo "Keep this tab open. Finished videos are saved in $SAVE" || echo "You can close this tab."
sleep 1
tail -q -n +1 -f "$ROOT"/log-*.txt &
VIEW=$!
wait $(cat "$ROOT/jobs") || true
sleep 1
kill "$VIEW"
echo "All readers have stopped."
