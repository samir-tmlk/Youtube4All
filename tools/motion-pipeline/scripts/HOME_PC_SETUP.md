# Home PC Setup — Full ASL Citizen (~2,700 Signs) Local Pack Extraction

This guide sets up the resumable HTTP-Range **ASL Citizen** extractor on a **Windows 11 PC**
(e.g., Intel i5-12600K + 32 GB DDR5 + AMD Radeon RX 7800 XT 16 GB VRAM).

> **License reminder:** Microsoft Research ASL Citizen is **Non-Commercial Research & Educational
> Use Only**. All generated clips stay inside the gitignored `datasets/` folder and must **never**
> be committed to the public GitHub repository.

---

## Step 0 — Clone or Pull the Repository on Your PC

```bash
git clone https://github.com/samir-tmlk/Youtube4All.git
cd Youtube4All
```
*(If already cloned: `git pull origin main`.)*

---

## Option A — Native Windows 11 PowerShell on RX 7800 XT GPU (ROCm + WiLoR 3D Hands, Recommended)

No WSL2 required. Uses AMD's official native Windows 11 PyTorch ROCm wheels (`gfx1101`) with **WiLoR-mini 3D MANO hands** + MediaPipe Pose.
Requires Windows 11 with a recent **AMD Software: Adrenalin Edition** driver (tested with 26.11.2).

```powershell
# Quick 20-sign GPU smoke test
powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_rx7800xt.ps1 -Limit 20

# Full ~2,450-sign build (100% resumable if interrupted — Ctrl-C safe!)
powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_rx7800xt.ps1

# Faster full build at 640px width with 3 GPU workers (~7.5 GB VRAM)
powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_rx7800xt.ps1 -MaxWidth 640 -Workers 3
```

When finished, you will get `datasets/asl-citizen-local.zip` (~50–70 MB).

---

## Option A2 — WSL2 Ubuntu + ROCm + WiLoR 3D Hands (Alternative)

Estimated time for all **~2,450 new signs** (+ 291 PopSign = **~2,740 total ASL signs**): **~20–35 min**.

### 1. One-time Windows 11 + WSL2 ROCm prerequisites
1. On **Windows 11**, install the latest **AMD Software: Adrenalin Edition** driver (with WSL2 support).
2. Open PowerShell as Administrator and ensure Ubuntu WSL2 is installed:
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
3. Inside **Ubuntu (WSL2)**, install the AMD ROCm WSL runtime (per AMD's official ROCm-on-WSL guide):
   ```bash
   sudo apt update && sudo apt install -y python3-pip git curl libgl1 libglib2.0-0
   wget https://repo.radeon.com/amdgpu-install/6.2.4/ubuntu/noble/amdgpu-install_6.2.4.60204-1_all.deb
   sudo apt install -y ./amdgpu-install_6.2.4.60204-1_all.deb
   sudo amdgpu-install --usecase=wsl,rocm --no-dkms -y
   ```
   *(On Ubuntu 22.04 `jammy`, replace `noble` with `jammy` in the URL.)*

### 2. Run a quick 20-sign GPU smoke test, then the full ~2,700-sign build
Inside WSL2 Ubuntu, from the repo root (`cd ~/Youtube4All`):

```bash
# Quick 20-sign smoke test (~20 seconds once weights are cached)
LIMIT=20 bash tools/motion-pipeline/scripts/setup_and_run_wsl_rx7800xt.sh

# Full ~2,450-sign build (100% resumable if interrupted — Ctrl-C safe!)
bash tools/motion-pipeline/scripts/setup_and_run_wsl_rx7800xt.sh
```

When finished, you will get a compact archive at `datasets/asl-citizen-local.tar.gz` (~50–70 MB).

---

## Option B — Zero-Setup Native Windows 11 PowerShell (i5-12600K CPU, 8 Workers)

If you prefer not to configure WSL2/ROCm, run full-resolution MediaPipe Holistic directly on your
i5-12600K (**~50 min – 1h30** for all ~2,450 signs; 100% resumable):

```powershell
# Quick 20-sign test
powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_cpu.ps1 -Limit 20 -Workers 8

# Full ~2,450-sign build (native resolution, 3 retries per sign)
powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_cpu.ps1 -Workers 8
```

*(Tip: pass `-MaxWidth 640` if you want it done in ~50 min instead of ~1h30.)*

When finished, you will get `datasets/asl-citizen-local.zip` (~50–70 MB).

---

## Step 3 — Use the ~2,700-Sign Pack on Your Mac (or Windows PC)

1. Copy `asl-citizen-local.tar.gz` (or `.zip`) to your Mac and unpack it into `datasets/packs/`:
   ```bash
   mkdir -p ~/Development/Youtube4All/datasets/packs
   tar -xzf asl-citizen-local.tar.gz -C ~/Development/Youtube4All/datasets/packs/
   ```
2. Restart the Translator API (`EXTRA_PACKS_ROOT` automatically loads `datasets/packs/`):
   ```bash
   uvicorn app.main:app --app-dir services/translator-api --host 127.0.0.1 --port 8787
   ```
   You will see:
   `Loaded pack 'asl-citizen-local' (ASL) with ~2740 signs from .../datasets/packs`
3. Select **`asl-citizen-local`** in the Chrome extension Side Panel (or launch uvicorn with `DEFAULT_PACK_ID=asl-citizen-local`).
