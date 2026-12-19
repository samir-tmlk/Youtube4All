<#
.SYNOPSIS
  Native Windows 11 ASL Citizen (~2,700 signs) extraction script on AMD Radeon RX 7800 XT (gfx1101)
  using AMD's official native Windows ROCm PyTorch wheels + WiLoR-mini 3D hands + MediaPipe Pose.
  No WSL2 required. Streams only 1-3 short videos per sign via HTTP Range and writes the local
  non-commercial pack into gitignored datasets/packs/asl-citizen-local/.

.EXAMPLE
  # Quick 20-sign GPU smoke test
  powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_rx7800xt.ps1 -Limit 20

  # Full ~2,450-sign build (100% resumable if interrupted — Ctrl-C safe)
  powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_rx7800xt.ps1

  # Faster full build at 640px width with 3 GPU workers (~7.5 GB VRAM)
  powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_rx7800xt.ps1 -MaxWidth 640 -Workers 3
#>

param(
    [int]$Workers = 2,
    [int]$CandidatesPerSign = 3,
    [int]$MaxWidth = 0,
    [int]$Limit = 0,
    [string]$RocmIndexUrl = "https://stable.repo.amd.com/rocm/whl-next/",
    [string]$TorchSpec = "torch[device-gfx1101]==2.15.0+rocm10.2.0",
    [string]$TorchVisionSpec = "torchvision[device-gfx1101]==0.29.2+rocm10.2.0",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "../../..")).Path
$VenvDir = Join-Path $RepoRoot "datasets/.venv-win-rocm"
$OutPack = Join-Path $RepoRoot "datasets/packs/asl-citizen-local"
$CacheDir = Join-Path $RepoRoot "datasets/asl-citizen"
$ModelPath = Join-Path $RepoRoot "datasets/models/holistic_landmarker.task"
$StarterPack = Join-Path $RepoRoot "packs/asl-starter"

Write-Host "========================================================================"
Write-Host " Youtube4All — ASL Citizen Extraction (Windows 11 Native RX 7800 XT GPU)"
Write-Host " Repo: $RepoRoot"
Write-Host " Backend: wilor (ROCm) | Workers: $Workers | MaxWidth: $MaxWidth (0=native)"
Write-Host "========================================================================"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

if (-not (Test-Path $VenvDir)) {
    Write-Host "[2/5] Creating Python 3.12 venv at $VenvDir..."
    uv venv $VenvDir --python 3.12
} else {
    Write-Host "[2/5] Reusing existing ROCm venv at $VenvDir."
}

$Py = Join-Path $VenvDir "Scripts/python.exe"

if (-not $SkipInstall) {
    $HasRocmTorch = $false
    try {
        $CheckOut = & $Py -c "import torch; print(getattr(torch.version, 'hip', '') or '')" 2>$null
        if ($CheckOut -and $CheckOut.Trim().Length -gt 0) { $HasRocmTorch = $true }
    } catch {
        $HasRocmTorch = $false
    }

    if (-not $HasRocmTorch) {
        Write-Host "[3/5] Installing native Windows PyTorch ROCm ($TorchSpec)..."
        uv pip install --python $Py `
            --extra-index-url $RocmIndexUrl `
            --index-strategy unsafe-best-match `
            $TorchSpec `
            $TorchVisionSpec
    } else {
        Write-Host "[3/5] Native Windows PyTorch ROCm already installed."
    }

    $TorchPin = (& $Py -c "import torch; print('torch==' + torch.__version__)").Trim()
    $TvPin = (& $Py -c "import torchvision; print('torchvision==' + torchvision.__version__)").Trim()

    Write-Host "[3b/5] Ensuring motion-pipeline, MediaPipe, OpenCV, RemoteZip, and WiLoR deps..."
    uv pip install --python $Py `
        --extra-index-url $RocmIndexUrl `
        --index-strategy unsafe-best-match `
        $TorchPin `
        $TvPin `
        -e (Join-Path $RepoRoot "packages/sign-dsl/python") `
        -e (Join-Path $RepoRoot "tools/motion-pipeline") `
        "mediapipe>=0.10.18,<0.11" `
        "opencv-python-headless>=4.10" `
        "remotezip>=0.12" `
        "smplx==0.1.28" `
        timm einops ultralytics huggingface_hub scikit-image roma tqdm scipy dill

    $HasWilor = $false
    try {
        & $Py -c "import wilor_mini" 2>$null
        if ($LASTEXITCODE -eq 0) { $HasWilor = $true }
    } catch {
        $HasWilor = $false
    }
    if (-not $HasWilor) {
        Write-Host "[3c/5] Installing WiLoR-mini (--no-deps to preserve ROCm PyTorch)..."
        uv pip install --python $Py --no-deps "git+https://github.com/warmshao/WiLoR-mini"
    }
}

Write-Host "[4/5] Verifying RX 7800 XT ROCm GPU and pre-warming WiLoR checkpoints..."
$env:GLOG_minloglevel = "2"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"

& $Py -c @"
import sys, torch
print('PyTorch:', torch.__version__, '| HIP:', torch.version.hip, '| GPU available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit('ERROR: RX 7800 XT GPU not visible to native Windows PyTorch ROCm. Update AMD Adrenalin driver.')
print('Detected GPU:', torch.cuda.get_device_name(0))
from motion_pipeline.extract_pose import _ensure_chumpy_compat_for_mano
_ensure_chumpy_compat_for_mano()
torch.backends.cudnn.enabled = False
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
_ = WiLorHandPose3dEstimationPipeline(device=torch.device('cuda'), dtype=torch.float16, verbose=False)
print('WiLoR checkpoints verified and ready on GPU.')
"@
if ($LASTEXITCODE -ne 0) {
    throw "GPU / WiLoR verification failed."
}

Write-Host "[5/5] Launching resumable HTTP-Range ASL Citizen GPU extraction..."
$ArgsList = @(
    "-m", "motion_pipeline.importers.fetch_asl_citizen",
    "--accept-noncommercial-license",
    "--output-pack", $OutPack,
    "--cache-dir", $CacheDir,
    "--model", $ModelPath,
    "--merge-starter", $StarterPack,
    "--candidates-per-sign", "$CandidatesPerSign",
    "--workers", "$Workers",
    "--max-width", "$MaxWidth",
    "--hand-backend", "wilor"
)
if ($Limit -gt 0) {
    $ArgsList += @("--limit", "$Limit")
}

& $Py @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "ASL Citizen GPU extraction exited with code $LASTEXITCODE."
}

$ArchivePath = Join-Path $RepoRoot "datasets/asl-citizen-local.zip"
if (Test-Path $ArchivePath) { Remove-Item $ArchivePath -Force }
Write-Host "[Done] Zipping local pack to $ArchivePath for transfer back to macOS..."
Compress-Archive -Path $OutPack -DestinationPath $ArchivePath
Get-Item $ArchivePath | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length/1MB, 1)}}
Write-Host "All done! Unzip into <MacRepo>/datasets/packs/ and restart the Translator API."
