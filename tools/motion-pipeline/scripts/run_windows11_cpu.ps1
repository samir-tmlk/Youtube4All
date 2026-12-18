<#
.SYNOPSIS
  Native Windows 11 ASL Citizen (~2,700 signs) extraction script tuned for i5-12600K + 32 GB RAM.
  Zero WSL2 or GPU driver setup required. Streams only 1-3 short videos per sign via HTTP Range
  and writes the local non-commercial pack into gitignored datasets/packs/asl-citizen-local/.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_cpu.ps1
  powershell -ExecutionPolicy Bypass -File tools/motion-pipeline/scripts/run_windows11_cpu.ps1 -Limit 100 -Workers 8
#>

param(
    [int]$Workers = 8,
    [int]$CandidatesPerSign = 3,
    [int]$MaxWidth = 0,
    [int]$Limit = 0
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "../../..")).Path
$VenvDir = Join-Path $RepoRoot "datasets/.venv-win"
$OutPack = Join-Path $RepoRoot "datasets/packs/asl-citizen-local"
$CacheDir = Join-Path $RepoRoot "datasets/asl-citizen"
$ModelPath = Join-Path $RepoRoot "datasets/models/holistic_landmarker.task"
$StarterPack = Join-Path $RepoRoot "packs/asl-starter"

Write-Host "================================================================"
Write-Host " Youtube4All — ASL Citizen Extraction (Windows 11 CPU / i5-12600K)"
Write-Host " Repo: $RepoRoot"
Write-Host " Workers: $Workers | MaxWidth: $MaxWidth (0=native) | Candidates: $CandidatesPerSign"
Write-Host "================================================================"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/4] Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

if (-not (Test-Path $VenvDir)) {
    Write-Host "[2/4] Creating Python 3.12 venv at $VenvDir..."
    uv venv $VenvDir --python 3.12
} else {
    Write-Host "[2/4] Reusing existing venv at $VenvDir."
}

$Py = Join-Path $VenvDir "Scripts/python.exe"

Write-Host "[3/4] Installing motion-pipeline, MediaPipe, OpenCV, RemoteZip..."
uv pip install --python $Py `
    -e (Join-Path $RepoRoot "packages/sign-dsl/python") `
    -e (Join-Path $RepoRoot "tools/motion-pipeline") `
    "mediapipe>=0.10.18,<0.11" `
    "opencv-python-headless>=4.10" `
    "remotezip>=0.12"

Write-Host "[4/4] Launching resumable HTTP-Range ASL Citizen extraction..."
$env:GLOG_minloglevel = "2"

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
    "--hand-backend", "mediapipe"
)
if ($Limit -gt 0) {
    $ArgsList += @("--limit", "$Limit")
}

& $Py @ArgsList

$ArchivePath = Join-Path $RepoRoot "datasets/asl-citizen-local.zip"
if (Test-Path $ArchivePath) { Remove-Item $ArchivePath -Force }
Write-Host "[Done] Zipping local pack to $ArchivePath for transfer back to macOS..."
Compress-Archive -Path $OutPack -DestinationPath $ArchivePath
Get-Item $ArchivePath | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length/1MB, 1)}}
Write-Host "All done! Unzip into <MacRepo>/datasets/packs/ and restart the Translator API."
