# tools/motion-pipeline — Offline Video/Webcam to VRM SignClip Builder

**Owner:** Track B (Antigravity) — Worktree `.worktrees/backend`

## Capabilities
- **Signal Smoothing (`smoothing.py`)**: One-Euro Filter for low-latency jitter removal + quaternion hemisphere continuity (prevents 360° SLERP spins).
- **VRM 1.0 Retargeter (`retarget_vrm.py`)**: Converts unified 3D pose landmarks (upper body, 21-point left/right hands, 52 ARKit face blendshapes) into normalized VRM 1.0 humanoid bone quaternions.
- **Extraction CLI (`youtube4all-extract`)**:
  - `--mode mediapipe` (macOS / CPU fast mode via `mediapipe.tasks.python.vision.HolisticLandmarker`)
  - `--mode smplerx-wilor` (SSPCloud NVIDIA T4 HQ mode consuming SMPLer-X + WiLoR + Face JSON exports)
- **Biomechanical QC (`biomechanical_qc.py`)**: Validates VRM 1.0 bone names, unit quaternions, timestamp monotonicity, angular velocity bounds, quaternion hemisphere flips, and upper-body FK torso-capsule collision risk.
- **Pack Builder CLI (`youtube4all-build-pack`)**: Validates every `.signclip.json` in a pack and builds `manifest.json`.
- **Opt-In Research Dataset Importers (`importers/research_dataset.py`)**: Enforces explicit `--accept-non-commercial-license` opt-in and restricts output strictly to gitignored `datasets/` folders.
- **PopSign ASL v1.0 / Kaggle GISLR Importer (`youtube4all-import-popsign`)**: Converts pre-extracted MediaPipe Holistic `.parquet` sequences from Deaf native signers (**CC BY 4.0**, 250 signs) directly into a redistributable VRM 1.0 pack with automatic quality ranking and `ATTRIBUTION.md`.
- **Full local pack (`youtube4all-build-full-pack`, `repairs/`)**: Fetches the 2,349-sign ASL Citizen pack, repairs it with fixed rules (alternate reserved takes, gap reconstruction, slowed transitions, torso clearance, collision and contact solving on the real engine via `packages/extension/scripts/pack-engine.mjs`, a recognition-based revert rule) and verifies it. The output and its report stay in gitignored `datasets/`. See `docs/REPRODUCING.md`, section 5.

## Converting PopSign ASL v1.0 (250 Authentic Deaf-Signed ASL Clips, CC BY 4.0)

```bash
cd tools/motion-pipeline
uv sync --extra popsign

# Download the Google Isolated Sign Language Recognition (PopSign ASL) dataset locally, then run:
uv run youtube4all-import-popsign \
  --dataset-root ../../datasets/gislr \
  --output-pack-dir ../../packs/asl-popsign-250
```

## Quickstart

```bash
cd tools/motion-pipeline
uv sync --extra dev

# Regenerate the 64-sign original CC0-1.0 ASL starter pack
uv run python -m motion_pipeline.starter_pack_generator

# Run tests & linting
uv run pytest -v
uv run ruff check .
```
