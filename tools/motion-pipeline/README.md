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
