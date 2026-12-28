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

- **Mouthing (`youtube4all-add-mouthing`, `mouthing.py`)**: Makes the avatar say the word of each sign. See [Mouthing](#mouthing).

## Converting PopSign ASL v1.0 (250 Authentic Deaf-Signed ASL Clips, CC BY 4.0)

```bash
cd tools/motion-pipeline
uv sync --extra popsign

# Download the Google Isolated Sign Language Recognition (PopSign ASL) dataset locally, then run:
uv run youtube4all-import-popsign \
  --dataset-root ../../datasets/gislr \
  --output-pack-dir ../../packs/asl-popsign-250
```

## Mouthing

```bash
cd tools/motion-pipeline
uv run youtube4all-add-mouthing PACK --out PACK_WITH_WORDS             # every sign of a pack
uv run youtube4all-add-mouthing PACK --signs HELLO,WATER               # some signs, in place
uv run youtube4all-add-mouthing PACK --words words.json                # {"GLASSWINDOW": "window"}
```

It needs no video, no face model and no graphics card. The name of the sign is looked up in the
[CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) (BSD-style licence; downloaded once to `datasets/cmudict/`),
its sounds become nine mouth shapes (A, E, I, O, U, closed lips, teeth on lip, pushed-out lips, tongue behind teeth), and these are
laid over the stroke of the sign. Hands, eyes and eyebrows do not change. Signs about feelings, and signs written in code, keep
the smile or frown they had (`--feelings FUNNY,PROUD` adds signs to that list). A sign whose word is not in the dictionary is listed and left as it was.

- **It is generated, not copied from signers.** In ASL not every sign is mouthed, and some signs have a mouth movement that is
  not the English word. The tool does not know which, and no fluent signer has checked the result.
- In short signs the word is said faster than anyone would speak.
- Start from clips without words: running it twice weakens the smile or frown of signs about feelings.
- `packs/asl-starter` already has its words. After writing signs again with `packages/extension/scripts/coded-signs.mjs`, run it on
  those signs.

## Quickstart

```bash
cd tools/motion-pipeline
uv sync --extra dev

# Regenerate the 64-sign original CC0-1.0 ASL starter pack. This overwrites packs/asl-starter: its signs
# written in code now come from packages/extension/scripts/coded-signs.mjs, which are better.
uv run python -m motion_pipeline.starter_pack_generator

# Run tests & linting
uv run pytest -v
uv run ruff check .
```
