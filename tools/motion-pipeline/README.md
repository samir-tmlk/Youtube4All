# tools/motion-pipeline — Offline Video/Webcam to VRM SignClip Builder

**Owner:** Track B (Antigravity) — Worktree `.worktrees/backend`

Responsibilities:
- Fast mode (macOS / CPU): `MediaPipe HolisticLandmarker` -> VRM normalized bone quaternions
- High-quality mode (SSPCloud NVIDIA T4 GPU): `SMPLer-X` + `WiLoR` + `MediaPipe FaceLandmarker` -> VRM normalized bone quaternions
- Deterministic biomechanical QC (joint limits, angular velocity, quaternion continuity, torso/head capsule collision checks)
- Pack builder producing `manifest.json`, `.signclip.json` clips, and optional FAISS lexical index
- Opt-in research dataset importers (WLASL, ASL Citizen) that never commit non-commercial files to Git
