# packages/extension — Chrome Extension (MV3) & 3D VRM Engine

**Owner:** Track A (Claude) — Worktree `.worktrees/frontend`

Responsibilities:
- Chrome Extension Manifest V3 (Vite + WXT or CRXJS, strictly local bundle, no CDN scripts)
- YouTube `MAIN`-world `timedtext` caption hook + DOM fallback + `#movie_player` Shadow DOM overlay
- Three.js + `@pixiv/three-vrm` 1.0 renderer with swappable VRM skin registry & ARKit 52 -> VRM 1.0 graceful fallback
- Built-in A–Z / 0–9 ASL Fingerspeller & SLERP/Hermite MotionScheduler with torso-avoidance arcs
- Mock SSE mode backed by `packages/sign-dsl/fixtures/` for backend-free development
- Side Panel UI (`LLM_MODE=local|online`, BYOK headers, skin picker, live gloss inspector)
