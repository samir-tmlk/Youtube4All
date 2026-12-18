# Youtube4All — Checkpoint Sync Board

Updated only on `main` at checkpoint merges.

| Checkpoint | Status | Track A (Claude — Frontend/3D) | Track B (Antigravity — Backend/ML) |
| :--- | :--- | :--- | :--- |
| **CP0 — Foundations** | Done | Monorepo, frozen JSON Schemas, fixtures, worktrees created | Monorepo, frozen JSON Schemas, fixtures, worktrees created |
| **CP1 — Vertical MVP** | Done (merged to `main`) | Extension MV3 (WXT/Vite), YouTube `timedtext` hook, Shadow DOM overlay, VRM 1.0 + procedural mannequin, ARKit 52 fallback, A–Z/0–9 Fingerspeller, SLERP/Hermite clip player, mock SSE, Playground, 108 tests | FastAPI `/v1/translate/stream` SSE, unified `LLM_MODE=local\|online` + BYOK, segmenter, timing aligner, starter ASL clips, contract tests |
| **Sync v1.1 (Frozen Contracts)** | Done (`main`) | VRM 1.0 `HELLO` fixture fixed (X-1), `vrm1_canonical.json` added (X-6), optional `SignClip.stroke` (X-3) & `HealthResponse.llm_reachable` (X-5), `speed_scale` docs (X-4) | Same frozen contract updates landed on `main` |
| **CP2 — Scale & Pipeline** | Done (merged to `main`) | VRM 0 shim removed, engine loads `vrm1_canonical.json`, analytical 2-bone IK (loci), `clip.stroke` playback, signing-space envelope + fit-to-box camera, caption bridge for live YouTube, IndexedDB clip cache keyed on `X-Pack-Revision`, Side Panel (`local\|online`, BYOK presets, Test LLM, gloss debugger, `llm_reachable`), readable fingerspelling, face close-up, 184 tests | `tools/motion-pipeline` (One-Euro smoothing, full orthonormal VRM 1.0 arm/hand/head retargeter, canonical FK QC, PopSign CC-BY-4.0 importer, WLASL/ASL Citizen opt-in guards), hybrid BM25+Dense RRF retriever, 224-sign ASL pack (171 PopSign, CC-BY-4.0), `X-Pack-Revision` content hash |
| **CP3 — Public Release v0.1.0** | In Progress (Track B core done, follow-ups open; Track A next) | Web "Sign Studio" clip/skin previewer, Chrome Web Store packaging & UX polish | Dense `/v1/embeddings` `.npz` cache, latency/schema benchmark harness, webcam recorder CLI, SSPCloud T4 vLLM + Docker recipes, CORS & circuit breaker hardening. Open follow-ups: truncated `ANY` clip, PopSign wrist jitter (22 clips), PopSign Pass 2 (~79 signs) |
