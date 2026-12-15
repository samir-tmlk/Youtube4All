# Youtube4All — Checkpoint Sync Board

Updated only on `main` at checkpoint merges.

| Checkpoint | Status | Track A (Claude — Frontend/3D) | Track B (Antigravity — Backend/ML) |
| :--- | :--- | :--- | :--- |
| **CP0 — Foundations** | Done | Monorepo, frozen JSON Schemas, fixtures, worktrees created | Monorepo, frozen JSON Schemas, fixtures, worktrees created |
| **CP1 — Vertical MVP** | Done (merged to `main`) | Extension MV3 (WXT/Vite), YouTube `timedtext` hook, Shadow DOM overlay, VRM 1.0 + procedural mannequin, ARKit 52 fallback, A–Z/0–9 Fingerspeller, SLERP/Hermite clip player, mock SSE, Playground, 108 tests | FastAPI `/v1/translate/stream` SSE, unified `LLM_MODE=local\|online` + BYOK, segmenter, timing aligner, starter ASL clips, contract tests |
| **Sync v1.1 (Frozen Contracts)** | Done (`main`) | VRM 1.0 `HELLO` fixture fixed (X-1), `vrm1_canonical.json` added (X-6), optional `SignClip.stroke` (X-3) & `HealthResponse.llm_reachable` (X-5), `speed_scale` docs (X-4) | Same frozen contract updates landed on `main` |
| **CP2 — Scale & Pipeline** | In Progress (Track B Done, Track A Active) | Remove VRM 0 shim, load `vrm1_canonical.json`, Analytical 2-Bone IK (loci), IndexedDB clip cache, Side Panel (`local\|online`, BYOK, skin picker, gloss debugger, `llm_reachable`), use `clip.stroke` | `tools/motion-pipeline` (One-Euro smoothing, full orthonormal VRM 1.0 arm/hand/head retargeter, canonical FK QC, PopSign CC-BY-4.0 importer, WLASL/ASL Citizen opt-in guards), hybrid BM25+Dense RRF retriever, 64 validated ASL clips |
| **CP3 — Public Release v0.1.0** | Track B Done, Track A Planned | Web "Sign Studio" clip/skin previewer, Chrome Web Store packaging & UX polish | Dense `/v1/embeddings` `.npz` cache, latency/schema benchmark harness, webcam recorder CLI, SSPCloud T4 vLLM + Docker recipes, CORS & circuit breaker hardening |
