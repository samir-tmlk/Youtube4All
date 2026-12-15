# Youtube4All — Checkpoint Sync Board

Updated only on `main` at checkpoint merges.

| Checkpoint | Status | Track A (Claude — Frontend/3D) | Track B (Antigravity — Backend/ML) |
| :--- | :--- | :--- | :--- |
| **CP0 — Foundations** | Done | Monorepo, frozen JSON Schemas, fixtures, worktrees created | Monorepo, frozen JSON Schemas, fixtures, worktrees created |
| **CP1 — Vertical MVP** | In Progress | Extension MV3 (WXT/Vite), YouTube `timedtext` hook, Shadow DOM overlay, VRM 1.0 loader + multi-skins + ARKit fallback, A–Z/0–9 Fingerspeller, SLERP/Hermite clip player, mock SSE | FastAPI `/v1/translate/stream` SSE, unified `LLM_MODE=local\|online` client, clause segmenter, Pydantic DSL validation, timing aligner, starter ASL clips + manifest, contract tests |
| **CP2 — Scale & Pipeline** | Planned | Analytical 2-Bone IK (loci), IndexedDB cache, Side Panel (`local\|online` toggle, BYOK, skin picker, gloss debugger) | `tools/motion-pipeline` (MediaPipe Mac + SMPLer-X/WiLoR SSPCloud T4), biomechanical QC, hybrid BM25+FAISS retriever, expanded ASL starter pack |
| **CP3 — Public Release v0.1.0** | Planned | Web "Sign Studio" clip/skin previewer, Chrome Web Store packaging & UX polish | SSPCloud T4 `vLLM --dtype half` + `llguidance` recipes, opt-in WLASL/ASL Citizen importers, latency benchmarks |
