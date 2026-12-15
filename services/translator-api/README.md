# services/translator-api — FastAPI Sign Language Translation Service

**Owner:** Track B (Antigravity) — Worktree `.worktrees/backend`

Responsibilities:
- Implements `docs/API_CONTRACT.md` (`/health`, `/v1/packs`, `/v1/packs/{id}/manifest`, `/v1/packs/{id}/clips/{sign_id}`, `/v1/translate/stream` SSE)
- Unified OpenAI-compatible LLM client with single `LLM_MODE=local|online` switch + per-request BYOK header override
- Clause segmentation, hybrid lexical retrieval (BM25 + FAISS/embeddings), strict Pydantic v2 `SignScore` validation, and cue timestamp alignment
