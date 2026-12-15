# services/translator-api — FastAPI Sign Language Translation Service

**Owner:** Track B (Antigravity) — Worktree `.worktrees/backend`

Implements [docs/API_CONTRACT.md](../../docs/API_CONTRACT.md) v1.0.

## Quickstart (macOS / Linux)

```bash
cd services/translator-api
uv sync --dev
uv run uvicorn app.main:app --host 127.0.0.1 --port 8787 --reload
```

Toggle inference backend via a single variable in root `.env`:
- `LLM_MODE=local` (Ollama / MLX on macOS, or SSH-tunneled SSPCloud T4 vLLM)
- `LLM_MODE=online` (OpenAI, Gemini OpenAI-compat, Groq, OpenRouter)

Optional dense semantic embeddings (e.g., `bge-m3` on Ollama or `text-embedding-3-small` online) with automatic `.npz` disk cache:
- `ENABLE_DENSE_EMBEDDINGS=true`
- `LOCAL_EMBEDDING_MODEL=bge-m3`

## Docker

```bash
# Run from repository root
docker compose -f infra/sspcloud/docker-compose.backend.yml up --build
```

## Verification & Benchmarks

```bash
uv run pytest -v
uv run ruff check .
uv run python scripts/benchmark_translator.py --mode heuristic
```
