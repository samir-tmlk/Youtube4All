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

## Verification

```bash
uv run pytest -v
uv run ruff check .
```
