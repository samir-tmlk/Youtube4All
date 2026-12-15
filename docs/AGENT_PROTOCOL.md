# Multi-Agent Parallel Collaboration Protocol

This repository is engineered so **Claude (Track A)** and **Antigravity (Track B)** can build Youtube4All simultaneously with **zero merge conflicts** and **zero broken interfaces**.

---

## 1. Physical Isolation via Git Worktrees

Both agents work in separate Git worktrees branched from `main`:

| Directory | Branch | Owner | Purpose |
| :--- | :--- | :--- | :--- |
| `/Users/samir/Development/Youtube4All` | `main` | User (Integration) | Clean integration branch, reviews, and checkpoint merges |
| `/Users/samir/Development/Youtube4All/.worktrees/frontend` | `track-a/*` | **Claude** | Chrome Extension MV3, Three.js / VRM 1.0 engine, skins, UI |
| `/Users/samir/Development/Youtube4All/.worktrees/backend` | `track-b/*` | **Antigravity** | FastAPI SSE API, `LLM_MODE`, retriever, `motion-pipeline`, SSPCloud |

---

## 2. Exclusive Directory Ownership Map

No file may be edited by both tracks within the same checkpoint.

### Track A — Claude (Exclusive Write Access)
- `packages/extension/**`
- `packs/*/avatars/**`

### Track B — Antigravity (Exclusive Write Access)
- `services/translator-api/**`
- `tools/motion-pipeline/**`
- `infra/sspcloud/**`
- `packs/*/lexicon/**`
- `packs/*/clips/**`
- `packs/*/manifest.json`

### Frozen Shared Zone (Read-Only During Active Tracks)
- `packages/sign-dsl/**`
- `docs/API_CONTRACT.md`
- `docs/AGENT_PROTOCOL.md`
- Root configs (`package.json`, `.gitignore`, `.env.example`, `.github/**`, `LICENSE`, `README.md`)

**How to request a contract change:** If an agent discovers a needed change in `packages/sign-dsl/` or `docs/API_CONTRACT.md`, it must **stop and propose the exact diff to the user** rather than editing the frozen zone directly. Contract updates land on `main` at a sync point and both worktrees rebase onto `main`.

---

## 3. Decoupled Development Rules

- **Track A (Claude)** must NEVER require Track B's Python backend to be running in order to develop or test the 3D engine and Chrome extension. Track A includes a lightweight mock mode powered directly by `packages/sign-dsl/fixtures/`.
- **Track B (Antigravity)** must NEVER require Chrome or YouTube to be running in order to test translation, SSE streaming, lexical retrieval, or pose retargeting. Track B validates all outputs against `packages/sign-dsl/schema/*.json` using `pytest`.

---

## 4. Merge & Checkpoint Cadence

1. Each agent works only inside its assigned worktree and commits small, clean, English commit messages (`feat(extension): ...`, `feat(api): ...`).
2. Before signaling readiness for a checkpoint merge:
   - Track A runs: `npm run validate:contracts` + extension build/typecheck/unit tests.
   - Track B runs: `npm run validate:contracts` + `uv run pytest` + `uv run ruff check`.
3. At each checkpoint (CP1, CP2, CP3), the user merges `track-a/*` and `track-b/*` into `main`, updates `docs/SYNC_BOARD.md`, and both worktrees rebase onto `main` before starting the next checkpoint.
