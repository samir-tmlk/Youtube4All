# infra/sspcloud — NVIDIA T4 (16 GB VRAM) Recipes for SSPCloud

**Owner:** Track B (Antigravity) — Worktree `.worktrees/backend`

Responsibilities:
- vLLM serving script tuned for NVIDIA T4 (`sm_75`, `--dtype half`, 4-bit AWQ/GPTQ models, `llguidance` structured outputs)
- SSH port-forwarding helper so `LLM_MODE=local` on macOS talks seamlessly to SSPCloud vLLM
- Batch GPU job scripts for `tools/motion-pipeline` HQ extraction (`SMPLer-X` + `WiLoR`)
