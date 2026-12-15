# infra/sspcloud — NVIDIA T4 (16 GB VRAM) Recipes for SSPCloud

**Owner:** Track B (Antigravity) — Worktree `.worktrees/backend`

## Hardware Constraints (NVIDIA T4 / Turing `sm_75`)
- **VRAM:** 16 GB
- **Supported Tensor Core precision:** `FP16` (`--dtype half`) and `INT8`
- **Unsupported precision:** `bfloat16` and `FP8` (do **not** omit `--dtype half` when launching vLLM on a T4)

## 1. Serve `Qwen3-8B-AWQ` with `llguidance` Structured Outputs
On your SSPCloud GPU pod:
```bash
chmod +x infra/sspcloud/serve_vllm_t4.sh
./infra/sspcloud/serve_vllm_t4.sh
```

## 2. Connect Your Mac (`LLM_MODE=local`) via SSH Tunnel
On your local Mac:
```bash
chmod +x infra/sspcloud/ssh_tunnel.sh
./infra/sspcloud/ssh_tunnel.sh user@your-sspcloud-host 8000 8000
```

Then configure `.env`:
```env
LLM_MODE=local
LOCAL_LLM_BASE_URL=http://localhost:8000/v1
LOCAL_LLM_MODEL=youtube4all-t4
```
