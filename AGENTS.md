# AGENTS.md — Youtube4All Universal Agent Instructions

Read [docs/AGENT_PROTOCOL.md](docs/AGENT_PROTOCOL.md) and [docs/API_CONTRACT.md](docs/API_CONTRACT.md) before making any changes.

## Hard Rules
1. **100% English**: All code, comments, commit messages, identifiers, schemas, tests, and documentation must be in English.
2. **Track Assignment (Strict Ownership)**:
   - **Claude owns Track A (Frontend / Extension / 3D Engine)**:
     - Worktree: `.worktrees/frontend` (branch prefix `track-a/...`)
     - Exclusive write paths: `packages/extension/**`, `packs/*/avatars/**`
   - **Antigravity owns Track B (Backend / Translator API / ML Pipeline / SSPCloud)**:
     - Worktree: `.worktrees/backend` (branch prefix `track-b/...`)
     - Exclusive write paths: `services/translator-api/**`, `tools/motion-pipeline/**`, `infra/sspcloud/**`, `packs/*/lexicon/**`, `packs/*/clips/**`, `packs/*/manifest.json`
3. **Frozen Contracts (Read-Only Without User Approval)**:
   - Do NOT edit `packages/sign-dsl/**`, `docs/API_CONTRACT.md`, `docs/AGENT_PROTOCOL.md`, or root config files (`package.json`, `.gitignore`, `.github/**`) unless explicitly instructed by the user during a sync checkpoint.
4. **Open-Source Licensing Safety**:
   - NEVER commit third-party non-commercial datasets (WLASL, ASL Citizen, How2Sign) or SMPL-X `.pkl` weights.
5. **Verification**:
   - Always validate against the frozen contracts (`npm run validate:contracts`) and run your track's test/build suite before reporting completion.
