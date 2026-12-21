# Youtube4All

> Open-source **neuro-symbolic 3D Sign Language avatar overlay** for YouTube (starting with **ASL**, modular for other sign languages).

Youtube4All combines a **Chrome Extension (Manifest V3)** rendering a lightweight, swappable **VRM 1.0 3D avatar** directly on top of the YouTube player with a **FastAPI translation pipeline** that converts YouTube captions into a strictly typed **SignScore JSON DSL** via either a **local LLM** (Ollama / MLX / vLLM) or an **online API** (BYOK).

<p align="center">
  <img src="https://raw.githubusercontent.com/samir-tmlk/samir-tmlk/5f28117/assets/youtube4all.gif" width="720" alt="The avatar signing sequences generated from two English captions">
</p>

## Results

How much of a sign survives the transfer from a human video to the avatar? A recognizer trained only on human videos answers that:

| Same 171 signs, same recognizer | Top-1 | Top-5 |
| :--- | :---: | :---: |
| Human videos | **68.4%** | 91.8% |
| Rendered avatar | **28.1%** | 64.3% |

- The recognizer covers 2,301 ASL signs and reaches **65.7% top-1 / 88.2% top-5** on 32,756 videos from 11 signers it never saw in training.
- An earlier benchmark gave 88%, but it was circular: the recognizer had been trained on avatar motion. It is kept in the report, labelled as such.
- The avatar score is a development score, because an error audit on these 171 signs guided the retargeting fixes.
- **No fluent signer has formally evaluated the avatar yet.** Recognizer accuracy is a proxy, not a measure of intelligibility.

Full protocol, confidence intervals and the other benchmarks: [evals/avatar_intelligibility_report.md](evals/avatar_intelligibility_report.md).

---

## Important Linguistic & Accessibility Disclaimer

Sign languages (such as ASL and LSF) are full, rich visual-spatial natural languages with their own grammar, classifiers, role-shifting, and non-manual markers.

Youtube4All is an **experimental, open-source assistive & research project**. While our neuro-symbolic architecture models clause structure, spatial loci, facial non-manual markers, and fingerspelling fallback, **it does not replace qualified Deaf or hearing sign language interpreters**. We warmly welcome feedback and collaboration from Deaf signers, interpreters, and linguists.

---

## Getting Started

From a clean clone to the avatar signing on YouTube in four steps (Node.js 20+, [uv](https://docs.astral.sh/uv/), Chrome):

```bash
git clone https://github.com/samir-tmlk/Youtube4All.git && cd Youtube4All
npm install && npm --workspace packages/extension run build   # load packages/extension/dist/chrome-mv3 in chrome://extensions
cd services/translator-api && uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8787       # then switch the extension popup to Live
```

**[docs/REPRODUCING.md](docs/REPRODUCING.md)** has the full guide: choosing an LLM (your own Gemini/OpenAI key, Ollama, or none),
rebuilding the 2,349-sign ASL Citizen pack, re-running the recognizer evaluation, recording avatar videos for studies,
the test suites, and a data availability table.

---

## Architecture Overview

```text
YouTube Captions (Extension MAIN-world hook)
        │
        ▼
FastAPI Translator API (LLM_MODE=local | online, SSE streaming)
  ├── Clause Segmenter (punctuation + conjunctions)
  ├── Hybrid Lexical Retriever (BM25 + dense vectors, fused by RRF)
  └── Constrained LLM Translator -> Strict SignScore JSON DSL
        │
        ▼
Chrome Extension MV3 (Shadow DOM Overlay + IndexedDB Cache)
  ├── Three.js + @pixiv/three-vrm 1.0 (multi-skin + ARKit 52 fallback)
  ├── Deterministic 2-Bone IK (spatial loci) & SLERP/Hermite Motion Scheduler
  └── Built-in A–Z / 0–9 Fingerspeller fallback
```

### Repository Layout

| Path | Description |
| :--- | :--- |
| `packages/sign-dsl/` | **Frozen shared contract**: JSON Schemas (`SignScore`, `SignClip`, `PackManifest`), TypeScript types, Pydantic v2 models, and golden fixtures. |
| `packages/extension/` | Chrome Extension (Manifest V3, TypeScript, Vite/WXT, Three.js + `@pixiv/three-vrm`). |
| `services/translator-api/` | FastAPI SSE translation service with unified `LLM_MODE=local\|online` client and lexical retriever. |
| `tools/motion-pipeline/` | Offline video/webcam-to-VRM animation clip pipeline (MediaPipe fast mode + SMPLer-X/WiLoR GPU mode + biomechanical QC). |
| `packs/asl-starter/` | Original open-licensed starter ASL pack (fingerspelling + starter signs + VRM skin config). |
| `infra/sspcloud/` | Deployment & batch processing scripts tuned for NVIDIA T4 (16 GB VRAM, FP16/AWQ). |
| `docs/` | API contract, multi-agent collaboration protocol, and checkpoint sync board. |

---

## Quick Configuration (`local` vs `online`)

Copy `.env.example` to `.env` and toggle a single environment variable:

```bash
cp .env.example .env
```

- **`LLM_MODE=local`**: Runs against local Ollama (`http://localhost:11434/v1`), LM Studio, MLX, or an SSH-tunneled vLLM instance on a remote GPU (e.g., SSPCloud T4).
- **`LLM_MODE=online`**: Runs against any OpenAI-compatible cloud provider (OpenAI, Gemini OpenAI-compat, Groq, OpenRouter) using your own API key.

---

## Licensing & Dataset Policy

- **Source Code**: Licensed under the [MIT License](LICENSE).
- **Original Starter Assets** (`packs/asl-starter/`): Original clips and manifests are released under permissive open licenses (CC0 / CC-BY-4.0).
- **Third-Party Research Datasets**: Academic datasets such as WLASL, ASL Citizen, How2Sign, and SMPL-X weights carry non-commercial licenses and are **never committed** to this repository. Optional importer scripts in `tools/motion-pipeline/` are strictly opt-in for researchers who separately accept those licenses. The ASL Citizen terms do not allow redistributing the data or modified versions of it, so the 2,349-sign pack built from it is not distributed: see [docs/REPRODUCING.md](docs/REPRODUCING.md#rebuilding-the-2349-sign-pack-from-asl-citizen) to rebuild it.

---

## Development & Multi-Agent Workflow

See [docs/AGENT_PROTOCOL.md](docs/AGENT_PROTOCOL.md) and [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for the contract-first parallel development workflow.
