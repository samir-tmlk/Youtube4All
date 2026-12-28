# Youtube4All

> Open-source **neuro-symbolic 3D Sign Language avatar overlay** for YouTube (starting with **ASL**, modular for other sign languages).

Youtube4All combines a **Chrome Extension (Manifest V3)** rendering a lightweight, swappable **VRM 1.0 3D avatar** directly on top of the YouTube player with a **FastAPI translation pipeline** that converts YouTube captions into a strictly typed **SignScore JSON DSL** via either a **local LLM** (Ollama / MLX / vLLM) or an **online API** (BYOK).

<p align="center">
  <img src="docs/images/avatar.gif" width="720" alt="The avatar signing three short sentences">
</p>
<p align="center"><sub>Sample sentences played by the engine with signs from the new pipeline. These signs are not in the repository: see <a href="#what-is-included">what is included</a>.</sub></p>

## Results

How much of a sign survives the transfer from a human video to the avatar? A recognizer trained only on videos of people watches both.
The avatar's signs were copied from 65 recordings it had not been trained on, once with each motion capture pipeline:

| Same 65 recordings, same avatar, same recognizer | Top-1 | Top-5 |
| :--- | :---: | :---: |
| Avatar, first pipeline (MediaPipe) | 47.7% | 73.8% |
| **Avatar, new pipeline (SAM 3D Body + WiLoR)** | **61.5%** | **92.3%** |
| Original human videos | 72.3% | 96.9% |

- The top-5 gain is significant (exact McNemar, p = 0.002). The top-1 gain is not (p = 0.06).
- **On a harder set the gain is smaller.** 171 other recordings by three signers the recognizer never saw, one per sign, so that nothing can be chosen: top-1 41.5% → 52.0% and top-5 73.1% → 81.3% (human videos 69.0% and 92.4%). The first run gave 46.2% and 74.3%; its errors revealed a hand that the avatar raised although the video never shows it, and the second run is with that corrected. [Details](evals/motion_capture_matched_test.md#a-second-set-171-recordings).
- Rules added since then fix visible flaws (see [new signs](#new-signs-from-start-to-finish)), and the recognizer does not notice them: with them, the same test gives 63.1% top-1 and 90.8% top-5, a difference of one or two signs.
- Two of the four signers appear in the recognizer's training set, in other videos. On the 22 signs by the two others, top-5 goes from 73% to 95%.
- **These are not the signs you download.** The new signs are copied from ASL Citizen, whose terms do not allow sharing them. The included signs were made with the first pipeline from phone videos, or written in code, and score lower: 8% top-1 and 25% top-5 on the same 65 signs (measured before 40 of the 42 signs written in code were redone and before mouthing was added). [What is included](#what-is-included) says what you get and how to build the rest.
- The recognizer covers 2,301 ASL signs and reaches **65.7% top-1 / 88.2% top-5** on 32,756 videos from 11 signers it never saw in training.
- **No fluent signer has formally evaluated the avatar yet.** Recognizer accuracy is a proxy, not a measure of intelligibility.

Protocol, confidence intervals and limits: [the matched test](evals/motion_capture_matched_test.md) and [the earlier benchmarks](evals/avatar_intelligibility_report.md).

### New signs, from start to finish

30 signs that had never been built went through the whole pipeline with no manual correction, from 155 videos to the avatar:

| | |
| :--- | :--- |
| Recordings that could be used | 155 of 155 |
| Signs built | 30 of 30 |
| Signs the author judged good against the video | 28 of 30 |
| Time on a laptop, after the graphics card step | 3 min 35 s |

The two flaws, a finger that moved while the signer held it still and fingers that stopped above the palm, led to general rules that now apply to every sign. Other rules keep
the arms out of the body: on 242 earlier signs, forearms more than 5 mm inside it went from 22 to 3. The author is not a signer: this says
whether the avatar copies the video, not whether signers understand it.

---

## How signs are made

The new pipeline copies each sign from a video of a real signer:

1. **Capture:** [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) reads the body and [WiLoR](https://github.com/rolpotamias/WiLoR) the hands, on a graphics card.
2. **Transfer:** the movement is moved onto the avatar's skeleton. Hands that touch in the video are brought into contact, on each other, the face or the chest. Fingers keep one shape when the sign has one, and arms stay out of the body.
3. **Selection:** several signers are copied for each sign. Versions with collisions, missed contacts or poor tracking are rejected automatically.
4. **Mouthing:** the avatar says the word of the sign while signing it. This is generated from the word's pronunciation, not copied from the signer.
5. **Review:** a person compares the result with the video. On 40 signs drawn at random, 37 were judged good. The judge was the author, who is not a signer: this measures faithfulness to the video, not whether signers understand it.

The code and its instructions are in [`tools/motion-pipeline/signs-from-video`](tools/motion-pipeline/signs-from-video/README.md).

### What is included

| | In this repository? |
| :--- | :--- |
| Extension, translator and avatars, including the new default avatar with modelled teeth and lips | Yes |
| 291 starter signs: 249 copied from PopSign videos with the first pipeline (CC BY 4.0), 42 written in code (CC0) | Yes |
| Mouthing of the English word, on all 291 signs, and the [tool](tools/motion-pipeline/README.md#mouthing) that adds it to any pack | Yes. **It is generated, not copied from signers.** ASL does not mouth every sign, and no fluent signer has checked it yet|
| Code of the new motion capture pipeline | Yes |
| Signs made with it from ASL Citizen | No, the dataset's terms do not allow it. You can rebuild them with your own copy of the dataset and a graphics card |
| Code that copies facial expressions from signers (eyebrows, closed eyes, smiles) | Yes, with [instructions](tools/motion-pipeline/signs-from-video/README.md#faces). You need your own free copy of FLAME 2020, which may not be shared. No fluent signer has checked the result |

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
| `tools/motion-pipeline/` | Offline video/webcam-to-VRM animation clip pipeline (MediaPipe fast mode, biomechanical QC). [`signs-from-video/`](tools/motion-pipeline/signs-from-video/README.md) is the new GPU pipeline (SAM 3D Body + WiLoR). |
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
- **Third-Party Research Datasets**: Academic datasets such as WLASL, ASL Citizen, How2Sign, and SMPL-X weights carry non-commercial licenses and are **never committed** to this repository. Optional importer scripts in `tools/motion-pipeline/` are strictly opt-in for researchers who separately accept those licenses. The ASL Citizen terms do not allow redistributing the data or modified versions of it, so the packs built from it are not distributed: see [docs/REPRODUCING.md](docs/REPRODUCING.md#rebuilding-the-2349-sign-pack-from-asl-citizen) to rebuild it.

---

## Development & Multi-Agent Workflow

See [docs/AGENT_PROTOCOL.md](docs/AGENT_PROTOCOL.md) and [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for the contract-first parallel development workflow.
