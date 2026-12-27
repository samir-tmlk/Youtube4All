# Reproducing Youtube4All from a clean clone

This guide takes you from `git clone` to the avatar signing on YouTube, then to the recognizer
evaluation and avatar video capture. Each step was run on a fresh clone of `main` on 2026-12-21
(macOS on Apple silicon, Node.js 24, uv 0.13, Python 3.12). Linux should work the same way.
Windows has only been tested for the motion pipeline (see `tools/motion-pipeline/scripts/`).

Youtube4All is a student research prototype. It does not replace a qualified interpreter. Feedback from
Deaf signers, interpreters and linguists is welcome (see the end of this page).

## 1. Requirements

| Tool | Version | Used for |
| :--- | :--- | :--- |
| Git | any recent | cloning |
| Node.js + npm | Node 20 or later (CI uses 22) | extension build and tests |
| [uv](https://docs.astral.sh/uv/) | 0.5 or later | Python environments; it installs Python 3.12 itself (pinned by `.python-version`) |
| Google Chrome or Chromium | recent | running the extension, avatar video capture |
| ffmpeg | any recent | optional: avatar video capture |
| An LLM | optional | better translations: a Gemini API key, any OpenAI-compatible API, or [Ollama](https://ollama.com) |

Without an LLM, the translator still works: it falls back to a word-by-word lexicon translation.

## 2. Get the code and check it

```bash
git clone https://github.com/samir-tmlk/Youtube4All.git
cd Youtube4All
npm install
npm run validate:contracts                     # shared Sign DSL schemas and fixtures
npm --workspace packages/extension run verify  # typecheck, ~270 unit tests, extension + Sign Studio builds
```

## 3. Run the translator API

```bash
cd services/translator-api
uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8787
```

In another terminal, `curl http://127.0.0.1:8787/health` should show `"status":"ok"` and
`"available_packs":["asl-starter"]`.

Choose how captions are translated:

| Option | How | Quality |
| :--- | :--- | :--- |
| No LLM | nothing to do | word-by-word lexicon fallback |
| Your own key from the extension (recommended) | In the extension popup: *Live* mode, provider preset *Google Gemini (OpenAI-compatible)* (or OpenAI, Groq), paste your key. The key is sent only to your local server, which forwards it to the provider. | best |
| Local model | Install Ollama, run `ollama pull qwen3:8b` (the server's default local model) | good, needs a capable machine |
| Server-side key | `cp .env.example .env` at the repo root, set `LLM_MODE=online` and the `ONLINE_LLM_*` values, restart the server | best |

The *Test LLM* button in the extension side panel tells you whether your LLM answers, or whether
the server silently fell back to the lexicon.

## 4. Load the extension

```bash
npm --workspace packages/extension run build   # from the repo root; output: packages/extension/dist/chrome-mv3
```

1. Open `chrome://extensions`, turn on *Developer mode*, click *Load unpacked* and choose
   `packages/extension/dist/chrome-mv3`.
2. Open the extension popup: switch from *Mock* to *Live*. The backend URL defaults to
   `http://127.0.0.1:8787`.
3. Choose the *Language pack* in the popup (listed once the translator runs), then open a YouTube video that
   has captions (manual or automatic). The avatar appears over the player.
4. The popup also links to the **Playground**, where you can type your own captions and watch the
   full pipeline on a simulated clock (no YouTube needed).

## 5. Sign packs

| Pack | Signs | Where | License |
| :--- | ---: | :--- | :--- |
| `asl-starter` | 291 | in this repo (`packs/asl-starter`) | CC BY 4.0: retargeted from PopSign ASL v1.0 (Deaf signers; Georgia Tech, NTID, DPAN, Google) plus original clips, see `ATTRIBUTION.md` |
| `asl-citizen-local` | 2,349 | **not distributed**, rebuild it yourself (below) | derived from Microsoft Research ASL Citizen |

### Better signs from video, for all of ASL Citizen or the signs you need

The newer process reads the videos with SAM 3D Body and WiLoR on a graphics card, compares several signers, and keeps one per
sign. Its guide has every step, the expected hours and disk space, and what has not been tested yet:
[`signs-from-video`](../tools/motion-pipeline/signs-from-video/README.md#all-2300-signs-of-asl-citizen-or-only-the-ones-you-need).
The section below describes the older process, which needs no graphics card.

### Rebuilding the 2,349-sign pack from ASL Citizen

The ASL Citizen license (Microsoft Research License Terms) allows non-commercial research use, but it does
not allow distributing the data or modified versions of it. So this repo ships the code that builds
the pack, not the pack itself. If you accept the license terms, you can rebuild it on your own machine:

```bash
npm install                                    # once, at the repository root (section 2)
cd tools/motion-pipeline
uv sync --extra mediapipe --extra recognition
uv run youtube4all-build-full-pack --accept-noncommercial-license
```

> **Status (2026-12-21): not yet verified end to end.** The full repair command has not yet been run
> against the pack evaluated in this project (revision `5e7096d8b809`). So far: the unit tests pass, the
> engine checks reproduce that pack's contact distances on the re-solved signs, the fetch step ran in full
> (2,349 signs), and a 27-sign trial ran up to contact solving. The revert rule and the full run are still to be
> checked, on a faster machine. Until then, treat the output as close to the evaluated pack, not equal to it.

This one command fetches the pack, repairs it and checks the result:

1. **Fetch.** It streams only one or two short videos per sign from Microsoft's archive (about 1.5 GB
   instead of 46 GB), extracts poses with MediaPipe, retargets them to the avatar, runs the quality checks,
   deletes each video right away, and merges the starter pack in. It also records which take each clip
   came from. This step took 1.5 hours on a MacBook with an 8-core Apple silicon CPU, using 4 workers.
2. **Audit.** Every clip goes through the biomechanical checks, the hand-tracking gap metric, and the
   extension's sign check: the clip is played through the real motion engine on the realistic avatar,
   including the movement from and back to rest, and any overlap deeper than 1 cm counts as a visible collision.
3. **Repairs.** Each repair is a fixed rule, applied in the same order to every sign:
   - A hand lost for at least 350 ms inside the stroke: the other reserved recordings of the sign are
     tried. These are the first three training takes of the gloss, never the one already used. A take is
     kept only if it passes every check, has the same dominant hand and a similar stroke length.
   - Any other gap of 200 ms or more is reconstructed, and the measured keys are kept.
   - A preparation or return faster than the joint speed limit is slowed down; the stroke is not changed.
   - A palm inside the torso gets a small, local upper-arm rotation.
   - A visible collision gets smooth, local arm rotations (at most 10° per bone) from a fixed numerical search.
   - If a repair moved a hand away from a contact it had (head, body, other hand or forearm), or pushed it
     inside, the contact is solved back.
4. **Revert rule.** Both versions of each sign with a quality repair are rendered on the avatar and scored
   by the two sign recognizers. A repair that makes a recognizer lose the sign, while no other recognizer
   gains it, is dropped. Collision repairs are always kept.
5. **Output.** The pack goes to `datasets/packs/asl-citizen-local/`. The command will not replace an existing
   pack unless you pass `--overwrite`. Every decision, the configuration and the environment (tool versions,
   hand backend, video width, git commit, model checksums) are recorded in `datasets/build-full-pack/report.json`
   and `repairs.csv`. All of this is ignored by Git: never commit it.

Run time and cores (measured on that MacBook; the command is meant for a faster machine):
- `--workers N` (default 4): MediaPipe processes for the fetch and the alternate takes, one core each.
- `--engine-workers N` (default 4): Node.js processes for the engine checks and solvers, one core each.
  On a desktop with 8 or more cores, try `--workers 6 --engine-workers 8`.
- Engine check: about 0.2 s per sign per process, so a few minutes for all 2,349 signs.
- Each solved sign takes about 4.5 minutes on one free core, and 7 to 16 minutes when the cores are shared.
  In the 27-sign trial, 9 signs needed a collision solve and 3 a contact solve. The number of solved signs
  sets most of the run time: for example, 150 solves with 8 engine workers take about 1.5 hours.
- The revert rule renders each repaired sign twice (about 0.6 s per video, using the GPU through Chrome),
  then scores the videos with each recognizer.
- Expect several hours in total on a laptop, and less on a desktop.

Windows: the command is the same (`uv run youtube4all-build-full-pack ...`, from `tools\motion-pipeline`).
The code calls `node` directly, never through `npm`, and passes every path as an argument, so spaces and
backslashes are fine. Node.js and ffmpeg must be on `PATH`. Chrome is found at its default install path;
otherwise set `CHROME` to `chrome.exe`. Keep the repository on a local disk: the work folder holds
thousands of small files. This has not been tested on Windows yet.

Notes:
- Requirements: Node.js and the npm install for the engine checks. For the revert rule: Chrome, ffmpeg, and
  both recognizers of the [`models-v2.0` release](https://github.com/samir-tmlk/Youtube4All/releases/tag/models-v2.0)
  in `datasets/models/` (`sign_recognizer_human_gislr` and `sign_recognizer_human_asl_citizen_2301`, the
  `.onnx` and `_labels.json` of each; download them as in section 6). Without them, pass `--no-recognition`
  to skip that step.
- If the command stops, run it again: every stage is cached in the work folder and reused while its inputs
  are unchanged. `--base-pack DIR` repairs a pack you already fetched, and `--signs FILE` limits the
  repairs to a few signs for a trial run. `youtube4all-fetch-asl-citizen` still builds the unrepaired pack alone.
- `python -m motion_pipeline.repairs.compare --a PACK --b PACK --work DIR [--recognition]` compares two
  builds sign by sign.
- The repairs are deterministic: the same fetched clips always give the same pack. The fetch step is not
  bit-exact across machines or MediaPipe versions, so a rebuild is close to the evaluated pack but not
  identical to it (see the status note above).
- The translator loads the pack automatically at the next start (`EXTRA_PACKS_ROOT`, default
  `../../datasets/packs`), and the popup's *Language pack* list then offers it.

## 6. Recognizer evaluation

Two sign recognizers trained on human signers (not on the avatar) are published in the
[`models-v2.0` release](https://github.com/samir-tmlk/Youtube4All/releases/tag/models-v2.0), with their
metrics and licenses.

```bash
mkdir -p datasets/models && cd datasets/models
BASE=https://github.com/samir-tmlk/Youtube4All/releases/download/models-v2.0
curl -LO $BASE/sign_recognizer_human_gislr.onnx -LO $BASE/sign_recognizer_human_gislr_labels.json
cd ../../tools/motion-pipeline
uv sync --extra recognition
```

**Fast check on the clip data** (forward kinematics, no rendering):

```bash
uv run python -m motion_pipeline.recognition.evaluate_pack \
  --pack-dir ../../packs/asl-starter \
  --model-path ../../datasets/models/sign_recognizer_human_gislr.onnx \
  --labels-path ../../datasets/models/sign_recognizer_human_gislr_labels.json \
  --output-md ../../datasets/eval_starter.md --output-json ../../datasets/eval_starter.json
```

Expected on `main` (2026-12-21): Top-1 55.4 %, Top-5 83.1 % on 249 in-vocabulary signs. The release notes
give 55.8 % / 83.5 %, measured before a later clip fix (1 sign of difference).

**Main metric: rendered avatar videos.** Record the avatar (section 7) with `--view webcam`, then:

```bash
uv sync --extra recognition --extra mediapipe
curl -L -o ../../datasets/models/holistic_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task
uv run python -m motion_pipeline.recognition.evaluate_videos \
  --model-path ../../datasets/models/sign_recognizer_human_gislr.onnx \
  --labels-path ../../datasets/models/sign_recognizer_human_gislr_labels.json \
  --video-dir <capture folder> --holistic-model ../../datasets/models/holistic_landmarker.task \
  --max-width 320 --frame-stride 2 --output-json ../../datasets/eval_videos.json
```

Recognizer scores are a proxy for readability, not a judgement by ASL signers.

## 7. Recording avatar videos

Useful for stimuli in a study with signers, or for the video evaluation above. It needs Chrome and ffmpeg.

```bash
cd packages/extension
npm run capture -- --signs HELLO,WATER --out ~/captures/starter
npm run capture -- --signs HELLO,WATER --view webcam --out ~/captures/webcam   # hands at rest out of frame
npm run capture -- --score score.json --out ~/captures/sentence                # one continuous phrase
```

Each run writes one `.mp4` per sign (or one for a whole score) and a `manifest.json` with the exact sign times.
`--pack asl-citizen-local` works once you have rebuilt that pack. See `packages/extension/README.md`
(*Avatar capture*) for all options.

## 8. Test suites

```bash
npm run validate:contracts
npm --workspace packages/extension test
cd services/translator-api && uv sync --dev && uv run pytest && uv run ruff check .
cd ../../tools/motion-pipeline && uv sync --dev --extra popsign && uv run pytest
```

## Data availability

| Asset | Where | License |
| :--- | :--- | :--- |
| Source code | this repo | MIT |
| Starter sign pack (291 signs) | `packs/asl-starter` | CC BY 4.0 (see `ATTRIBUTION.md`) |
| Avatars `woman-b` (default), `woman-a`, `man-a` | `packs/asl-starter/avatars` | Apache-2.0 (Meta Momentum Human Rig, modified) |
| Evaluation reports | `evals/` | MIT |
| Recognizer models | [`models-v2.0` release](https://github.com/samir-tmlk/Youtube4All/releases/tag/models-v2.0) | see the release notes for each model |
| 2,349-sign ASL Citizen pack | not distributed; rebuild with section 5 | ASL Citizen terms (non-commercial research) |
| Signs made with SAM 3D Body and WiLoR | not distributed; rebuild with [`signs-from-video`](../tools/motion-pipeline/signs-from-video/README.md) | ASL Citizen terms, and the terms of WiLoR and MANO (non-commercial) |

## Feedback and contact

Open an issue on GitHub. Reports from Deaf signers about which signs or sentences are hard to read
are the most useful feedback for this project.
