# packages/extension — Chrome Extension (MV3) & 3D VRM Engine

**Owner:** Track A (Claude) — worktree `.worktrees/frontend`

A Manifest V3 extension (WXT + Vite + TypeScript, 100 % locally bundled, no remote code)
that captures YouTube captions, translates them into `SignScore`s (mock fixtures or the
Translator API over SSE) and performs them with a Three.js / `@pixiv/three-vrm` avatar in a
draggable Shadow DOM overlay on the player.

## Quick start

```bash
npm install                                    # from the repo root (workspaces)
npm --workspace packages/extension run verify  # typecheck + unit tests + build
```

Load `packages/extension/dist/chrome-mv3` via `chrome://extensions` → *Load unpacked*.
Open any YouTube video with captions: the avatar appears in the top-right corner of the
player. **Mock Mode is the default**, so no backend is needed.

- **Popup** — avatar on/off, Mock vs Live, backend URL, LLM mode (`X-LLM-Mode`), optional
  BYOK (`X-LLM-Base-Url`, `X-LLM-Model`, `X-LLM-Api-Key`) with provider presets (Gemini
  OpenAI-compatible, OpenAI, Groq, local Ollama) and warnings for retired model ids or missing
  keys, skin picker, custom VRM URL, interpolation, caption language, switches for each part
  of the overlay (title bar, status, sign name, caption text, face close-up, background), and
  a button that opens the side panel.
- **Side Panel** — the same settings plus:
  - a live **gloss debugger** for the active tab: current gloss/letter, the source caption,
    non-manual markers, a timeline around the playhead, and per-sign locus, hand and played
    clip window (`contract` stroke, `detected` bookends or `full` clip);
  - backend health, including `llm_reachable` for *your* LLM overrides (mode, base URL and
    model are sent to `/health`; the key never is);
  - **Test LLM**: translates a two-cue probe with your overrides, then reports whether the
    LLM translated it, an explicit error (e.g. `MISSING_API_KEY`), or a silent fallback to
    the lexicon translator (bad key, retired model id). In live mode the overlay badge also
    shows "· lexicon only" while your model is unreachable;
  - clip-cache statistics with a "Clear cache" action.

  It polls the content script only while it is visible.
- **Playground** (`/playground.html`, linked from the popup) — the complete pipeline on a
  simulated video clock with editable captions, a gloss timeline, play/pause/seek/rate.

| Script | Purpose |
| :--- | :--- |
| `npm run dev` | WXT dev mode with hot reload |
| `npm run build` | Production build to `dist/chrome-mv3` |
| `npm test` | Vitest unit tests (node + happy-dom) |
| `npm run typecheck` | `tsc --noEmit` over sources and tests |
| `npm run studio` | Sign Studio dev server |
| `npm run studio:build` | Static Sign Studio site in `dist/studio` (preview it with `npm run studio:preview`) |
| `npm run capture -- --signs HELLO,WATER` | Records the avatar to clean videos with exact sign times (see [Avatar capture](#avatar-capture)) |
| `npm run verify` | Typecheck, tests, and both builds |

## Architecture

```
YouTube page
 ├─ youtube-main.content.ts (MAIN world, document_start)
 │    caption bridge: hooks fetch/XHR /api/timedtext, buffers tracks,
 │    replays them / activates a track via the player ◀─request─┐
 │                                     ──postMessage (track)──┐ │
 └─ youtube.content.ts (isolated world)                       ▼ │
      YoutubeSignController ── timedtext.ts parsers (json3 / srv3 / srv1 / VTT)
        │                   └─ DomCaptionObserver (fallback: .ytp-caption-segment)
        ├─ TranslationQueue ──Port──▶ background.ts ─▶ TranslationService
        │    (lookahead batches,                       ├─ Mock: fixtures + glossifier
        │     seek-aware, retries)                     └─ Live: SSE client + BYOK headers
        ├─ ClipStore ──sendMessage──▶ background: memory LRU → IndexedDB → GET clip?v=<version+revision>
        ├─ MotionScheduler (pure: sample(t) -> Pose)
        │    clip sampler (SLERP / Hermite) · fingerspeller · non-manuals · loci
        │    coarticulation · torso-avoidance arcs · handedness mirroring
        └─ AvatarStage ─ AvatarRenderer (three.js) ─ ExpressionMapper (ARKit 52 -> VRM 1.0)
             ├─ face close-up inset (second camera, top-right corner)
             └─ SkinRegistry: procedural mannequin | VRM 1.0 (bundled or by URL)
           inside SignOverlay (Shadow DOM in #movie_player) synced by VideoClock
```

### Captions on live YouTube
- YouTube gates timedtext behind a proof-of-origin token: a direct `baseUrl` fetch returns
  `200` with an empty body. Only the player's own requests (which carry `pot`) deliver cues,
  so the extension never fetches captions itself.
- The MAIN-world bridge captures every timedtext response and buffers it per video. When
  the isolated controller asks for the current video, the bridge replays a buffered track.
  Otherwise (CC off) it selects the preferred track through the player API (manual over
  ASR, then auto-translation), lets the player fetch it, then restores the user's CC state.
- The controller retries the request while no track is installed and shows explicit
  statuses ("no captions on this video", "captions unavailable · turn on CC").
- Shorts (`/shorts/`) are out of scope.

Translation runs in the service worker (extension origin + host permissions), which avoids
page-origin CORS and Local Network Access prompts when YouTube talks to `127.0.0.1`.

### Engine conventions
- Poses are local rotations in **VRM 1.0 normalized humanoid space** (identity rest = T-pose,
  model faces +Z, character's left is +X), exactly what `.signclip.json` specifies.
  `src/core/engine/kinematics.ts` runs forward kinematics on a canonical skeleton for
  torso avoidance and tests; a test cross-checks it against three.js.
- `MotionScheduler.sample(t)` is a pure function of the loaded scores and video time, so
  play/pause/seek/playbackRate need no special handling.
- Expressions are emitted with ARKit names; avatars with all 52 ("perfect sync") get them
  directly, others fall back to VRM 1.0 presets (`surprised`, `aa`, `happy`, ...).
- Signs whose clip is missing are fingerspelled from their gloss (graceful fallback).
- Skeleton proportions, the torso box and per-side axes are **loaded from the shared
  `packages/sign-dsl/conventions/vrm1_canonical.json`**, the same file Track B's QC uses.
  Golden-pose parity tests keep both tracks honest.
- **Stroke windows:** the engine plays only each clip's lexical stroke.
  - It uses `SignClip.stroke` when present. Otherwise it detects rest-pose bookends with
    forward kinematics, falling back to the whole clip.
  - Preparation is synthesized in the gap *before* the token, so the stroke onset lands on
    `start_ms`.
  - Gaps up to 400 ms become one coarticulated movement.
  - Preparation and rest return are scaled by palm travel (1.5 m/s average, 300–650 ms,
    within the gap), so long trips such as rest to forehead never whip.
- **Spatial loci** use closed-form two-bone IK:
  - the elbow angle comes from the law of cosines, about the arm-plane hinge;
  - a shortest-arc shoulder aim follows;
  - the hand's world orientation is preserved;
  - elbow flexion is limited to 150° and reach saturates smoothly in the last 6 cm;
  - limits only bound *changes*: a zero offset returns the pose unchanged, so mocap arms that
    are already straighter or more bent than the limits never snap when the solver engages.
- **Torso contact:** a smooth push field (full inside the torso box, feathered over 10 cm
  outside it) moves palms forward through the IK. It is continuous, so hands sliding across
  the chest edge never pop.
  The box is rounded off to the shape measured on the realistic avatar (`chestCurve`): fully for
  forearms, which pass beside the chest when a hand touches it, and partly for hands.
- **Contact points (trial, not in the pack):** `node scripts/contact-points.mjs --out DIR` solves signs
  that touch the face or chest for a point on the hand and a point on a polygon of the body, for as
  long as they touch and with the hand facing as recorded (after McDonald et al. 2002).
  A sign is only changed when contact, depth, direction and speed are all within
  limits. What touches where still needs a check by a fluent signer.
- **Signs written in code:** `node scripts/coded-signs.mjs [--signs I,YOU]` writes 40 of the 42 `procedural`
  signs of the pack (not CODE and LOVE). `scripts/coded-signs/signs.ts` describes each one: handshape,
  where the fingers point, where the palm faces, and which point of the hand goes where. The solver finds
  the arms on the realistic avatar and stops hands where they touch. It prints how far each hand is from
  its target, the wrist bend and any overlap. It writes clips without mouthing: run `youtube4all-add-mouthing`
  on them afterwards (`tools/motion-pipeline`). No fluent signer has checked these signs yet.
- **Signing space:** after loci, palms are softly limited (a C1-continuous knee) to the ASL
  signing space. Lateral excess becomes forward reach, through the IK.
- **Framing:** the camera distance is solved in closed form from the FOV and aspect ratio so
  the signing-space box always fits, at any overlay size. It is fitted at the nearest depth
  hands reach (perspective enlarges forward hands), scaled to the avatar and recomputed on
  resize.
- **Face:** a picture-in-picture close-up of the face in the top-right corner (the signer's
  non-dominant side above the shoulder; palms enter it in < 0.05% of stroke frames) keeps
  eyebrows and mouth morphemes legible. The mannequin has bold brows with ~2 cm of travel, an
  open-mouth cavity ("cha"), pressed lips ("mm") and a round pucker ("oo").
- **Fingerspelling:** letters are described by what must touch what (`scripts/alphabet/letters.ts`);
  `npm run solve:alphabet` finds the joint angles on the avatar's measured hand, the arm pose for
  each way of holding it, and a route between every two letters on which no finger passes through
  another, and writes them to `src/core/engine/alphabet.ts`. At run time a letter starts forming
  before its turn, fingers that open lead those that close, J and Z get twice the time of other
  letters, and the last letter stays longer. Big motions are damped when letters get shorter
  than ~220 ms, so tight cues do not jitter.

### Clip delivery (live mode)
- The service worker fetches the pack manifest (for the version and sign list, with a 10 min
  TTL), then serves clips from a memory LRU, then from IndexedDB, then from the network.
- The cache version is `<manifest.version>+<X-Pack-Revision>`: the API's content hash over the
  manifest and every clip. `manifest.version` is the frozen schema version and cannot signal
  clip changes on its own.
- Clips are fetched from the immutable URL `/v1/packs/{pack}/clips/{sign}?v=<that version>`.
- Concurrent requests are deduplicated.
- Signs missing from the manifest are rejected without a network round-trip, and are
  fingerspelled instead.
- A new pack version or revision evicts older persisted clips. The store is bounded at 4000
  clips (LRU).

### Skins
`packs/asl-starter/avatars/skins.json` declares skins; every file in that directory is
copied to `avatars/` in the bundle. New installs show the realistic avatar (`woman-b`); the
built-in procedural mannequin (CC0) needs no assets and is the fallback when a skin fails to load.
See `packs/asl-starter/avatars/README.md` to add open-licensed VRM files.

## Sign Studio
`src/studio` is a static web page (no extension, backend or API key) for browsing every sign of
the pack with the same engine as the overlay:
- search by gloss or English word; words without a sign can be fingerspelled;
- play, loop, slow down to 0.1×, step frame by frame and turn the avatar;
- a hand-speed timeline that shades the sign and marks stretches without hand tracking;
- recording checks: hand tracking (problem below 50 %, check below 80 %), length (250 ms to 3 s)
  and joint speed (18 rad/s, the pipeline's QC limit). They describe the recording, not
  whether the ASL is correct.

`vite.studio.config.ts` builds it into `dist/studio` with relative URLs, so it can be hosted under
a sub-path. Only clips that are committed to git and licensed CC0-1.0 or CC-BY-4.0 are published.

## Avatar capture
`npm run capture` records the avatar to `.mp4` on a plain background with a fixed camera, for example
to test whether a sign recognizer trained on people understands her. It uses the same motion engine and
pacing as the overlay, drawn frame by frame, so a slow computer drops no frames and the same command gives
the same video. It needs Google Chrome (or `CHROME=path`) and `ffmpeg`.

```bash
npm run capture -- --signs HELLO,WATER --out ~/captures/starter        # one video per sign
npm run capture -- --pack asl-citizen-local --signs-file signs.txt --out ~/captures/citizen
npm run capture -- --score score.json --out ~/captures/sentence        # one SignScore or an array of them
```

Other options: `--all`, `--fps` (30), `--size` (720x720), `--avatar` (woman-a), `--background` (#8f969e) and
`--view webcam`. The last one leaves out the bottom fifth of the picture, so that her resting hands are out of
sight as in most webcam recordings. Use it when videos are trimmed to the part where a hand is tracked:
in the full view her hands are always tracked and nothing would be trimmed.
`manifest.json` in the output folder holds the ground truth, in ms from the first video frame:
- sign mode: `signs[]` with `sign_id`, `file`, `frames`, `duration_ms`, `fps`, `stroke: { start_ms, end_ms }`, `dominant_hand`;
- score mode: `file`, `frames`, `duration_ms` and `tokens[]` with `kind`, `sign_id` or `text`, `start_ms`, `end_ms`,
  `cue_id`, `dominant_hand`, `locus`. A sign without a clip is listed as `fingerspell`, because that is what she does.

Videos made from a non-commercial pack fall under that pack's licence: never commit or publish them.

## Testing
Unit tests cover:
- **Math & motion:** quaternion math, clip sampling, kinematics plus golden-pose parity with
  the shared conventions, all 36 handshapes, scheduler continuity (1 ms sampling), torso
  avoidance, non-manuals, handedness.
- **Strokes & IK:** stroke windows (FK bookend cross-check on every procedural clip; mocap
  clips play their authored stroke, or the full clip when it is missing) and two-bone IK
  (reach, joint limits, the straight-arm singularity, orientation preservation, loci).
- **Whole pack (292 clips, incl. 249 PopSign mocap) × 5 loci:** palms stay in the signing
  space and under 5 m/s, joints stay under the 18 rad/s QC limit at `center`, and the
  rendered mannequin, fingertips included, stays in frame at aspect ratios 0.6–1.78, even for
  a stiff T-pose clip. The torso push is continuous across the box edges.
- **Fingerspelling:** the hand model against the avatar file, the contacts and palm direction of
  each letter, finger overlap in all 1,296 letter changes (under 7 mm), the paths of J and Z, how
  long letters stay clear, damping at tight tempo, and wrist/arm speed under 18 rad/s at 80 ms
  per letter.
- **Avatar:** the expression mapper, the skin registry, the expressive face rig and the face
  close-up inset (placement, aim, hands rarely behind it).
- **Network & cache:** SSE framing (arbitrary chunk splits, CRLF), the translator client, and
  the IndexedDB clip cache with versioning, `X-Pack-Revision` cache busting, LRU,
  deduplication and manifest TTL.
- **Mock mode:** the mock translator, validated with Ajv against the frozen JSON Schemas and
  the contract's timing invariants.
- **Captions:** timedtext parsing, the MAIN-world hook, and the caption bridge (replay,
  activation and restore, track choice, error statuses).
- **UI:** the Shadow DOM overlay, the video clock, the translation queue, settings
  sanitization, the side-panel debugger and health views (rendering is XSS-safe), BYOK
  presets, override-aware `/health`, and the Test LLM verdicts.

## Backlog (Track A)
- VRM meta license display; a bundled permissively licensed VRM 1.0 skin (needs a vetted
  CC0/MIT model, then `skins.json`).
- Optional host permissions for remote backends.
- Publish Sign Studio on GitHub Pages; Chrome Web Store packaging (CP3).
