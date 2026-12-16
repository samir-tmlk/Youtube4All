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
  BYOK (`X-LLM-Base-Url`, `X-LLM-Model`, `X-LLM-Api-Key`), skin picker, custom VRM URL,
  interpolation, caption language, and a button that opens the side panel.
- **Side Panel** — the same settings plus:
  - a live **gloss debugger** for the active tab: current gloss/letter, the source caption,
    non-manual markers, a timeline around the playhead, and per-sign locus, hand and played
    clip window (`contract` stroke, `detected` bookends or `full` clip);
  - backend health, including `llm_reachable`;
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
| `npm run verify` | All of the above |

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
        ├─ ClipStore ──sendMessage──▶ background: memory LRU → IndexedDB → GET clip?v=<pack.version>
        ├─ MotionScheduler (pure: sample(t) -> Pose)
        │    clip sampler (SLERP / Hermite) · fingerspeller · non-manuals · loci
        │    coarticulation · torso-avoidance arcs · handedness mirroring
        └─ AvatarStage ─ AvatarRenderer (three.js) ─ ExpressionMapper (ARKit 52 -> VRM 1.0)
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
- **Spatial loci** use closed-form two-bone IK:
  - the elbow angle comes from the law of cosines, about the arm-plane hinge;
  - a shortest-arc shoulder aim follows;
  - the hand's world orientation is preserved;
  - elbow flexion is limited to 150°, reach is clamped, and targets are projected out of the
    torso.
- **Signing space:** after loci, palms are softly limited (a C1-continuous knee) to the ASL
  signing space. Lateral excess becomes forward reach, through the IK.
- **Framing:** the camera distance is solved in closed form from the FOV and aspect ratio so
  the signing-space box always fits, at any overlay size. The box is scaled to the avatar
  and recomputed on resize.

### Clip delivery (live mode)
- The service worker fetches the pack manifest (for the version and sign list, with a 10 min
  TTL), then serves clips from a memory LRU, then from IndexedDB, then from the network.
- Clips are fetched from the immutable URL `/v1/packs/{pack}/clips/{sign}?v=<version>`.
- Concurrent requests are deduplicated.
- Signs missing from the manifest are rejected without a network round-trip, and are
  fingerspelled instead.
- A new pack version evicts older persisted clips. The store is bounded at 4000 clips (LRU).

### Skins
`packs/asl-starter/avatars/skins.json` declares skins; every file in that directory is
copied to `avatars/` in the bundle. The default procedural mannequin (CC0) needs no assets.
See `packs/asl-starter/avatars/README.md` to add open-licensed VRM files.

## Testing
163 unit tests cover:
- **Math & motion:** quaternion math, clip sampling, kinematics plus golden-pose parity with
  the shared conventions, all 36 handshapes, scheduler continuity (1 ms sampling), torso
  avoidance, non-manuals, handedness.
- **Strokes & IK:** stroke windows, including detection on all 64 starter-pack clips, and
  two-bone IK (reach, joint limits, the straight-arm singularity, orientation preservation,
  loci), and the signing-space envelope (all 64 clips × 5 loci stay bounded under the
  18 rad/s QC speed limit, and every palm and elbow projects on screen at aspect ratios
  0.5–1.78, and the rendered mannequin, fingertips included, stays in frame even for a
  stiff T-pose clip).
- **Avatar:** the expression mapper and the skin registry.
- **Network & cache:** SSE framing (arbitrary chunk splits, CRLF), the translator client, and
  the IndexedDB clip cache with versioning, LRU, deduplication and manifest TTL.
- **Mock mode:** the mock translator, validated with Ajv against the frozen JSON Schemas and
  the contract's timing invariants.
- **Captions:** timedtext parsing, the MAIN-world hook, and the caption bridge (replay,
  activation and restore, track choice, error statuses).
- **UI:** the Shadow DOM overlay, the video clock, the translation queue, settings
  sanitization, and the side-panel debugger and health views (rendering is XSS-safe).

## Backlog (Track A)
- VRM meta license display.
- Optional host permissions for remote backends.
- "Sign Studio" clip/skin previewer and Chrome Web Store packaging (CP3).
