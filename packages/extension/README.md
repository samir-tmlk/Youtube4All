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
  interpolation, caption language.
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
 │    hooks fetch/XHR /api/timedtext ──postMessage──┐
 └─ youtube.content.ts (isolated world)             ▼
      YoutubeSignController ── timedtext.ts parsers (json3 / srv3 / srv1 / VTT)
        │                   └─ DomCaptionObserver (fallback: .ytp-caption-segment)
        ├─ TranslationQueue ──Port──▶ background.ts ─▶ TranslationService
        │    (lookahead batches,                       ├─ Mock: fixtures + glossifier
        │     seek-aware, retries)                     └─ Live: SSE client + BYOK headers
        ├─ ClipStore ──sendMessage──▶ background (clip cache / mock clips)
        ├─ MotionScheduler (pure: sample(t) -> Pose)
        │    clip sampler (SLERP / Hermite) · fingerspeller · non-manuals · loci
        │    coarticulation · torso-avoidance arcs · handedness mirroring
        └─ AvatarStage ─ AvatarRenderer (three.js) ─ ExpressionMapper (ARKit 52 -> VRM 1.0)
             └─ SkinRegistry: procedural mannequin | VRM 1.0 (bundled or by URL)
           inside SignOverlay (Shadow DOM in #movie_player) synced by VideoClock
```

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

### Skins
`packs/asl-starter/avatars/skins.json` declares skins; every file in that directory is
copied to `avatars/` in the bundle. The default procedural mannequin (CC0) needs no assets.
See `packs/asl-starter/avatars/README.md` to add open-licensed VRM files.

## Testing
108 unit tests cover quaternion math, clip sampling, kinematics, all 36 handshapes,
scheduler continuity (1 ms sampling), torso avoidance, non-manuals, loci, handedness, the
expression mapper, the skin registry, SSE framing (arbitrary chunk splits, CRLF), the
translator client (headers, errors), the mock translator (validated with Ajv against the
**frozen** JSON Schemas plus the contract's timing invariants), timedtext parsing, the MAIN
world hook, the Shadow DOM overlay (drag/resize/event isolation), the video clock, the
translation queue (end-to-end in mock mode, seeks, live-cue retiming, back-off) and settings
sanitization.

## Known contract issue (needs a sync-checkpoint fix)
`packages/sign-dsl/fixtures/sample_sign_clip_hello.json` is authored in the legacy
**VRM 0.x axis convention** (avatar facing -Z). Read literally in VRM 1.0 normalized space
(as `sign_clip.schema.json` and `ts/index.ts` specify), its rest keyframe lifts the right
hand ~1.95 m high, above the head. Converting every quaternion with
`(x, y, z, w) -> (-x, y, -z, w)` yields a correct HELLO (hand at the side, then a salute from
the forehead outward).

- Mock Mode applies that conversion to this one fixture only
  (`HELLO_FIXTURE_NEEDS_VRM0_SHIM` in `src/core/mock/mockClips.ts`); live clips are used as-is.
- `tests/kinematics.test.ts` contains a tripwire that fails once the fixture is corrected,
  as a reminder to remove the shim.
- Proposed fix (Track B / frozen zone): negate the x and z components of every `q` in
  `sample_sign_clip_hello.json`, and have `tools/motion-pipeline` export VRM 1.0 (+Z facing)
  quaternions.

## CP2 backlog (Track A)
Analytical two-bone IK for loci, IndexedDB clip cache, Side Panel UI with a gloss debugger,
VRM meta license display, optional host permissions for remote backends.
