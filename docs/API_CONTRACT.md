# Youtube4All — Frozen API Contract (v1.0)

This document defines the exact HTTP and Server-Sent Events (SSE) boundary between **Track A (`packages/extension`)** and **Track B (`services/translator-api`)**.

All request/response payloads strictly conform to the JSON Schemas in `packages/sign-dsl/schema/`.

---

## Base URL & CORS
- Default local backend URL: `http://127.0.0.1:8787`
- CORS allows `chrome-extension://*` (or pinned `ALLOWED_EXTENSION_IDS` in production) and `http://localhost:*` / `http://127.0.0.1:*`. Page origins such as `https://www.youtube.com` are NOT admitted (the extension talks to the backend from its service worker).

---

## Optional Client BYOK / Mode Override Headers
When `ALLOW_CLIENT_BYOK_OVERRIDE=true` on the server, the extension may pass per-request headers to toggle `local` vs `online` or supply a user API key without restarting the backend:

| Header | Example | Description |
| :--- | :--- | :--- |
| `X-LLM-Mode` | `local` \| `online` | Overrides server `LLM_MODE` for this request |
| `X-LLM-Base-Url` | `https://api.openai.com/v1` | Optional OpenAI-compatible base URL override |
| `X-LLM-Model` | `gpt-4.1-mini` | Optional model override |
| `X-LLM-Api-Key` | `sk-...` | Optional BYOK API key (never logged or persisted by backend) |

---

## Endpoints

### 1. `GET /health`
Health and active runtime capabilities check.

**Response `200 OK` (`application/json`):**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "llm_mode": "local",
  "active_model": "qwen3:8b",
  "llm_reachable": true,
  "default_pack_id": "asl-starter",
  "available_packs": ["asl-starter"]
}
```

---

### 2. `GET /v1/packs`
Lists all language packs loaded by the backend.

**Response `200 OK` (`application/json`):**
```json
{
  "packs": [
    {
      "pack_id": "asl-starter",
      "language": "ASL",
      "display_name": "ASL Starter Pack (CC-BY-4.0)",
      "version": "0.1.0",
      "sign_count": 2,
      "has_fingerspelling": true
    }
  ]
}
```

---

### 3. `GET /v1/packs/{pack_id}/manifest`
Returns the full `PackManifest` JSON conforming to `packages/sign-dsl/schema/pack_manifest.schema.json`.

**Errors:** `404 Not Found` if `pack_id` does not exist.

---

### 4. `GET /v1/packs/{pack_id}/clips/{sign_id}`
Returns the `.signclip.json` animation clip for a given `sign_id` (case-insensitive normalized to UPPER_SNAKE_CASE), conforming to `packages/sign-dsl/schema/sign_clip.schema.json`.

- **Caching:** Backend returns `ETag` and `Cache-Control: public, max-age=86400` (or `public, max-age=86400, immutable` when a version query parameter `?v=<pack.version>` is supplied) so the extension can cache clips indefinitely in IndexedDB.
- **Errors:** `404 Not Found` if `pack_id` or `sign_id` does not exist.

---

### 5. `POST /v1/translate/stream`
Translates a batch of YouTube caption cues into a stream of `SignScore` objects via **Server-Sent Events (`text/event-stream`)**.

**Request Body (`application/json`):**
```json
{
  "video_id": "dQw4w9WgXcQ",
  "pack_id": "asl-starter",
  "source_language": "en",
  "target_language": "ASL",
  "cues": [
    {
      "cue_id": "cue-0001",
      "start_ms": 1000,
      "end_ms": 3800,
      "text": "Hello! Do you want to build this project?"
    }
  ]
}
```

**Response `200 OK` (`text/event-stream`):**
Each SSE message uses standard `event:` + `data:` framing:

1. **`event: score`** — Emitted once per translated cue (or merged grammatical segment), in chronological order. `data` is a single-line JSON string conforming strictly to `packages/sign-dsl/schema/sign_score.schema.json`:
   ```text
   event: score
   data: {"version":"1.0","language":"ASL","cue_id":"cue-0001",...}

   ```
2. **`event: error`** — Emitted if a specific cue fails recoverable translation (extension falls back to fingerspelling or skips gracefully):
   ```text
   event: error
   data: {"cue_id":"cue-0002","code":"LLM_TIMEOUT","message":"Upstream model timed out"}

   ```
3. **`event: done`** — Final terminal event for the stream:
   ```text
   event: done
   data: {"translated_count":1,"error_count":0,"elapsed_ms":412}

   ```

---

## Timing & Fallback Invariants
1. Every token inside `clauses[].tokens[]` MUST satisfy `cue_start_ms <= start_ms < end_ms <= cue_end_ms` (or if the utterance needs slightly more time, end within `cue_end_ms + 400ms` max without overlapping the next cue).
2. **`start_ms` / `end_ms` vs `speed_scale`:** `start_ms` and `end_ms` are authoritative for playback scheduling. `speed_scale` is informational (the effective playback rate relative to the clip's natural duration); renderers MAY use it to compress holds before compressing the core lexical stroke.
3. **Stroke window (`SignClip.stroke`):** When present, `stroke: { start_ms, end_ms }` marks the core lexical stroke excluding rest-pose preparation/retraction bookends so renderers can synthesize smooth coarticulation transitions between adjacent signs. When omitted, the full clip duration is played.
4. Every token with `kind == "sign"` MUST reference a `sign_id` that exists in the requested `pack_id`'s manifest. Unknown words MUST use `kind == "fingerspell"`.
5. `non_manual` facial/head cues apply over the entire duration of their parent clause.
6. **Names (`is_name`, optional, additive):** a token with `is_name: true` carries the meaning and must not be lost: a proper name, place, brand, acronym or number (spelled, or a lexicon sign such as `AMERICA`). Translators SHOULD flag every such word, including in lowercase auto-generated captions, spell names in full when the pack has no sign for them, and never prune them. Renderers MUST NOT leave a flagged token out and SHOULD play it at its natural speed, taking any catch-up time from the other tokens. Omitted means `false`.
