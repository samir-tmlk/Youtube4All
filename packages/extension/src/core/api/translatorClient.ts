/**
 * HTTP client for the Translator API (docs/API_CONTRACT.md v1.0).
 *
 * Runs in the extension service worker (extension origin + host permissions),
 * which avoids page-origin CORS and Private/Local Network Access prompts when
 * talking to a backend on 127.0.0.1 from https://www.youtube.com.
 */

import type {
  ByokOverrideHeaders,
  HealthResponse,
  LlmMode,
  PackManifest,
  PacksListResponse,
  SignClip,
  SignScore,
  SseDonePayload,
  SseErrorPayload,
  TranslateStreamRequest,
} from "@youtube4all/sign-dsl";
import { SseParser } from "./sse";

export const DEFAULT_BACKEND_URL = "http://127.0.0.1:8787";

export interface LlmOverrides {
  /** "server" keeps the backend's own LLM_MODE (no header sent). */
  mode: "server" | LlmMode;
  baseUrl?: string;
  model?: string;
  apiKey?: string;
}

/** Builds the optional BYOK / mode override headers; empty values are omitted. */
export function buildLlmHeaders(o: LlmOverrides | undefined): ByokOverrideHeaders {
  const h: ByokOverrideHeaders = {};
  if (!o) return h;
  if (o.mode === "local" || o.mode === "online") h["X-LLM-Mode"] = o.mode;
  if (o.baseUrl?.trim()) h["X-LLM-Base-Url"] = o.baseUrl.trim();
  if (o.model?.trim()) h["X-LLM-Model"] = o.model.trim();
  if (o.apiKey?.trim()) h["X-LLM-Api-Key"] = o.apiKey.trim();
  return h;
}

export interface TranslateHandlers {
  onScore(score: SignScore): void;
  onError?(err: SseErrorPayload): void;
  onDone?(done: SseDonePayload): void;
}

export interface ClientConfig {
  baseUrl: string;
  llm?: LlmOverrides;
  fetch?: typeof fetch;
}

export class TranslatorHttpError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "TranslatorHttpError";
  }
}

function joinUrl(base: string, path: string): string {
  return `${base.replace(/\/+$/, "")}${path}`;
}

/** Minimal structural check before handing a score to the engine. */
export function isSignScore(v: unknown): v is SignScore {
  if (!v || typeof v !== "object") return false;
  const s = v as Partial<SignScore>;
  return (
    s.version === "1.0" &&
    typeof s.cue_id === "string" &&
    typeof s.cue_start_ms === "number" &&
    typeof s.cue_end_ms === "number" &&
    Array.isArray(s.clauses) &&
    s.clauses.every((c) => c && typeof c === "object" && Array.isArray(c.tokens) && !!c.non_manual)
  );
}

/**
 * POST /v1/translate/stream and dispatch `score` / `error` / `done` events.
 * Resolves with the `done` payload (or null if the stream ended without one).
 */
export async function streamTranslate(
  request: TranslateStreamRequest,
  config: ClientConfig,
  handlers: TranslateHandlers,
  signal?: AbortSignal,
): Promise<SseDonePayload | null> {
  const doFetch = config.fetch ?? fetch;
  const res = await doFetch(joinUrl(config.baseUrl, "/v1/translate/stream"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
      ...buildLlmHeaders(config.llm),
    },
    body: JSON.stringify(request),
    signal,
  });
  if (!res.ok) {
    throw new TranslatorHttpError(`translate/stream failed with HTTP ${res.status}`, res.status);
  }
  if (!res.body) throw new TranslatorHttpError("translate/stream returned no body", res.status);

  const parser = new SseParser();
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let done: SseDonePayload | null = null;

  const handle = (event: string, data: string) => {
    let payload: unknown;
    try {
      payload = JSON.parse(data);
    } catch {
      handlers.onError?.({ code: "INVALID_JSON", message: `Unparseable '${event}' event payload` });
      return;
    }
    if (event === "score") {
      if (isSignScore(payload)) handlers.onScore(payload);
      else handlers.onError?.({ code: "INVALID_SCORE", message: "Score failed structural validation" });
    } else if (event === "error") {
      handlers.onError?.(payload as SseErrorPayload);
    } else if (event === "done") {
      done = payload as SseDonePayload;
      handlers.onDone?.(done);
    }
  };

  try {
    for (;;) {
      const { value, done: finished } = await reader.read();
      if (finished) break;
      for (const msg of parser.feed(value)) handle(msg.event, msg.data);
    }
    for (const msg of parser.end()) handle(msg.event, msg.data);
  } finally {
    reader.releaseLock();
  }
  return done;
}

async function getJson<T>(
  config: ClientConfig,
  path: string,
  signal?: AbortSignal,
  extraHeaders: Record<string, string> = {},
): Promise<T> {
  const doFetch = config.fetch ?? fetch;
  const res = await doFetch(joinUrl(config.baseUrl, path), {
    headers: { Accept: "application/json", ...extraHeaders },
    signal,
  });
  if (!res.ok) throw new TranslatorHttpError(`GET ${path} failed with HTTP ${res.status}`, res.status);
  return (await res.json()) as T;
}

/**
 * GET /health. The LLM override headers (mode, base URL, model — never the
 * API key) are sent so `llm_reachable` / `active_model` describe the user's
 * own BYOK model, not the server default.
 */
export function getHealth(config: ClientConfig, signal?: AbortSignal): Promise<HealthResponse> {
  const { "X-LLM-Api-Key": _key, ...headers } = buildLlmHeaders(config.llm);
  return getJson(config, "/health", signal, headers);
}

export function listPacks(config: ClientConfig, signal?: AbortSignal): Promise<PacksListResponse> {
  return getJson(config, "/v1/packs", signal);
}

export function getPackManifest(config: ClientConfig, packId: string, signal?: AbortSignal): Promise<PackManifest> {
  return getJson(config, `/v1/packs/${encodeURIComponent(packId)}/manifest`, signal);
}

const REVISION_RE = /^[A-Za-z0-9._-]{1,64}$/;

/**
 * Pack manifest plus its content revision: the API's `X-Pack-Revision` header
 * (a hash over the manifest and every clip), or null when absent/invalid.
 * `manifest.version` is the frozen DSL schema version ("1.0"), so it cannot
 * signal clip content changes on its own.
 */
export async function getPackManifestWithRevision(
  config: ClientConfig,
  packId: string,
  signal?: AbortSignal,
): Promise<{ manifest: PackManifest; revision: string | null }> {
  const path = `/v1/packs/${encodeURIComponent(packId)}/manifest`;
  const doFetch = config.fetch ?? fetch;
  const res = await doFetch(joinUrl(config.baseUrl, path), { headers: { Accept: "application/json" }, signal });
  if (!res.ok) throw new TranslatorHttpError(`GET ${path} failed with HTTP ${res.status}`, res.status);
  const header = res.headers.get("X-Pack-Revision")?.trim() ?? "";
  return { manifest: (await res.json()) as PackManifest, revision: REVISION_RE.test(header) ? header : null };
}

/**
 * GET a sign clip. Passing the pack `version` requests the immutable,
 * version-pinned URL (`?v=`), which the API serves with long-lived caching.
 */
export function getSignClip(
  config: ClientConfig,
  packId: string,
  signId: string,
  signal?: AbortSignal,
  version?: string,
): Promise<SignClip> {
  const query = version ? `?v=${encodeURIComponent(version)}` : "";
  return getJson(
    config,
    `/v1/packs/${encodeURIComponent(packId)}/clips/${encodeURIComponent(signId)}${query}`,
    signal,
  );
}
