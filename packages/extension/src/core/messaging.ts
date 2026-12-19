/**
 * Message protocol between content scripts / extension pages and the
 * background service worker.
 */

import type {
  HealthResponse,
  PackSummary,
  SignClip,
  SignScore,
  SseDonePayload,
  SseErrorPayload,
  TranslateStreamRequest,
} from "@youtube4all/sign-dsl";
import type { TranslationMode } from "./settings";

/** Long-lived port used for one streaming translation request. */
export const TRANSLATE_PORT = "youtube4all.translate";

export type TranslatePortRequest = { type: "start"; request: TranslateStreamRequest };

export type TranslatePortEvent =
  | { type: "score"; score: SignScore }
  | { type: "error"; error: SseErrorPayload }
  | { type: "done"; done: SseDonePayload | null }
  | { type: "fatal"; message: string };

export type RuntimeRequest =
  | { type: "youtube4all.getClip"; packId: string; signId: string }
  | { type: "youtube4all.health" }
  | { type: "youtube4all.listPacks" }
  | { type: "youtube4all.prefetchPack"; packId: string }
  | { type: "youtube4all.cacheStats" }
  | { type: "youtube4all.clearCache" }
  | { type: "youtube4all.testLlm" };

export type GetClipResponse = { ok: true; clip: SignClip } | { ok: false; error: string };

export type HealthResult =
  | { ok: true; mode: TranslationMode; health: HealthResponse | null }
  | { ok: false; mode: TranslationMode; error: string };

export type ListPacksResult = { ok: true; packs: PackSummary[] } | { ok: false; error: string };

export interface LlmTestReport {
  /** True when the probe was translated by the LLM (not the lexicon fallback). */
  ok: boolean;
  /** One-line verdict for the UI. */
  summary: string;
  mode: string;
  model: string;
  baseUrl: string;
  /** `llm_reachable` for these exact overrides after the probe (null if unknown). */
  reachable: boolean | null;
  scores: number;
  errors: Array<{ code: string; message: string }>;
  elapsedMs: number;
}

export type LlmTestResult = ({ ok: true } & { report: LlmTestReport }) | { ok: false; error: string };

export type CacheStatsResult =
  | { ok: true; memory: number; persisted: number; packVersions: Record<string, string> }
  | { ok: false; error: string };

export function isRuntimeRequest(v: unknown): v is RuntimeRequest {
  if (!v || typeof v !== "object") return false;
  const m = v as { type?: unknown; packId?: unknown; signId?: unknown };
  switch (m.type) {
    case "youtube4all.health":
    case "youtube4all.listPacks":
    case "youtube4all.cacheStats":
    case "youtube4all.clearCache":
    case "youtube4all.testLlm":
      return true;
    case "youtube4all.prefetchPack":
      return typeof m.packId === "string";
    case "youtube4all.getClip":
      return typeof m.packId === "string" && typeof m.signId === "string";
    default:
      return false;
  }
}

/** Message sent from extension pages (side panel) to the YouTube content script. */
export const DEBUG_SNAPSHOT_REQUEST = "youtube4all.debugSnapshot";

export function isDebugSnapshotRequest(v: unknown): v is { type: typeof DEBUG_SNAPSHOT_REQUEST; windowMs?: number } {
  return !!v && typeof v === "object" && (v as { type?: unknown }).type === DEBUG_SNAPSHOT_REQUEST;
}
