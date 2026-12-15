/**
 * Message protocol between content scripts / extension pages and the
 * background service worker.
 */

import type {
  HealthResponse,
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
  | { type: "youtube4all.health" };

export type GetClipResponse = { ok: true; clip: SignClip } | { ok: false; error: string };

export type HealthResult =
  | { ok: true; mode: TranslationMode; health: HealthResponse | null }
  | { ok: false; mode: TranslationMode; error: string };

export function isRuntimeRequest(v: unknown): v is RuntimeRequest {
  if (!v || typeof v !== "object") return false;
  const m = v as { type?: unknown; packId?: unknown; signId?: unknown };
  if (m.type === "youtube4all.health") return true;
  return m.type === "youtube4all.getClip" && typeof m.packId === "string" && typeof m.signId === "string";
}
