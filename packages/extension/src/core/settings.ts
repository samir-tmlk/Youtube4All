/**
 * Extension settings persisted in `storage.local` (never `storage.sync`, so
 * a BYOK API key never leaves the device through browser sync).
 */

import type { LlmOverrides } from "./api/translatorClient";
import { DEFAULT_BACKEND_URL } from "./api/translatorClient";
import type { InterpolationMode } from "./engine/clipSampler";
import { DEFAULT_PARTS, type OverlayParts, type RelRect, isValidRelRect } from "./overlay/overlay";

export type TranslationMode = "mock" | "live";

export interface ExtensionSettings {
  enabled: boolean;
  mode: TranslationMode;
  backendUrl: string;
  packId: string;
  llm: LlmOverrides;
  skinId: string;
  /** Optional user-provided VRM URL, registered as the "custom" skin. */
  customVrmUrl: string;
  interpolation: InterpolationMode;
  overlayRect: RelRect | null;
  overlayParts: OverlayParts;
  /** Preferred caption language for proactive track capture (ISO 639-1). */
  captionLang: string;
  /** Picture-in-picture face close-up so non-manual markers stay legible. */
  faceCloseUp: boolean;
}

export const PACK_ID_RE = /^[a-z0-9-]+$/;

export const SETTINGS_KEY = "youtube4all.settings";

export const DEFAULT_SETTINGS: Readonly<ExtensionSettings> = Object.freeze<ExtensionSettings>({
  enabled: true,
  mode: "mock",
  backendUrl: DEFAULT_BACKEND_URL,
  packId: "asl-starter",
  llm: { mode: "server", baseUrl: "", model: "", apiKey: "" },
  // The registry falls back to the built-in mannequin if this file cannot be loaded.
  skinId: "woman-a",
  customVrmUrl: "",
  interpolation: "hermite",
  overlayRect: null,
  overlayParts: DEFAULT_PARTS,
  captionLang: "en",
  faceCloseUp: true,
});

function str(v: unknown, fallback: string, max = 2048): string {
  return typeof v === "string" && v.length <= max ? v : fallback;
}

function httpUrl(v: unknown, fallback: string): string {
  if (typeof v !== "string") return fallback;
  try {
    const u = new URL(v);
    return u.protocol === "http:" || u.protocol === "https:" ? v.replace(/\/+$/, "") : fallback;
  } catch {
    return fallback;
  }
}

function overlayParts(v: unknown): OverlayParts {
  const raw = (v && typeof v === "object" ? v : {}) as Record<string, unknown>;
  const parts = { ...DEFAULT_PARTS };
  for (const key of Object.keys(parts) as (keyof OverlayParts)[]) {
    if (typeof raw[key] === "boolean") parts[key] = raw[key];
  }
  return parts;
}

/** Merges untrusted stored data over the defaults, dropping invalid fields. */
export function sanitizeSettings(raw: unknown): ExtensionSettings {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const llmRaw = (r.llm && typeof r.llm === "object" ? r.llm : {}) as Record<string, unknown>;
  const llmMode = llmRaw.mode === "local" || llmRaw.mode === "online" ? llmRaw.mode : "server";
  return {
    enabled: typeof r.enabled === "boolean" ? r.enabled : DEFAULT_SETTINGS.enabled,
    mode: r.mode === "live" ? "live" : "mock",
    backendUrl: httpUrl(r.backendUrl, DEFAULT_SETTINGS.backendUrl),
    packId: typeof r.packId === "string" && PACK_ID_RE.test(r.packId) ? r.packId : DEFAULT_SETTINGS.packId,
    llm: {
      mode: llmMode,
      baseUrl: str(llmRaw.baseUrl, ""),
      model: str(llmRaw.model, "", 256),
      apiKey: str(llmRaw.apiKey, "", 512),
    },
    skinId: typeof r.skinId === "string" && /^[a-z0-9][a-z0-9-_]*$/.test(r.skinId) ? r.skinId : DEFAULT_SETTINGS.skinId,
    customVrmUrl: r.customVrmUrl === "" ? "" : httpUrl(r.customVrmUrl, ""),
    interpolation: r.interpolation === "slerp" ? "slerp" : "hermite",
    overlayRect: isValidRelRect(r.overlayRect) ? r.overlayRect : null,
    overlayParts: overlayParts(r.overlayParts),
    captionLang: typeof r.captionLang === "string" && /^[a-z]{2,3}$/.test(r.captionLang) ? r.captionLang : "en",
    faceCloseUp: typeof r.faceCloseUp === "boolean" ? r.faceCloseUp : DEFAULT_SETTINGS.faceCloseUp,
  };
}

/** Minimal subset of `storage.StorageArea` (eases testing). */
export interface StorageAreaLike {
  get(key: string): Promise<Record<string, unknown>>;
  set(items: Record<string, unknown>): Promise<void>;
}

export async function loadSettings(area: StorageAreaLike): Promise<ExtensionSettings> {
  const got = await area.get(SETTINGS_KEY);
  return sanitizeSettings(got[SETTINGS_KEY]);
}

export async function saveSettings(
  area: StorageAreaLike,
  patch: Partial<ExtensionSettings>,
): Promise<ExtensionSettings> {
  const current = await loadSettings(area);
  const next = sanitizeSettings({ ...current, ...patch, llm: { ...current.llm, ...(patch.llm ?? {}) } });
  await area.set({ [SETTINGS_KEY]: next });
  return next;
}
