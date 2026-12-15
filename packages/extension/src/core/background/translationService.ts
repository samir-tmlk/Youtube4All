/**
 * TranslationService — background-side router between Mock Mode (frozen
 * fixtures, no network) and Live Mode (Translator API over HTTP/SSE).
 */

import type { HealthResponse, SignClip, TranslateStreamRequest } from "@youtube4all/sign-dsl";
import {
  type ClientConfig,
  type TranslateHandlers,
  getHealth,
  getSignClip,
  streamTranslate,
} from "../api/translatorClient";
import { getMockClip } from "../mock/mockClips";
import { mockStreamTranslate } from "../mock/mockTranslator";
import { FIXTURE_MANIFEST } from "../mock/fixtures";
import type { ExtensionSettings } from "../settings";

const MAX_CACHED_CLIPS = 500;

export interface TranslationServiceOptions {
  /** Simulated per-cue latency in Mock Mode (ms). */
  mockLatencyMs?: number;
}

export class TranslationService {
  private readonly clipCache = new Map<string, SignClip>();

  constructor(
    private readonly getSettings: () => Promise<ExtensionSettings>,
    private readonly fetchImpl: typeof fetch = (...a) => fetch(...a),
    private readonly options: TranslationServiceOptions = {},
  ) {}

  private config(s: ExtensionSettings): ClientConfig {
    return { baseUrl: s.backendUrl, llm: s.llm, fetch: this.fetchImpl };
  }

  async translate(request: TranslateStreamRequest, handlers: TranslateHandlers, signal?: AbortSignal): Promise<void> {
    const s = await this.getSettings();
    if (s.mode === "mock") {
      await mockStreamTranslate(request, handlers, { signal, latencyMs: this.options.mockLatencyMs });
      return;
    }
    await streamTranslate(request, this.config(s), handlers, signal);
  }

  async getClip(packId: string, signId: string): Promise<SignClip> {
    const s = await this.getSettings();
    const id = signId.toUpperCase();
    if (s.mode === "mock") {
      const clip = getMockClip(id);
      if (!clip) throw new Error(`mock clip '${id}' not available`);
      return clip;
    }
    const key = `${s.backendUrl}|${packId}|${id}`;
    const cached = this.clipCache.get(key);
    if (cached) return cached;
    const clip = await getSignClip(this.config(s), packId, id);
    if (this.clipCache.size >= MAX_CACHED_CLIPS) {
      const oldest = this.clipCache.keys().next().value;
      if (oldest !== undefined) this.clipCache.delete(oldest);
    }
    this.clipCache.set(key, clip);
    return clip;
  }

  async health(): Promise<{ mode: ExtensionSettings["mode"]; health: HealthResponse | null }> {
    const s = await this.getSettings();
    if (s.mode === "mock") {
      return {
        mode: "mock",
        health: {
          status: "ok",
          version: "mock",
          llm_mode: s.llm.mode === "online" ? "online" : "local",
          active_model: "fixtures",
          default_pack_id: FIXTURE_MANIFEST.pack_id,
          available_packs: [FIXTURE_MANIFEST.pack_id],
        },
      };
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 4000);
    try {
      return { mode: "live", health: await getHealth(this.config(s), ctrl.signal) };
    } finally {
      clearTimeout(timer);
    }
  }
}
