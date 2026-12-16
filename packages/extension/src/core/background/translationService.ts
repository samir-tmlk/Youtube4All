/**
 * TranslationService — background-side router between Mock Mode (frozen
 * fixtures, no network) and Live Mode (Translator API over HTTP/SSE).
 */

import type { HealthResponse, SignClip, TranslateStreamRequest } from "@youtube4all/sign-dsl";
import {
  type ClientConfig,
  type TranslateHandlers,
  getHealth,
  getPackManifestWithRevision,
  getSignClip,
  streamTranslate,
} from "../api/translatorClient";
import { NoopClipCache, type PersistentClipCache } from "./clipCache";
import { getMockClip } from "../mock/mockClips";
import { mockStreamTranslate } from "../mock/mockTranslator";
import { FIXTURE_MANIFEST } from "../mock/fixtures";
import type { ExtensionSettings } from "../settings";

const MAX_CACHED_CLIPS = 500;
const MANIFEST_TTL_MS = 10 * 60 * 1000;
const MANIFEST_RETRY_MS = 15 * 1000;

export interface TranslationServiceOptions {
  /** Simulated per-cue latency in Mock Mode (ms). */
  mockLatencyMs?: number;
  /** Second-level, persistent clip cache (IndexedDB in the service worker). */
  persistentCache?: PersistentClipCache;
  now?: () => number;
}

interface PackInfo {
  version: string;
  signIds: ReadonlySet<string>;
  fetchedAt: number;
}

export interface ClipCacheStats {
  memory: number;
  persisted: number;
  packVersions: Record<string, string>;
}

/** Error for signs that the pack manifest does not contain (no network round-trip). */
export class UnknownSignError extends Error {
  constructor(packId: string, signId: string) {
    super(`sign '${signId}' is not part of pack '${packId}'`);
    this.name = "UnknownSignError";
  }
}

function backendScope(baseUrl: string, packId: string): string {
  let origin = baseUrl;
  try {
    const u = new URL(baseUrl);
    origin = `${u.origin}${u.pathname.replace(/\/+$/, "")}`;
  } catch {
    // keep the raw string
  }
  return `${origin}|${packId}`;
}

export class TranslationService {
  private readonly clipCache = new Map<string, SignClip>();
  private readonly inflight = new Map<string, Promise<SignClip>>();
  private readonly packs = new Map<string, { info: Promise<PackInfo | null>; expiresAt: number }>();
  private readonly knownVersions = new Map<string, string>();
  private readonly persistent: PersistentClipCache;
  private readonly now: () => number;

  constructor(
    private readonly getSettings: () => Promise<ExtensionSettings>,
    private readonly fetchImpl: typeof fetch = (...a) => fetch(...a),
    private readonly options: TranslationServiceOptions = {},
  ) {
    this.persistent = options.persistentCache ?? new NoopClipCache();
    this.now = options.now ?? Date.now;
  }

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
    const scope = backendScope(s.backendUrl, packId);
    const info = await this.packInfo(s, packId, scope);
    if (info && !info.signIds.has(id)) throw new UnknownSignError(packId, id);
    const version = info?.version;
    const key = `${scope}|${version ?? "?"}|${id}`;

    const cached = this.clipCache.get(key);
    if (cached) {
      // Refresh LRU position.
      this.clipCache.delete(key);
      this.clipCache.set(key, cached);
      return cached;
    }
    const pending = this.inflight.get(key);
    if (pending) return pending;

    const load = (async () => {
      if (version) {
        const hit = await this.persistent.get(scope, version, id).catch(() => undefined);
        if (hit) return hit;
      }
      const clip = await getSignClip(this.config(s), packId, id, undefined, version);
      if (version) void this.persistent.put(scope, version, id, clip).catch(() => undefined);
      return clip;
    })();
    this.inflight.set(key, load);
    try {
      const clip = await load;
      this.remember(key, clip);
      return clip;
    } finally {
      this.inflight.delete(key);
    }
  }

  /** Warms the manifest (pack version + sign list) for a pack; never rejects. */
  async prefetchPack(packId: string): Promise<void> {
    const s = await this.getSettings();
    if (s.mode === "mock") return;
    await this.packInfo(s, packId, backendScope(s.backendUrl, packId));
  }

  async cacheStats(): Promise<ClipCacheStats> {
    return {
      memory: this.clipCache.size,
      persisted: await this.persistent.count().catch(() => 0),
      packVersions: Object.fromEntries(this.knownVersions),
    };
  }

  async clearCaches(): Promise<void> {
    this.clipCache.clear();
    this.packs.clear();
    this.knownVersions.clear();
    await this.persistent.clear().catch(() => undefined);
  }

  private remember(key: string, clip: SignClip): void {
    if (this.clipCache.size >= MAX_CACHED_CLIPS) {
      const oldest = this.clipCache.keys().next().value;
      if (oldest !== undefined) this.clipCache.delete(oldest);
    }
    this.clipCache.set(key, clip);
  }

  /**
   * Pack manifest (version + sign ids), cached for MANIFEST_TTL_MS. Resolves to
   * null when the manifest is unavailable; clips are then fetched unversioned
   * and kept in memory only.
   */
  private packInfo(s: ExtensionSettings, packId: string, scope: string): Promise<PackInfo | null> {
    const cached = this.packs.get(scope);
    if (cached && this.now() < cached.expiresAt) return cached.info;
    const entry: { info: Promise<PackInfo | null>; expiresAt: number } = {
      info: Promise.resolve(null),
      expiresAt: Infinity, // while in flight
    };
    entry.info = getPackManifestWithRevision(this.config(s), packId)
      .then(({ manifest: m, revision }): PackInfo => {
        // Cache key and `?v=`: the content revision busts immutable caches on
        // any clip change, even when the schema `version` stays "1.0" (X-9).
        const version = revision ? `${m.version}+${revision}` : String(m.version);
        const previous = this.knownVersions.get(scope);
        this.knownVersions.set(scope, version);
        if (previous !== version) void this.persistent.evictOtherVersions(scope, version).catch(() => 0);
        return { version, signIds: new Set(m.signs.map((e) => e.sign_id.toUpperCase())), fetchedAt: this.now() };
      })
      .catch(() => null)
      .then((info) => {
        // Failures are retried soon; successes expire after the TTL.
        entry.expiresAt = this.now() + (info ? MANIFEST_TTL_MS : MANIFEST_RETRY_MS);
        return info;
      });
    this.packs.set(scope, entry);
    return entry.info;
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
