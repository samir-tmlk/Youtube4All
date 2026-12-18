import { IDBFactory } from "fake-indexeddb";
import "fake-indexeddb/auto";
import { describe, expect, it, vi } from "vitest";
import type { SignClip } from "@youtube4all/sign-dsl";
import { IdbClipCache, type PersistentClipCache } from "@/core/background/clipCache";
import { TranslationService, UnknownSignError } from "@/core/background/translationService";
import { FIXTURE_HELLO_CLIP } from "@/core/mock/fixtures";
import { DEFAULT_SETTINGS, type ExtensionSettings } from "@/core/settings";

const clip = (signId: string): SignClip => ({ ...FIXTURE_HELLO_CLIP, sign_id: signId });

describe("IdbClipCache", () => {
  it("stores and retrieves clips per (scope, version, sign)", async () => {
    const cache = new IdbClipCache(new IDBFactory());
    expect(await cache.get("b|asl", "1.0", "HELLO")).toBeUndefined();
    await cache.put("b|asl", "1.0", "HELLO", clip("HELLO"));
    expect((await cache.get("b|asl", "1.0", "HELLO"))?.sign_id).toBe("HELLO");
    expect(await cache.get("b|asl", "1.1", "HELLO")).toBeUndefined();
    expect(await cache.get("other|asl", "1.0", "HELLO")).toBeUndefined();
  });

  it("evicts other versions of the same scope only", async () => {
    const cache = new IdbClipCache(new IDBFactory());
    await cache.put("b|asl", "1.0", "A", clip("A"));
    await cache.put("b|asl", "1.0", "B", clip("B"));
    await cache.put("b|asl", "1.1", "A", clip("A"));
    await cache.put("c|asl", "1.0", "A", clip("A"));
    expect(await cache.evictOtherVersions("b|asl", "1.1")).toBe(2);
    expect(await cache.count()).toBe(2);
    expect(await cache.get("b|asl", "1.1", "A")).toBeDefined();
    expect(await cache.get("c|asl", "1.0", "A")).toBeDefined();
  });

  it("is bounded: least recently used entries are dropped first", async () => {
    let now = 0;
    const cache = new IdbClipCache(new IDBFactory(), 3, () => now);
    for (const id of ["A", "B", "C"]) {
      now += 10;
      await cache.put("s", "1", id, clip(id));
    }
    // Touch A long after insertion so it becomes the most recently used.
    now += 2 * 60 * 60 * 1000;
    await cache.get("s", "1", "A");
    now += 10;
    await cache.put("s", "1", "D", clip("D"));
    expect(await cache.count()).toBe(3);
    expect(await cache.get("s", "1", "B")).toBeUndefined();
    expect(await cache.get("s", "1", "A")).toBeDefined();
    expect(await cache.get("s", "1", "D")).toBeDefined();
  });

  it("clear() empties the store", async () => {
    const cache = new IdbClipCache(new IDBFactory());
    await cache.put("s", "1", "A", clip("A"));
    await cache.clear();
    expect(await cache.count()).toBe(0);
  });
});

function liveSettings(): ExtensionSettings {
  return { ...DEFAULT_SETTINGS, mode: "live", backendUrl: "http://127.0.0.1:8787/" };
}

function fakeBackend(version: { v: string; rev?: string }, signs = ["HELLO", "YOU"]) {
  const calls: string[] = [];
  const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    calls.push(url);
    if (url.endsWith("/v1/packs/asl-starter/manifest")) {
      return new Response(
        JSON.stringify({
          version: version.v,
          pack_id: "asl-starter",
          language: "ASL",
          display_name: "x",
          license: "CC0-1.0",
          has_fingerspelling: true,
          signs: signs.map((s) => ({ sign_id: s, gloss: s, aliases: [], tags: [], duration_ms: 750, clip_path: `clips/${s}.json` })),
        }),
        { status: 200, headers: version.rev ? { "X-Pack-Revision": version.rev } : {} },
      );
    }
    const m = /\/clips\/([A-Z_]+)/.exec(url);
    if (m) return new Response(JSON.stringify(clip(m[1]!)), { status: 200 });
    return new Response("not found", { status: 404 });
  });
  return { fetchImpl: fetchImpl as unknown as typeof fetch, calls };
}

describe("TranslationService clip caching (live mode)", () => {
  it("requests version-pinned immutable clip URLs and dedupes concurrent requests", async () => {
    const version = { v: "1.1" };
    const { fetchImpl, calls } = fakeBackend(version);
    const service = new TranslationService(async () => liveSettings(), fetchImpl);
    const [a, b] = await Promise.all([service.getClip("asl-starter", "hello"), service.getClip("asl-starter", "HELLO")]);
    expect(a).toBe(b);
    const clipCalls = calls.filter((u) => u.includes("/clips/"));
    expect(clipCalls).toEqual(["http://127.0.0.1:8787/v1/packs/asl-starter/clips/HELLO?v=1.1"]);
    await service.getClip("asl-starter", "HELLO");
    expect(calls.filter((u) => u.includes("/clips/"))).toHaveLength(1);
    expect(calls.filter((u) => u.endsWith("/manifest"))).toHaveLength(1);
  });

  it("keys caches on the X-Pack-Revision content hash, so clip changes bust stale immutable caches (X-9)", async () => {
    const persistent = new IdbClipCache(new IDBFactory());
    const scope = "http://127.0.0.1:8787|asl-starter";
    let now = 0;
    const version = { v: "1.0", rev: "a1b2c3d4e5f6" };
    const { fetchImpl, calls } = fakeBackend(version);
    const service = new TranslationService(async () => liveSettings(), fetchImpl, { persistentCache: persistent, now: () => now });
    await service.getClip("asl-starter", "YOU");
    expect(calls.filter((u) => u.includes("/clips/"))).toEqual([
      "http://127.0.0.1:8787/v1/packs/asl-starter/clips/YOU?v=1.0%2Ba1b2c3d4e5f6",
    ]);
    await vi.waitFor(async () => expect(await persistent.get(scope, "1.0+a1b2c3d4e5f6", "YOU")).toBeDefined());

    // Track B regenerates clips: same schema version, new revision.
    version.rev = "ffffeeee0000";
    now += 11 * 60_000;
    await service.getClip("asl-starter", "YOU");
    expect(calls.filter((u) => u.includes("/clips/")).at(-1)).toBe("http://127.0.0.1:8787/v1/packs/asl-starter/clips/YOU?v=1.0%2Bffffeeee0000");
    await vi.waitFor(async () => expect(await persistent.get(scope, "1.0+a1b2c3d4e5f6", "YOU")).toBeUndefined());
  });

  it("ignores a malformed X-Pack-Revision header", async () => {
    const { fetchImpl, calls } = fakeBackend({ v: "1.0", rev: "../../x y" });
    await new TranslationService(async () => liveSettings(), fetchImpl).getClip("asl-starter", "YOU");
    expect(calls.filter((u) => u.includes("/clips/"))).toEqual(["http://127.0.0.1:8787/v1/packs/asl-starter/clips/YOU?v=1.0"]);
  });

  it("rejects signs missing from the manifest without a clip request", async () => {
    const { fetchImpl, calls } = fakeBackend({ v: "1.0" });
    const service = new TranslationService(async () => liveSettings(), fetchImpl);
    await expect(service.getClip("asl-starter", "ZEBRA")).rejects.toBeInstanceOf(UnknownSignError);
    expect(calls.some((u) => u.includes("/clips/"))).toBe(false);
  });

  it("serves later sessions from the persistent cache (no network)", async () => {
    const persistent: PersistentClipCache = new IdbClipCache(new IDBFactory());
    const first = fakeBackend({ v: "1.0" });
    await new TranslationService(async () => liveSettings(), first.fetchImpl, { persistentCache: persistent }).getClip("asl-starter", "YOU");
    await vi.waitFor(async () => expect(await persistent.count()).toBe(1));

    const second = fakeBackend({ v: "1.0" });
    const restarted = new TranslationService(async () => liveSettings(), second.fetchImpl, { persistentCache: persistent });
    expect((await restarted.getClip("asl-starter", "YOU")).sign_id).toBe("YOU");
    expect(second.calls.some((u) => u.includes("/clips/"))).toBe(false);
  });

  it("evicts persisted clips of older pack versions when the manifest version changes", async () => {
    const persistent = new IdbClipCache(new IDBFactory());
    await persistent.put("http://127.0.0.1:8787|asl-starter", "0.9", "YOU", clip("YOU"));
    const { fetchImpl } = fakeBackend({ v: "1.0" });
    const service = new TranslationService(async () => liveSettings(), fetchImpl, { persistentCache: persistent });
    await service.getClip("asl-starter", "YOU");
    await vi.waitFor(async () => {
      expect(await persistent.get("http://127.0.0.1:8787|asl-starter", "0.9", "YOU")).toBeUndefined();
      expect(await persistent.get("http://127.0.0.1:8787|asl-starter", "1.0", "YOU")).toBeDefined();
    });
    expect((await service.cacheStats()).packVersions).toEqual({ "http://127.0.0.1:8787|asl-starter": "1.0" });
  });

  it("refreshes the manifest after its TTL and falls back to unversioned fetches when it is unavailable", async () => {
    let now = 0;
    const version = { v: "1.0" };
    const { fetchImpl, calls } = fakeBackend(version);
    const service = new TranslationService(async () => liveSettings(), fetchImpl, { now: () => now });
    await service.getClip("asl-starter", "HELLO");
    now += 11 * 60 * 1000;
    version.v = "1.1";
    await service.getClip("asl-starter", "HELLO");
    expect(calls.filter((u) => u.includes("/clips/HELLO"))).toEqual([
      "http://127.0.0.1:8787/v1/packs/asl-starter/clips/HELLO?v=1.0",
      "http://127.0.0.1:8787/v1/packs/asl-starter/clips/HELLO?v=1.1",
    ]);

    const noManifest = vi.fn(async (input: RequestInfo | URL) =>
      String(input).endsWith("/manifest") ? new Response("down", { status: 503 }) : new Response(JSON.stringify(clip("YOU"))),
    ) as unknown as typeof fetch;
    const degraded = new TranslationService(async () => liveSettings(), noManifest);
    expect((await degraded.getClip("asl-starter", "YOU")).sign_id).toBe("YOU");
    expect(vi.mocked(noManifest).mock.calls.map((c) => String(c[0]))).toContain(
      "http://127.0.0.1:8787/v1/packs/asl-starter/clips/YOU",
    );
  });
});
