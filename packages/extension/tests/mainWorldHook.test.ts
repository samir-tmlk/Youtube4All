import { describe, expect, it, vi } from "vitest";
import {
  BRIDGE_TAG,
  type CaptionStatusMessage,
  REQUEST_TAG,
  STATUS_TAG,
  type TimedtextBridgeMessage,
  installCaptionBridge,
  installTimedtextHook,
  isBridgeMessage,
  isCaptionRequest,
  pickCaptionTrack,
  resolveTrackOption,
} from "@/core/captions/mainWorldHook";

function fakeWindow(fetchImpl: typeof fetch) {
  return { fetch: fetchImpl, location: { origin: "https://www.youtube.com" } } as unknown as Window & typeof globalThis;
}

describe("MAIN-world timedtext hook", () => {
  it("forwards timedtext fetch bodies without altering the response", async () => {
    const posted: TimedtextBridgeMessage[] = [];
    const original = vi.fn(async (input: RequestInfo | URL) => new Response(String(input).includes("timedtext") ? '{"events":[]}' : "other"));
    const win = fakeWindow(original as unknown as typeof fetch);
    expect(installTimedtextHook(win, (m) => posted.push(m))).toBe(true);
    expect(installTimedtextHook(win, (m) => posted.push(m))).toBe(false);

    const res = await win.fetch("https://www.youtube.com/api/timedtext?v=abc&lang=en");
    expect(await res.text()).toBe('{"events":[]}');
    await win.fetch(new Request("https://www.youtube.com/youtubei/v1/player"));
    await new Promise((r) => setTimeout(r, 0));
    expect(posted).toEqual([{ tag: BRIDGE_TAG, url: "https://www.youtube.com/api/timedtext?v=abc&lang=en", body: '{"events":[]}' }]);
    expect(original).toHaveBeenCalledTimes(2);
  });

  it("validates bridge messages coming from the page", () => {
    expect(isBridgeMessage({ tag: BRIDGE_TAG, url: "u", body: "b" })).toBe(true);
    expect(isBridgeMessage({ tag: "other", url: "u", body: "b" })).toBe(false);
    expect(isBridgeMessage({ tag: BRIDGE_TAG, url: 1, body: "b" })).toBe(false);
    expect(isBridgeMessage(null)).toBe(false);
  });
});

interface FakePlayer {
  videoId: string;
  tracks: Array<{ languageCode: string; kind?: string; isTranslatable?: boolean }>;
  option: Record<string, unknown> | undefined;
  calls: string[];
  onSetTrack?: (opt: Record<string, unknown>) => void;
  /** CC button aria-pressed state (undefined = no button rendered). */
  pressed?: boolean;
}

function bridgeWorld(player: FakePlayer | null) {
  const listeners: Array<(e: MessageEvent) => void> = [];
  const store = new Map<string, string>();
  const posted: Array<{ tag: string; [k: string]: unknown }> = [];
  const fetchImpl = vi.fn(async (input: RequestInfo | URL) => new Response(`{"events":[{"tStartMs":0,"dDurationMs":900,"segs":[{"utf8":"hi"}]}]}`, { status: 200, headers: { "x-url": String(input) } }));
  const element = player && {
    getPlayerResponse: () => ({
      videoDetails: { videoId: player.videoId },
      captions: { playerCaptionsTracklistRenderer: { captionTracks: player.tracks } },
    }),
    loadModule: (m: string) => player.calls.push(`load:${m}`),
    unloadModule: (m: string) => player.calls.push(`unload:${m}`),
    getOption: () => player.option,
    setOption: (_m: string, _o: string, v: Record<string, unknown>) => {
      player.calls.push(`set:${JSON.stringify(v)}`);
      player.onSetTrack?.(v);
    },
  };
  const win = {
    fetch: fetchImpl,
    location: { origin: "https://www.youtube.com" },
    document: {
      getElementById: (id: string) => (id === "movie_player" ? element : null),
      querySelector: (sel: string) =>
        sel === ".ytp-subtitles-button" && player?.pressed !== undefined
          ? { getAttribute: () => String(player.pressed) }
          : null,
    },
    localStorage: {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
      removeItem: (k: string) => void store.delete(k),
    },
    addEventListener: (type: string, cb: (e: MessageEvent) => void) => {
      if (type === "message") listeners.push(cb);
    },
  } as unknown as Window & typeof globalThis;
  const request = (videoId: string, activate = true, lang = "en") => {
    for (const l of listeners) l({ source: win, data: { tag: REQUEST_TAG, videoId, lang, activate } } as unknown as MessageEvent);
  };
  installCaptionBridge(win, { post: (m) => posted.push(m as never), playerWaitMs: 60, captureWaitMs: 80, pollMs: 5 });
  const statuses = () => posted.filter((m) => m.tag === STATUS_TAG).map((m) => (m as unknown as CaptionStatusMessage).status);
  const tracks = () => posted.filter((m) => m.tag === BRIDGE_TAG);
  return { win, request, posted, statuses, tracks, store };
}

const flush = (ms = 0) => new Promise((r) => setTimeout(r, ms));

describe("MAIN-world caption bridge (request / replay / activation)", () => {
  it("replays a track captured before the isolated script was listening", async () => {
    const w = bridgeWorld(null);
    await w.win.fetch("https://www.youtube.com/api/timedtext?v=abcdefghijk&lang=en&pot=x");
    await flush();
    expect(w.tracks()).toHaveLength(1);
    w.request("abcdefghijk", false);
    expect(w.tracks()).toHaveLength(2);
    expect(w.statuses()).toEqual(["replayed"]);
  });

  it("asks the player to load the preferred track, captures its request, then restores CC off", async () => {
    const player: FakePlayer = { videoId: "abcdefghijk", tracks: [{ languageCode: "de" }, { languageCode: "en" }], option: undefined, calls: [] };
    const w = bridgeWorld(player);
    w.store.set("other", "1");
    player.onSetTrack = (opt) => {
      // The real player issues its own (token-bearing) timedtext request.
      if (opt.languageCode === "en") void w.win.fetch("https://www.youtube.com/api/timedtext?v=abcdefghijk&lang=en&pot=t");
      w.store.set("yt-player-sticky-caption", "on");
    };
    w.request("abcdefghijk");
    await vi.waitFor(() => expect(w.statuses()).toEqual(["captured"]));
    expect(player.calls).toEqual(["load:captions", 'set:{"languageCode":"en"}', "unload:captions"]);
    expect(w.tracks()).toHaveLength(1);
    expect(w.store.has("yt-player-sticky-caption")).toBe(false);
  });

  it("restores the user's own caption track when CC was already on", async () => {
    const player: FakePlayer = { videoId: "abcdefghijk", tracks: [{ languageCode: "en" }], option: { languageCode: "fr" }, calls: [] };
    const w = bridgeWorld(player);
    player.onSetTrack = (opt) => {
      if (opt.languageCode === "en") void w.win.fetch("https://www.youtube.com/api/timedtext?v=abcdefghijk&lang=en");
    };
    w.request("abcdefghijk");
    await vi.waitFor(() => expect(w.statuses()).toEqual(["captured"]));
    expect(player.calls.at(-1)).toBe('set:{"languageCode":"fr"}');
  });

  it("reports videos without captions, missing players and players that never deliver", async () => {
    const none = bridgeWorld({ videoId: "abcdefghijk", tracks: [], option: undefined, calls: [] });
    none.request("abcdefghijk");
    await vi.waitFor(() => expect(none.statuses()).toEqual(["no_tracks"]));

    const missing = bridgeWorld({ videoId: "zzzzzzzzzzz", tracks: [{ languageCode: "en" }], option: undefined, calls: [] });
    missing.request("abcdefghijk");
    await vi.waitFor(() => expect(missing.statuses()).toEqual(["player_unavailable"]));

    const silentPlayer: FakePlayer = { videoId: "abcdefghijk", tracks: [{ languageCode: "en" }], option: undefined, calls: [] };
    const silent = bridgeWorld(silentPlayer);
    silent.request("abcdefghijk");
    await vi.waitFor(() => expect(silent.statuses()).toEqual(["activation_failed"]));
    expect(silentPlayer.calls.at(-1)).toBe("unload:captions");
  });

  it("trusts the CC button over getOption(), which reports a default track while CC is hidden", async () => {
    const player: FakePlayer = {
      videoId: "abcdefghijk",
      tracks: [{ languageCode: "en" }],
      option: { languageCode: "de-DE" },
      pressed: false,
      calls: [],
    };
    const w = bridgeWorld(player);
    player.onSetTrack = (opt) => {
      if (opt.languageCode === "en") void w.win.fetch("https://www.youtube.com/api/timedtext?v=abcdefghijk&lang=en");
    };
    w.request("abcdefghijk");
    await vi.waitFor(() => expect(w.statuses()).toEqual(["captured"]));
    expect(player.calls.at(-1)).toBe("unload:captions");
  });

  it("runs a single activation for duplicate requests", async () => {
    const player: FakePlayer = { videoId: "abcdefghijk", tracks: [{ languageCode: "en" }], option: undefined, calls: [] };
    const w = bridgeWorld(player);
    w.request("abcdefghijk");
    w.request("abcdefghijk");
    await vi.waitFor(() => expect(w.statuses()).toEqual(["activation_failed"]));
    expect(player.calls.filter((c) => c === "load:captions")).toHaveLength(1);
  });

  it("picks manual > ASR in the preferred language, else auto-translates another track", () => {
    expect(pickCaptionTrack([{ languageCode: "en", kind: "asr" }, { languageCode: "en-US" }], "en")).toEqual({ languageCode: "en-US" });
    expect(pickCaptionTrack([{ languageCode: "de" }, { languageCode: "en", kind: "asr" }], "en")).toEqual({ languageCode: "en", kind: "asr" });
    expect(pickCaptionTrack([{ languageCode: "fr", isTranslatable: true }], "en")).toEqual({
      languageCode: "fr",
      translationLanguage: { languageCode: "en" },
    });
    expect(pickCaptionTrack([], "en")).toBeNull();
  });

  it("selects the exact track through the player's tracklist (vss_id), keeping auto-translation", () => {
    const tracklist = [
      { languageCode: "en", kind: "", vss_id: ".en", name: "English" },
      { languageCode: "fr", kind: "", vss_id: ".fr" },
    ];
    const player = { getOption: (_m: string, o: string) => (o === "tracklist" ? tracklist : undefined) } as never;
    expect(resolveTrackOption(player, { languageCode: "en" })).toBe(tracklist[0]);
    expect(resolveTrackOption(player, { languageCode: "fr", translationLanguage: { languageCode: "en" } })).toEqual({
      ...tracklist[1],
      translationLanguage: { languageCode: "en" },
    });
    expect(resolveTrackOption(player, { languageCode: "en", kind: "asr" })).toEqual({ languageCode: "en", kind: "asr" });
  });

  it("validates caption requests from the page", () => {
    expect(isCaptionRequest({ tag: REQUEST_TAG, videoId: "abcdefghijk", lang: "en", activate: true })).toBe(true);
    expect(isCaptionRequest({ tag: REQUEST_TAG, videoId: "<script>", lang: "en" })).toBe(false);
    expect(isCaptionRequest({ tag: "x", videoId: "abcdefghijk", lang: "en" })).toBe(false);
  });
});
