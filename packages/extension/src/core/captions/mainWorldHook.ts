/**
 * MAIN-world network hook: observes the YouTube player's own `/api/timedtext`
 * requests (fetch and XHR) and forwards response bodies to the isolated
 * content script via `window.postMessage`.
 *
 * Capturing the player's request (rather than refetching `baseUrl`) keeps any
 * proof-of-origin parameters the player attached. Responses are never
 * modified, and every hook path is wrapped so failures cannot break YouTube.
 */

import { isTimedtextUrl, parseTimedtextUrl } from "./timedtext";

export const BRIDGE_TAG = "__youtube4all_timedtext__";

export interface TimedtextBridgeMessage {
  tag: typeof BRIDGE_TAG;
  url: string;
  body: string;
}

export function isBridgeMessage(v: unknown): v is TimedtextBridgeMessage {
  if (!v || typeof v !== "object") return false;
  const m = v as Partial<TimedtextBridgeMessage>;
  return m.tag === BRIDGE_TAG && typeof m.url === "string" && typeof m.body === "string" && m.body.length < 20_000_000;
}

type HookWindow = Window & typeof globalThis & { __youtube4allHooked?: boolean };

function requestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.href;
  return input.url;
}

/** Installs the hook once per window. Returns false if it was already installed. */
export function installTimedtextHook(win: HookWindow, post?: (msg: TimedtextBridgeMessage) => void): boolean {
  if (win.__youtube4allHooked) return false;
  win.__youtube4allHooked = true;
  const emit =
    post ??
    ((msg: TimedtextBridgeMessage) => {
      win.postMessage(msg, win.location.origin);
    });
  const forward = (url: string, body: string) => {
    if (body) emit({ tag: BRIDGE_TAG, url, body });
  };

  const originalFetch = win.fetch;
  if (typeof originalFetch === "function") {
    const patched = async function (this: unknown, input: RequestInfo | URL, init?: RequestInit) {
      const response = await originalFetch.call(this ?? win, input, init);
      try {
        const url = requestUrl(input);
        if (isTimedtextUrl(url) && response.ok) {
          response
            .clone()
            .text()
            .then((body) => forward(url, body))
            .catch(() => undefined);
        }
      } catch {
        /* never interfere with the page */
      }
      return response;
    };
    win.fetch = patched as typeof fetch;
  }

  const XHR = win.XMLHttpRequest;
  if (XHR?.prototype) {
    const open = XHR.prototype.open;
    const send = XHR.prototype.send;
    const urls = new WeakMap<XMLHttpRequest, string>();
    XHR.prototype.open = function (this: XMLHttpRequest, method: string, url: string | URL, ...rest: unknown[]) {
      try {
        urls.set(this, String(url));
      } catch {
        /* ignore */
      }
      return (open as (...a: unknown[]) => void).call(this, method, url, ...rest);
    } as typeof XHR.prototype.open;
    XHR.prototype.send = function (this: XMLHttpRequest, ...args: unknown[]) {
      try {
        const url = urls.get(this);
        if (url && isTimedtextUrl(url)) {
          this.addEventListener("load", () => {
            try {
              if (this.status >= 200 && this.status < 300) {
                const t = this.responseType;
                if (t === "" || t === "text") forward(url, this.responseText);
                else if (t === "json" && this.response) forward(url, JSON.stringify(this.response));
              }
            } catch {
              /* ignore */
            }
          });
        }
      } catch {
        /* ignore */
      }
      return (send as (...a: unknown[]) => void).apply(this, args);
    } as typeof XHR.prototype.send;
  }
  return true;
}

// --- request / replay bridge -----------------------------------------------------

export const REQUEST_TAG = "__youtube4all_caption_request__";
export const STATUS_TAG = "__youtube4all_caption_status__";

/** Isolated world -> MAIN world: "deliver captions for this video". */
export interface CaptionRequestMessage {
  tag: typeof REQUEST_TAG;
  videoId: string;
  /** Preferred caption language (ISO 639-1). */
  lang: string;
  /** Allow asking the player to load a caption track when none was captured yet. */
  activate: boolean;
}

export type CaptionStatus =
  /** A buffered capture was re-sent. */
  | "replayed"
  /** The player loaded a track on request and the hook captured it. */
  | "captured"
  /** The video has no caption tracks at all. */
  | "no_tracks"
  /** The player did not produce a usable track in time. */
  | "activation_failed"
  /** No player for this video appeared in time. */
  | "player_unavailable";

/** MAIN world -> isolated world: outcome of a request. */
export interface CaptionStatusMessage {
  tag: typeof STATUS_TAG;
  videoId: string;
  status: CaptionStatus;
}

export function isCaptionRequest(v: unknown): v is CaptionRequestMessage {
  if (!v || typeof v !== "object") return false;
  const m = v as Partial<CaptionRequestMessage>;
  return m.tag === REQUEST_TAG && typeof m.videoId === "string" && /^[\w-]{6,20}$/.test(m.videoId) && typeof m.lang === "string";
}

export function isCaptionStatus(v: unknown): v is CaptionStatusMessage {
  if (!v || typeof v !== "object") return false;
  const m = v as Partial<CaptionStatusMessage>;
  return m.tag === STATUS_TAG && typeof m.videoId === "string" && typeof m.status === "string";
}

interface CaptionTrackInfo {
  baseUrl?: string;
  languageCode?: string;
  kind?: string;
  isTranslatable?: boolean;
}

interface CaptionTrackOption {
  languageCode?: string;
  kind?: string;
  translationLanguage?: { languageCode: string } | null;
}

export interface YoutubePlayerElement extends HTMLElement {
  getPlayerResponse?: () => {
    videoDetails?: { videoId?: string };
    captions?: { playerCaptionsTracklistRenderer?: { captionTracks?: CaptionTrackInfo[] } };
  };
  loadModule?: (name: string) => void;
  unloadModule?: (name: string) => void;
  getOption?: (module: string, option: string) => unknown;
  setOption?: (module: string, option: string, value: unknown) => void;
}

const baseLang = (code: string | undefined) => (code ?? "").toLowerCase().split("-")[0]!;

/**
 * Chooses the caption track to load: a manual track in `lang`, then ASR in
 * `lang`, then any manual track (auto-translated to `lang` when possible),
 * then anything.
 */
export function pickCaptionTrack(tracks: readonly CaptionTrackInfo[], lang: string): CaptionTrackOption | null {
  const pick =
    tracks.find((t) => baseLang(t.languageCode) === lang && t.kind !== "asr") ??
    tracks.find((t) => baseLang(t.languageCode) === lang) ??
    tracks.find((t) => t.kind !== "asr") ??
    tracks[0];
  if (!pick?.languageCode) return null;
  const option: CaptionTrackOption = { languageCode: pick.languageCode };
  if (pick.kind === "asr") option.kind = "asr";
  if (baseLang(pick.languageCode) !== lang && pick.isTranslatable) option.translationLanguage = { languageCode: lang };
  return option;
}

interface PlayerTrack extends CaptionTrackOption {
  vss_id?: string;
}

/**
 * Prefers the player's own tracklist object (exact identity via `vss_id`):
 * a bare `{ languageCode }` lets the player pick the ASR variant even when a
 * manual track exists. Falls back to the plain option.
 */
export function resolveTrackOption(player: YoutubePlayerElement, option: CaptionTrackOption): CaptionTrackOption {
  try {
    const list = player.getOption?.("captions", "tracklist");
    if (Array.isArray(list)) {
      const vss = `${option.kind === "asr" ? "a" : ""}.${option.languageCode}`;
      const match = (list as PlayerTrack[]).find((t) => t.vss_id === vss);
      if (match) return option.translationLanguage ? { ...match, translationLanguage: option.translationLanguage } : match;
    }
  } catch {
    /* fall through */
  }
  return option;
}

export interface CaptionBridgeOptions {
  post?: (msg: TimedtextBridgeMessage | CaptionStatusMessage) => void;
  /** How long to wait for the player of the requested video. */
  playerWaitMs?: number;
  /** How long to wait for the player's own timedtext request after activation. */
  captureWaitMs?: number;
  pollMs?: number;
}

const MAX_BUFFERED_VIDEOS = 4;
const MAX_TRACKS_PER_VIDEO = 3;
const STICKY_CAPTION_KEY = "yt-player-sticky-caption";

/**
 * Installs the timedtext hook plus a request/replay bridge (MAIN world):
 *  - every captured track is buffered per video, so captures made before the
 *    isolated content script is listening are replayed on request;
 *  - when nothing was captured, the player is asked to load the preferred
 *    track through its own API. Its request carries YouTube's
 *    proof-of-origin token (a raw `baseUrl` fetch returns an empty body), so
 *    the hook captures a real response. The previous caption state, including
 *    YouTube's sticky preference, is restored afterwards.
 */
export function installCaptionBridge(win: HookWindow, options: CaptionBridgeOptions = {}): boolean {
  const post =
    options.post ??
    ((msg: TimedtextBridgeMessage | CaptionStatusMessage) => {
      win.postMessage(msg, win.location.origin);
    });
  const buffer = new Map<string, TimedtextBridgeMessage[]>();
  const waiters = new Map<string, Array<() => void>>();
  const activating = new Set<string>();

  const onCapture = (msg: TimedtextBridgeMessage) => {
    const videoId = parseTimedtextUrl(msg.url).videoId;
    if (videoId) {
      const list = (buffer.get(videoId) ?? []).filter((m) => m.url !== msg.url);
      list.push(msg);
      buffer.delete(videoId);
      buffer.set(videoId, list.slice(-MAX_TRACKS_PER_VIDEO));
      while (buffer.size > MAX_BUFFERED_VIDEOS) buffer.delete(buffer.keys().next().value!);
      for (const w of waiters.get(videoId) ?? []) w();
      waiters.delete(videoId);
    }
    post(msg);
  };
  if (!installTimedtextHook(win, onCapture)) return false;

  const status = (videoId: string, s: CaptionStatus) => post({ tag: STATUS_TAG, videoId, status: s });
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  const pollMs = options.pollMs ?? 250;

  const findPlayer = async (videoId: string): Promise<YoutubePlayerElement | null> => {
    const deadline = Date.now() + (options.playerWaitMs ?? 10_000);
    for (;;) {
      const player = win.document.getElementById("movie_player") as YoutubePlayerElement | null;
      try {
        if (player?.getPlayerResponse?.()?.videoDetails?.videoId === videoId) return player;
      } catch {
        /* player not ready */
      }
      if (Date.now() >= deadline) return null;
      await sleep(pollMs);
    }
  };

  const waitForCapture = (videoId: string, ms: number) =>
    new Promise<boolean>((resolve) => {
      const timer = setTimeout(() => resolve(false), ms);
      const list = waiters.get(videoId) ?? [];
      list.push(() => {
        clearTimeout(timer);
        resolve(true);
      });
      waiters.set(videoId, list);
    });

  const activate = async (req: CaptionRequestMessage) => {
    const player = await findPlayer(req.videoId);
    if (!player) return status(req.videoId, "player_unavailable");
    if (buffer.has(req.videoId)) return replay(req);
    const tracks = player.getPlayerResponse?.()?.captions?.playerCaptionsTracklistRenderer?.captionTracks ?? [];
    const option = pickCaptionTrack(tracks, baseLang(req.lang) || "en");
    if (!option) return status(req.videoId, "no_tracks");
    if (!player.setOption || !player.loadModule) return status(req.videoId, "activation_failed");

    let previous: CaptionTrackOption | null = null;
    let sticky: string | null = null;
    try {
      // getOption() reports a default track even while captions are hidden, so
      // the CC button state is the source of truth when it is available.
      const cur = player.getOption?.("captions", "track") as CaptionTrackOption | undefined;
      const pressed = win.document.querySelector?.(".ytp-subtitles-button")?.getAttribute("aria-pressed");
      const wasOn = pressed === "true" || pressed === "false" ? pressed === "true" : !!cur?.languageCode;
      previous = wasOn && cur?.languageCode ? cur : null;
      sticky = win.localStorage?.getItem(STICKY_CAPTION_KEY) ?? null;
    } catch {
      /* ignore */
    }
    const captured = waitForCapture(req.videoId, options.captureWaitMs ?? 6000);
    try {
      player.loadModule("captions");
      player.setOption("captions", "track", resolveTrackOption(player, option));
    } catch {
      return status(req.videoId, "activation_failed");
    }
    const ok = await captured;
    try {
      if (previous) player.setOption("captions", "track", previous);
      else player.unloadModule?.("captions");
      if (sticky === null) win.localStorage?.removeItem(STICKY_CAPTION_KEY);
      else win.localStorage?.setItem(STICKY_CAPTION_KEY, sticky);
    } catch {
      /* restoring is best effort */
    }
    status(req.videoId, ok ? "captured" : "activation_failed");
  };

  const replay = (req: CaptionRequestMessage) => {
    const list = buffer.get(req.videoId) ?? [];
    const lang = baseLang(req.lang);
    const info = (m: TimedtextBridgeMessage) => parseTimedtextUrl(m.url);
    const best =
      list.find((m) => baseLang(info(m).tlang ?? info(m).lang ?? "") === lang) ?? list[list.length - 1];
    if (best) post(best);
    status(req.videoId, "replayed");
  };

  win.addEventListener("message", (e: MessageEvent) => {
    if (e.source !== win || !isCaptionRequest(e.data)) return;
    const req = e.data;
    if (buffer.has(req.videoId)) return replay(req);
    if (!req.activate || activating.has(req.videoId)) return;
    activating.add(req.videoId);
    void activate(req).finally(() => activating.delete(req.videoId));
  });
  return true;
}

