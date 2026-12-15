/**
 * MAIN-world network hook: observes the YouTube player's own `/api/timedtext`
 * requests (fetch and XHR) and forwards response bodies to the isolated
 * content script via `window.postMessage`.
 *
 * Capturing the player's request (rather than refetching `baseUrl`) keeps any
 * proof-of-origin parameters the player attached. Responses are never
 * modified, and every hook path is wrapped so failures cannot break YouTube.
 */

import { isTimedtextUrl } from "./timedtext";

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

interface CaptionTrackInfo {
  baseUrl?: string;
  languageCode?: string;
  kind?: string;
}

interface PlayerElement extends HTMLElement {
  getPlayerResponse?: () => {
    videoDetails?: { videoId?: string };
    captions?: { playerCaptionsTracklistRenderer?: { captionTracks?: CaptionTrackInfo[] } };
  };
}

/**
 * Best-effort proactive fetch of the current video's caption track (so the
 * avatar works even when the CC button is off). Prefers a manual track in
 * `preferredLang`, then ASR, then anything. Silently gives up if YouTube
 * returns an empty body (e.g. when a proof-of-origin token is required).
 */
export async function prefetchCaptionTrack(
  win: HookWindow,
  preferredLang = "en",
  post?: (msg: TimedtextBridgeMessage) => void,
): Promise<boolean> {
  try {
    const player = win.document.getElementById("movie_player") as PlayerElement | null;
    const tracks = player?.getPlayerResponse?.()?.captions?.playerCaptionsTracklistRenderer?.captionTracks ?? [];
    if (tracks.length === 0) return false;
    const lang = (t: CaptionTrackInfo) => (t.languageCode ?? "").toLowerCase().split("-")[0];
    const pick =
      tracks.find((t) => lang(t) === preferredLang && t.kind !== "asr") ??
      tracks.find((t) => lang(t) === preferredLang) ??
      tracks.find((t) => t.kind !== "asr") ??
      tracks[0];
    if (!pick?.baseUrl) return false;
    const url = new URL(pick.baseUrl, win.location.origin);
    url.searchParams.set("fmt", "json3");
    const res = await win.fetch(url.href, { credentials: "include" });
    if (!res.ok) return false;
    const body = await res.text();
    if (!body.trim()) return false;
    // The patched fetch already forwards it; forward explicitly when unpatched.
    if (post) post({ tag: BRIDGE_TAG, url: url.href, body });
    return true;
  } catch {
    return false;
  }
}
