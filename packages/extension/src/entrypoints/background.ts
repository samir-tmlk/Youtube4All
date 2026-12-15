/**
 * MV3 service worker: routes translation streams (mock or live SSE), clip
 * downloads and health checks on behalf of content scripts and pages.
 */

import { browser } from "wxt/browser";
import { defineBackground } from "wxt/utils/define-background";
import { TranslationService } from "@/core/background/translationService";
import {
  type GetClipResponse,
  type HealthResult,
  type TranslatePortEvent,
  type TranslatePortRequest,
  TRANSLATE_PORT,
  isRuntimeRequest,
} from "@/core/messaging";
import { loadSettings } from "@/core/settings";

export default defineBackground(() => {
  const service = new TranslationService(() => loadSettings(browser.storage.local));

  browser.runtime.onConnect.addListener((port) => {
    if (port.name !== TRANSLATE_PORT) return;
    const ctrl = new AbortController();
    let open = true;
    const send = (msg: TranslatePortEvent) => {
      if (!open) return;
      try {
        port.postMessage(msg);
      } catch {
        open = false;
      }
    };
    port.onDisconnect.addListener(() => {
      open = false;
      ctrl.abort();
    });
    port.onMessage.addListener((raw: unknown) => {
      const msg = raw as TranslatePortRequest;
      if (msg?.type !== "start" || !msg.request || !Array.isArray(msg.request.cues)) return;
      let doneSent = false;
      service
        .translate(
          msg.request,
          {
            onScore: (score) => send({ type: "score", score }),
            onError: (error) => send({ type: "error", error }),
            onDone: (done) => {
              doneSent = true;
              send({ type: "done", done });
            },
          },
          ctrl.signal,
        )
        .then(() => {
          if (!doneSent) send({ type: "done", done: null });
        })
        .catch((err: unknown) => {
          if (ctrl.signal.aborted) return;
          send({ type: "fatal", message: err instanceof Error ? err.message : String(err) });
        });
    });
  });

  browser.runtime.onMessage.addListener((raw: unknown, _sender, sendResponse) => {
    if (!isRuntimeRequest(raw)) return undefined;
    if (raw.type === "youtube4all.getClip") {
      service
        .getClip(raw.packId, raw.signId)
        .then((clip) => sendResponse({ ok: true, clip } satisfies GetClipResponse))
        .catch((err: unknown) => sendResponse({ ok: false, error: String(err instanceof Error ? err.message : err) } satisfies GetClipResponse));
      return true;
    }
    service
      .health()
      .then(({ mode, health }) => sendResponse({ ok: true, mode, health } satisfies HealthResult))
      .catch(async (err: unknown) => {
        const { mode } = await loadSettings(browser.storage.local);
        sendResponse({ ok: false, mode, error: String(err instanceof Error ? err.message : err) } satisfies HealthResult);
      });
    return true;
  });
});
