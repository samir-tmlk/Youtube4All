/**
 * Translation transports used by content scripts and extension pages.
 */

import type { PackSummary, SignClip, TranslateStreamRequest } from "@youtube4all/sign-dsl";
import { browser } from "wxt/browser";
import type { TranslateHandlers } from "../api/translatorClient";
import type { TranslationService } from "../background/translationService";
import {
  type GetClipResponse,
  type HealthResult,
  type ListPacksResult,
  type TranslatePortEvent,
  type TranslatePortRequest,
  TRANSLATE_PORT,
} from "../messaging";

export interface TranslationHandle {
  cancel(): void;
  /** Resolves when the stream ends; rejects on fatal transport/backend errors. */
  done: Promise<void>;
}

export interface TranslationTransport {
  translate(request: TranslateStreamRequest, handlers: TranslateHandlers): TranslationHandle;
  getClip(packId: string, signId: string): Promise<SignClip>;
}

/** Talks to the background service worker (normal runtime path). */
export class RuntimePortTransport implements TranslationTransport {
  translate(request: TranslateStreamRequest, handlers: TranslateHandlers): TranslationHandle {
    const port = browser.runtime.connect({ name: TRANSLATE_PORT });
    let settled = false;
    const done = new Promise<void>((resolve, reject) => {
      port.onMessage.addListener((raw: unknown) => {
        const msg = raw as TranslatePortEvent;
        switch (msg?.type) {
          case "score":
            handlers.onScore(msg.score);
            break;
          case "error":
            handlers.onError?.(msg.error);
            break;
          case "done":
            if (msg.done) handlers.onDone?.(msg.done);
            settled = true;
            resolve();
            port.disconnect();
            break;
          case "fatal":
            settled = true;
            reject(new Error(msg.message));
            port.disconnect();
            break;
          default:
            break;
        }
      });
      port.onDisconnect.addListener(() => {
        if (!settled) {
          settled = true;
          reject(new Error("translation channel closed"));
        }
      });
    });
    port.postMessage({ type: "start", request } satisfies TranslatePortRequest);
    return {
      cancel: () => {
        if (settled) return;
        settled = true;
        try {
          port.disconnect();
        } catch {
          /* already closed */
        }
      },
      done: done.catch((e) => {
        if (settled && String(e?.message) === "translation channel closed") return;
        throw e;
      }),
    };
  }

  async getClip(packId: string, signId: string): Promise<SignClip> {
    const res = (await browser.runtime.sendMessage({ type: "youtube4all.getClip", packId, signId })) as GetClipResponse | undefined;
    if (!res) throw new Error("no response from background");
    if (!res.ok) throw new Error(res.error);
    return res.clip;
  }
}

export async function requestHealth(): Promise<HealthResult> {
  return (await browser.runtime.sendMessage({ type: "youtube4all.health" })) as HealthResult;
}

/** Language packs of the configured backend; rejects when it cannot be reached. */
export async function requestPacks(): Promise<PackSummary[]> {
  const res = (await browser.runtime.sendMessage({ type: "youtube4all.listPacks" })) as ListPacksResult | undefined;
  if (!res?.ok) throw new Error(res?.error ?? "no response from background");
  return res.packs;
}

/** In-process transport (tests and pages that host the service directly). */
export class LocalTransport implements TranslationTransport {
  constructor(private readonly service: TranslationService) {}

  translate(request: TranslateStreamRequest, handlers: TranslateHandlers): TranslationHandle {
    const ctrl = new AbortController();
    const done = this.service.translate(request, handlers, ctrl.signal).catch((e: unknown) => {
      if (ctrl.signal.aborted) return;
      throw e;
    });
    return { cancel: () => ctrl.abort(), done };
  }

  getClip(packId: string, signId: string): Promise<SignClip> {
    return this.service.getClip(packId, signId);
  }
}
