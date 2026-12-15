import { describe, expect, it, vi } from "vitest";
import { BRIDGE_TAG, installTimedtextHook, isBridgeMessage, type TimedtextBridgeMessage } from "@/core/captions/mainWorldHook";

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
