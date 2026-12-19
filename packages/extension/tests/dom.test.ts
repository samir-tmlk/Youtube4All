// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CaptionCue } from "@youtube4all/sign-dsl";
import { DomCaptionObserver, readCaptionLines } from "@/core/captions/domCaptions";
import { DEFAULT_PARTS, DEFAULT_RECT, SignOverlay, clampRect, isValidRelRect, toPixels } from "@/core/overlay/overlay";

function player(width = 1280, height = 720): HTMLDivElement {
  const el = document.createElement("div");
  el.id = "movie_player";
  Object.defineProperty(el, "clientWidth", { value: width, configurable: true });
  Object.defineProperty(el, "clientHeight", { value: height, configurable: true });
  document.body.appendChild(el);
  return el;
}

afterEach(() => {
  document.body.innerHTML = "";
});

describe("overlay geometry", () => {
  it("clamps rects inside the player and enforces a minimum size", () => {
    const b = { width: 800, height: 450 };
    expect(clampRect({ x: -50, y: 400, w: 50, h: 300 }, b)).toEqual({ x: 0, y: 150, w: 120, h: 300 });
    expect(clampRect({ x: 700, y: 0, w: 2000, h: 100 }, b)).toEqual({ x: 0, y: 0, w: 800, h: 120 });
  });

  it("keeps the same relative placement when the player resizes (e.g. fullscreen)", () => {
    const small = toPixels(DEFAULT_RECT, { width: 1000, height: 500 });
    const big = toPixels(DEFAULT_RECT, { width: 2000, height: 1000 });
    expect(big.x).toBeCloseTo(small.x * 2);
    expect(big.h).toBeCloseTo(small.h * 2);
  });

  it("validates stored rects", () => {
    expect(isValidRelRect(DEFAULT_RECT)).toBe(true);
    expect(isValidRelRect({ x: 0, y: 0, w: 0, h: 1 })).toBe(false);
    expect(isValidRelRect({ x: 2, y: 0, w: 0.5, h: 0.5 })).toBe(false);
  });
});

describe("SignOverlay (Shadow DOM)", () => {
  it("mounts inside #movie_player with an isolated shadow root and a canvas", () => {
    const p = player();
    const o = new SignOverlay(p);
    expect(o.host.parentElement).toBe(p);
    expect(o.host.shadowRoot?.querySelector("canvas")).toBe(o.canvas);
    expect(o.host.style.left).toBe(`${DEFAULT_RECT.x * 1280}px`);
    o.setStatus("mock · 3 signed", "ok");
    expect(o.host.shadowRoot!.querySelector(".status")!.textContent).toBe("mock · 3 signed");
    o.setGloss("HELLO", "Hello!");
    expect(o.host.shadowRoot!.querySelector(".gloss")!.textContent).toBe("HELLOHello!");
    o.destroy();
    expect(p.contains(o.host)).toBe(false);
  });

  it("stops pointer and key events from reaching the YouTube player", () => {
    const p = player();
    const onPlayerClick = vi.fn();
    const onPlayerKey = vi.fn();
    p.addEventListener("click", onPlayerClick);
    p.addEventListener("keydown", onPlayerKey);
    const o = new SignOverlay(p);
    o.canvas.dispatchEvent(new MouseEvent("click", { bubbles: true, composed: true }));
    o.host.dispatchEvent(new KeyboardEvent("keydown", { key: "k", bubbles: true, composed: true }));
    expect(onPlayerClick).not.toHaveBeenCalled();
    expect(onPlayerKey).not.toHaveBeenCalled();
  });

  it("drags and resizes with pointer events, clamped, and reports the new rect", () => {
    const p = player(1000, 500);
    const changes: unknown[] = [];
    const o = new SignOverlay(p, { initialRect: { x: 0.1, y: 0.1, w: 0.3, h: 0.5 }, onRectChange: (r) => changes.push(r) });
    const bar = o.host.shadowRoot!.querySelector<HTMLElement>("[data-role=drag]")!;
    const pe = (type: string, x: number, y: number) => new PointerEvent(type, { clientX: x, clientY: y, button: 0, pointerId: 1, bubbles: true });
    bar.dispatchEvent(pe("pointerdown", 100, 100));
    bar.dispatchEvent(pe("pointermove", 5000, 100)); // far right: clamped
    bar.dispatchEvent(pe("pointerup", 5000, 100));
    const r = o.getRect();
    expect(r.x).toBeCloseTo(0.7);
    expect(r.y).toBeCloseTo(0.1);
    expect(changes).toHaveLength(1);

    const grip = o.host.shadowRoot!.querySelector<HTMLElement>("[data-role=resize]")!;
    grip.dispatchEvent(pe("pointerdown", 0, 0));
    grip.dispatchEvent(pe("pointermove", -1000, -1000)); // shrink below minimum
    grip.dispatchEvent(pe("pointerup", -1000, -1000));
    expect(o.getRect().w * 1000).toBeCloseTo(120);
    expect(o.getRect().h * 500).toBeCloseTo(120);
  });

  it("shows and hides its parts, and tells the canvas about the new room", () => {
    const o = new SignOverlay(player(), { parts: { ...DEFAULT_PARTS, captionText: false } });
    expect(o.host.getAttributeNames().filter((n) => n.startsWith("data-no-"))).toEqual(["data-no-caption-text"]);
    const onSize = vi.fn();
    o.onResize(onSize);
    onSize.mockClear();
    o.setParts({ titleBar: false, status: false, signName: false, captionText: true, background: false });
    expect(o.host.getAttributeNames().filter((n) => n.startsWith("data-no-")).sort()).toEqual([
      "data-no-background",
      "data-no-sign-name",
      "data-no-status",
      "data-no-title-bar",
    ]);
    expect(onSize).toHaveBeenCalled();
    o.setParts(DEFAULT_PARTS);
    expect(o.host.getAttributeNames().some((n) => n.startsWith("data-no-"))).toBe(false);
  });

  it("hides via the close button and notifies the owner", () => {
    const onClose = vi.fn();
    const o = new SignOverlay(player(), { onClose });
    o.host.shadowRoot!.querySelector<HTMLButtonElement>("[data-role=close]")!.click();
    expect(o.visible).toBe(false);
    expect(onClose).toHaveBeenCalledOnce();
  });
});

describe("DOM caption fallback", () => {
  function captions(root: HTMLElement, lines: string[]) {
    root.innerHTML = `<div class="ytp-caption-window-container">${lines
      .map((l) => `<span class="caption-visual-line"><span class="ytp-caption-segment">${l}</span></span>`)
      .join("")}</div>`;
  }

  it("reads rendered caption lines", () => {
    const p = player();
    captions(p, ["Hello there", "General Kenobi"]);
    expect(readCaptionLines(p)).toEqual(["Hello there", "General Kenobi"]);
  });

  it("emits stable lines once, timed at first appearance, and only new suffixes of rolling ASR lines", () => {
    const p = player();
    const cues: CaptionCue[] = [];
    let videoMs = 5000;
    const obs = new DomCaptionObserver(p, { now: () => videoMs, onCue: (c) => cues.push(c), stableMs: 0 });
    captions(p, ["hello"]);
    obs.scan();
    obs.flush(Number.MAX_SAFE_INTEGER);
    videoMs = 6000;
    captions(p, ["hello world"]);
    obs.scan();
    obs.flush(Number.MAX_SAFE_INTEGER);
    obs.scan();
    obs.flush(Number.MAX_SAFE_INTEGER);
    expect(cues.map((c) => [c.start_ms, c.text])).toEqual([
      [5000, "hello"],
      [6000, "world"],
    ]);
    expect(cues[0]!.end_ms).toBeGreaterThan(cues[0]!.start_ms);
  });
});
