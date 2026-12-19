/**
 * Draggable / resizable Shadow DOM overlay hosting the avatar canvas.
 *
 * The host element is appended inside `#movie_player`, so it naturally
 * follows the player into fullscreen and theater mode. Its rectangle is
 * stored as fractions of the player size, which keeps the overlay in the
 * same relative place across player resizes. All pointer / key / wheel events
 * are stopped at the host so YouTube's own shortcuts and click-to-pause are
 * never triggered by interacting with the overlay.
 */

export interface RelRect {
  /** Left edge, fraction of player width. */
  x: number;
  /** Top edge, fraction of player height. */
  y: number;
  /** Width, fraction of player width. */
  w: number;
  /** Height, fraction of player height. */
  h: number;
}

/**
 * Default placement: top-right, near-square on a 16:9 player (aspect ~0.96) so
 * the full signing space fits without shrinking the avatar.
 */
export const DEFAULT_RECT: RelRect = { x: 0.71, y: 0.06, w: 0.27, h: 0.5 };
export const MIN_SIZE_PX = 120;

/** Clamps a rect (in px) inside `bounds`, honoring a minimum size. */
export function clampRect(
  r: { x: number; y: number; w: number; h: number },
  bounds: { width: number; height: number },
  minSize = MIN_SIZE_PX,
): { x: number; y: number; w: number; h: number } {
  const maxW = Math.max(1, bounds.width);
  const maxH = Math.max(1, bounds.height);
  const w = Math.min(maxW, Math.max(Math.min(minSize, maxW), r.w));
  const h = Math.min(maxH, Math.max(Math.min(minSize, maxH), r.h));
  const x = Math.min(maxW - w, Math.max(0, r.x));
  const y = Math.min(maxH - h, Math.max(0, r.y));
  return { x, y, w, h };
}

export function toRelative(px: { x: number; y: number; w: number; h: number }, b: { width: number; height: number }): RelRect {
  return { x: px.x / b.width, y: px.y / b.height, w: px.w / b.width, h: px.h / b.height };
}

export function toPixels(rel: RelRect, b: { width: number; height: number }) {
  return clampRect({ x: rel.x * b.width, y: rel.y * b.height, w: rel.w * b.width, h: rel.h * b.height }, b);
}

export function isValidRelRect(v: unknown): v is RelRect {
  if (!v || typeof v !== "object") return false;
  const r = v as RelRect;
  return [r.x, r.y, r.w, r.h].every((n) => typeof n === "number" && Number.isFinite(n) && n >= 0 && n <= 1) && r.w > 0 && r.h > 0;
}

/** Parts of the overlay the user can show or hide (the face close-up is drawn by the stage). */
export interface OverlayParts {
  /** When hidden, the bar still appears on hover so the overlay can be moved and closed. */
  titleBar: boolean;
  status: boolean;
  signName: boolean;
  captionText: boolean;
  background: boolean;
}

export const DEFAULT_PARTS: Readonly<OverlayParts> = Object.freeze({
  titleBar: true,
  status: true,
  signName: true,
  captionText: true,
  background: true,
});

const PART_ATTRIBUTES: Record<keyof OverlayParts, string> = {
  titleBar: "data-no-title-bar",
  status: "data-no-status",
  signName: "data-no-sign-name",
  captionText: "data-no-caption-text",
  background: "data-no-background",
};

export interface OverlayOptions {
  initialRect?: RelRect;
  parts?: OverlayParts;
  title?: string;
  onRectChange?(rect: RelRect): void;
  onClose?(): void;
}

const STYLE = `
:host { all: initial; position: absolute; z-index: 60; contain: layout style; }
.panel { position: absolute; inset: 0; display: flex; flex-direction: column; border-radius: 12px; overflow: hidden;
  background: rgba(16, 20, 28, 0.55); backdrop-filter: blur(6px); box-shadow: 0 6px 24px rgba(0,0,0,.35);
  border: 1px solid rgba(255,255,255,.12); font: 12px/1.3 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: #eef2f7; }
.bar { display: flex; align-items: center; gap: 6px; padding: 4px 6px 4px 10px; cursor: grab; user-select: none;
  background: rgba(0,0,0,.25); touch-action: none; }
.bar:active { cursor: grabbing; }
.title { flex: 1; font-weight: 600; letter-spacing: .02em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.status { font-size: 10px; padding: 1px 6px; border-radius: 999px; background: rgba(255,255,255,.12); white-space: nowrap; }
.status[data-tone="ok"] { background: rgba(46, 160, 67, .55); }
.status[data-tone="warn"] { background: rgba(210, 153, 34, .6); }
.status[data-tone="error"] { background: rgba(218, 54, 51, .65); }
button { all: unset; cursor: pointer; width: 20px; height: 20px; display: grid; place-items: center; border-radius: 6px; color: inherit; }
button:hover, button:focus-visible { background: rgba(255,255,255,.18); outline: none; }
.stage { position: relative; flex: 1; min-height: 0; }
canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.gloss { position: absolute; left: 8px; right: 8px; bottom: 6px; text-align: center; pointer-events: none;
  font-weight: 700; font-size: 13px; letter-spacing: .04em; text-shadow: 0 1px 3px rgba(0,0,0,.8); min-height: 1em; }
.gloss small { display: block; font-weight: 400; font-size: 10px; letter-spacing: 0; opacity: .8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.resize { position: absolute; right: 0; bottom: 0; width: 16px; height: 16px; cursor: nwse-resize; touch-action: none;
  background: linear-gradient(135deg, transparent 50%, rgba(255,255,255,.45) 50%, rgba(255,255,255,.45) 60%, transparent 60%, transparent 72%, rgba(255,255,255,.45) 72%, rgba(255,255,255,.45) 82%, transparent 82%); }
:host([data-hidden]) { display: none; }
:host([data-no-status]) .status, :host([data-no-sign-name]) .sign, :host([data-no-caption-text]) .gloss small { display: none; }
:host([data-no-background]) .panel { background: none; backdrop-filter: none; box-shadow: none; border-color: transparent; }
:host([data-no-background]:hover) .panel { border-color: rgba(255,255,255,.35); }
:host([data-no-background]) .bar { background: rgba(0,0,0,.55); }
:host([data-no-title-bar]) .bar { position: absolute; z-index: 1; top: 0; left: 0; right: 0; background: rgba(0,0,0,.6); }
:host([data-no-title-bar]) .bar, :host([data-no-title-bar]) .resize, :host([data-no-background]) .resize { opacity: 0; transition: opacity .15s; }
:host([data-no-title-bar]:hover) .bar, :host([data-no-title-bar]) .bar:focus-within,
:host([data-no-title-bar][data-tone="error"]:not([data-no-status])) .bar,
:host([data-no-title-bar]:hover) .resize, :host([data-no-background]:hover) .resize { opacity: 1; }
`;

export class SignOverlay {
  readonly host: HTMLDivElement;
  readonly canvas: HTMLCanvasElement;
  private readonly shadow: ShadowRoot;
  private readonly statusEl: HTMLSpanElement;
  private readonly glossEl: HTMLDivElement;
  private rect: RelRect;
  private resizeObserver: ResizeObserver | null = null;
  private readonly sizeListeners = new Set<(w: number, h: number) => void>();

  constructor(
    private player: HTMLElement,
    private readonly opts: OverlayOptions = {},
  ) {
    this.rect = opts.initialRect && isValidRelRect(opts.initialRect) ? { ...opts.initialRect } : { ...DEFAULT_RECT };
    const doc = player.ownerDocument;
    this.host = doc.createElement("div");
    this.host.setAttribute("data-youtube4all-overlay", "");
    this.shadow = this.host.attachShadow({ mode: "open" });
    this.shadow.innerHTML = `
      <style>${STYLE}</style>
      <div class="panel" part="panel">
        <div class="bar" data-role="drag">
          <span class="title"></span>
          <span class="status" data-tone="idle">idle</span>
          <button type="button" data-role="close" title="Hide sign language avatar" aria-label="Hide sign language avatar">✕</button>
        </div>
        <div class="stage">
          <canvas></canvas>
          <div class="gloss" aria-live="polite"></div>
        </div>
        <div class="resize" data-role="resize" title="Resize"></div>
      </div>`;
    const q = <T extends Element>(sel: string) => this.shadow.querySelector(sel) as T;
    q<HTMLSpanElement>(".title").textContent = opts.title ?? "Youtube4All · ASL";
    this.canvas = q<HTMLCanvasElement>("canvas");
    this.statusEl = q<HTMLSpanElement>(".status");
    this.glossEl = q<HTMLDivElement>(".gloss");

    this.setParts(opts.parts ?? DEFAULT_PARTS);
    this.isolateEvents();
    this.bindDrag(q<HTMLElement>("[data-role=drag]"), "move");
    this.bindDrag(q<HTMLElement>("[data-role=resize]"), "resize");
    q<HTMLButtonElement>("[data-role=close]").addEventListener("click", () => {
      this.setVisible(false);
      this.opts.onClose?.();
    });
    this.mount(player);
  }

  /** (Re)attaches to a player element (YouTube can recreate it). */
  mount(player: HTMLElement): void {
    this.player = player;
    if (this.host.parentElement !== player) player.appendChild(this.host);
    this.resizeObserver?.disconnect();
    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(() => this.layout());
      this.resizeObserver.observe(player);
    }
    this.layout();
  }

  get isMounted(): boolean {
    return this.host.isConnected && this.host.parentElement === this.player;
  }

  getRect(): RelRect {
    return { ...this.rect };
  }

  setRect(rect: RelRect): void {
    if (!isValidRelRect(rect)) return;
    this.rect = { ...rect };
    this.layout();
  }

  setVisible(visible: boolean): void {
    if (visible) this.host.removeAttribute("data-hidden");
    else this.host.setAttribute("data-hidden", "");
  }

  setParts(parts: OverlayParts): void {
    for (const [part, attribute] of Object.entries(PART_ATTRIBUTES)) {
      this.host.toggleAttribute(attribute, !parts[part as keyof OverlayParts]);
    }
    // Hiding the title bar gives its room to the canvas.
    this.layout();
  }

  get visible(): boolean {
    return !this.host.hasAttribute("data-hidden");
  }

  setStatus(text: string, tone: "idle" | "ok" | "warn" | "error" = "idle"): void {
    this.statusEl.textContent = text;
    this.statusEl.dataset.tone = tone;
    this.host.dataset.tone = tone;
  }

  setGloss(gloss: string | null, source?: string | null): void {
    const doc = this.host.ownerDocument;
    const sign = doc.createElement("span");
    sign.className = "sign";
    sign.textContent = gloss ?? "";
    this.glossEl.replaceChildren(sign);
    if (source) {
      const small = doc.createElement("small");
      small.textContent = source;
      this.glossEl.appendChild(small);
    }
  }

  /** Subscribes to canvas size changes (CSS px). */
  onResize(cb: (w: number, h: number) => void): () => void {
    this.sizeListeners.add(cb);
    const { w, h } = this.canvasSize();
    cb(w, h);
    return () => this.sizeListeners.delete(cb);
  }

  destroy(): void {
    this.resizeObserver?.disconnect();
    this.host.remove();
    this.sizeListeners.clear();
  }

  // --- internals --------------------------------------------------------------

  private bounds() {
    return { width: this.player.clientWidth || 1, height: this.player.clientHeight || 1 };
  }

  private canvasSize() {
    return { w: this.canvas.clientWidth || 0, h: this.canvas.clientHeight || 0 };
  }

  private layout(): void {
    const px = toPixels(this.rect, this.bounds());
    const s = this.host.style;
    s.left = `${px.x}px`;
    s.top = `${px.y}px`;
    s.width = `${px.w}px`;
    s.height = `${px.h}px`;
    const { w, h } = this.canvasSize();
    for (const l of this.sizeListeners) l(w, h);
  }

  private isolateEvents(): void {
    const stop = (e: Event) => e.stopPropagation();
    for (const type of ["click", "dblclick", "mousedown", "mouseup", "pointerdown", "pointerup", "wheel", "keydown", "keyup", "contextmenu", "touchstart"]) {
      this.host.addEventListener(type, stop);
    }
  }

  private bindDrag(handle: HTMLElement, mode: "move" | "resize"): void {
    handle.addEventListener("pointerdown", (e: PointerEvent) => {
      if (e.button !== 0 || (e.target as Element).closest("button")) return;
      e.preventDefault();
      const b = this.bounds();
      const startPx = toPixels(this.rect, b);
      const sx = e.clientX;
      const sy = e.clientY;
      try {
        handle.setPointerCapture(e.pointerId);
      } catch {
        /* jsdom / detached */
      }
      const move = (ev: PointerEvent) => {
        const dx = ev.clientX - sx;
        const dy = ev.clientY - sy;
        const next =
          mode === "move"
            ? { ...startPx, x: startPx.x + dx, y: startPx.y + dy }
            : { ...startPx, w: startPx.w + dx, h: startPx.h + dy };
        this.rect = toRelative(clampRect(next, b), b);
        this.layout();
      };
      const up = () => {
        handle.removeEventListener("pointermove", move);
        handle.removeEventListener("pointerup", up);
        handle.removeEventListener("pointercancel", up);
        this.opts.onRectChange?.(this.getRect());
      };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", up);
      handle.addEventListener("pointercancel", up);
    });
  }
}
