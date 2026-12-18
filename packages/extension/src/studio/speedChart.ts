/**
 * Hand-speed chart that doubles as a timeline: the sign itself is shaded,
 * stretches without hand tracking are marked, and clicking or dragging seeks.
 */

import type { SignPerformance, SpeedSample } from "./performance";
import type { TimeRange } from "./quality";

const NS = "http://www.w3.org/2000/svg";
/** Matches the range input's thumb inset so both share one time axis. */
const PAD_X = 8;
const TOP = 20;
const BOTTOM = 10;
const GAP_H = 6;

export interface ChartData {
  performance: SignPerformance;
  speeds: SpeedSample[];
  /** Untracked ranges in performance time. */
  untracked: TimeRange[];
  /** Names the shaded part. */
  phaseLabel: string;
}

function el(name: string, attrs: Record<string, string | number>, text?: string): SVGElement {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== undefined) n.textContent = text;
  return n;
}

/** Smallest "round" axis maximum at or above `peak` (m/s). */
export function niceMax(peak: number): number {
  return [0.5, 1, 2, 3, 4, 5].find((m) => peak <= m) ?? Math.ceil(peak);
}

export class SpeedChart {
  private data: ChartData | null = null;
  private readonly svg = el("svg", { "aria-hidden": "true" }) as SVGSVGElement;
  private readonly legend = document.createElement("div");
  private readonly playhead = el("line", { class: "playhead" });
  private readonly hover = el("line", { class: "hover", visibility: "hidden" });
  private readonly rightValue = document.createElement("b");
  private readonly leftValue = document.createElement("b");
  private readonly gapKey = document.createElement("span");
  private width = 0;
  private height = 0;
  private position = 0;
  private hoverT: number | null = null;

  constructor(host: HTMLElement, onSeek: (t: number) => void) {
    this.legend.className = "legend";
    const key = (cls: string, label: string, value?: HTMLElement) => {
      const s = document.createElement("span");
      const i = document.createElement("i");
      i.className = cls;
      s.append(i, label);
      if (value) s.append(" ", value);
      return s;
    };
    this.gapKey.append(key("gap", "Hand not tracked"));
    this.legend.append(key("right", "Signer’s right hand", this.rightValue), key("left", "Left hand", this.leftValue), this.gapKey);
    host.before(this.legend);
    host.append(this.svg);

    const timeAt = (e: PointerEvent) => {
      const box = this.svg.getBoundingClientRect();
      const inner = Math.max(1, box.width - 2 * PAD_X);
      const u = Math.min(1, Math.max(0, (e.clientX - box.left - PAD_X) / inner));
      return u * (this.data?.performance.durationMs ?? 0);
    };
    this.svg.addEventListener("pointerdown", (e) => {
      this.svg.setPointerCapture(e.pointerId);
      onSeek(timeAt(e));
    });
    this.svg.addEventListener("pointermove", (e) => {
      const t = timeAt(e);
      if (e.buttons & 1) onSeek(t);
      this.hoverT = t;
      this.updateMarkers();
    });
    this.svg.addEventListener("pointerleave", () => {
      this.hoverT = null;
      this.updateMarkers();
    });
    new ResizeObserver(() => {
      this.width = host.clientWidth;
      this.height = host.clientHeight;
      this.draw();
    }).observe(host);
  }

  setData(data: ChartData): void {
    this.data = data;
    this.hoverT = null;
    this.gapKey.hidden = data.untracked.length === 0;
    this.draw();
  }

  setPosition(t: number): void {
    this.position = t;
    this.updateMarkers();
  }

  private x(t: number): number {
    const d = this.data?.performance.durationMs || 1;
    return PAD_X + (t / d) * (this.width - 2 * PAD_X);
  }

  private draw(): void {
    const { data, width, height } = this;
    if (!data || width <= 0 || height <= 0) return;
    this.svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const max = niceMax(Math.max(...data.speeds.map((s) => Math.max(s.right, s.left))));
    const base = height - BOTTOM;
    const y = (v: number) => base - (v / max) * (base - TOP);
    const path = (side: "right" | "left") =>
      data.speeds.map((s, i) => `${i ? "L" : "M"}${this.x(s.t).toFixed(1)} ${y(s[side]).toFixed(1)}`).join("");
    const { sign, durationMs } = data.performance;
    const signX = this.x(sign.start);
    const nodes: SVGElement[] = [
      el("rect", { class: "phase", x: signX, y: 0, width: this.x(sign.end) - signX, height: base }),
      el("line", { class: "grid", x1: this.x(0), x2: this.x(durationMs), y1: y(max), y2: y(max) }),
      el("line", { class: "grid", x1: this.x(0), x2: this.x(durationMs), y1: base, y2: base }),
      el("text", { x: this.x(0), y: y(max) - 5 }, `${max} m/s`),
      el("text", { x: signX + 5, y: 14 }, data.phaseLabel),
      el("path", { class: "line left", d: path("left") }),
      el("path", { class: "line right", d: path("right") }),
      ...data.untracked.map((g) =>
        el("rect", { class: "gap", x: this.x(g.start), y: base + 2, width: Math.max(1, this.x(g.end) - this.x(g.start)), height: GAP_H }),
      ),
      this.hover,
      this.playhead,
    ];
    this.svg.replaceChildren(...nodes);
    for (const m of [this.hover, this.playhead]) {
      m.setAttribute("y1", "0");
      m.setAttribute("y2", String(height));
    }
    this.updateMarkers();
  }

  private updateMarkers(): void {
    if (!this.data) return;
    const px = String(this.x(this.position));
    this.playhead.setAttribute("x1", px);
    this.playhead.setAttribute("x2", px);
    this.hover.setAttribute("visibility", this.hoverT === null ? "hidden" : "visible");
    const t = this.hoverT ?? this.position;
    const hx = String(this.x(t));
    this.hover.setAttribute("x1", hx);
    this.hover.setAttribute("x2", hx);
    const { speeds } = this.data;
    const step = speeds.length > 1 ? speeds[1]!.t - speeds[0]!.t : 1;
    const s = speeds[Math.min(speeds.length - 1, Math.round(t / step))]!;
    this.rightValue.textContent = `${s.right.toFixed(1)} m/s`;
    this.leftValue.textContent = `${s.left.toFixed(1)} m/s`;
  }
}
