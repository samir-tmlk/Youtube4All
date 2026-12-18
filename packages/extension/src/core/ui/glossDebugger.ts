/**
 * Side panel gloss debugger rendering. Pure layout helpers plus a DOM
 * renderer that only uses textContent (caption text is untrusted).
 */

import type { NonManualMarkers } from "@youtube4all/sign-dsl";
import type { DebugSegment, DebugSnapshot } from "../debug";

export function formatMs(ms: number): string {
  const sign = ms < 0 ? "-" : "";
  const total = Math.abs(ms) / 1000;
  const m = Math.floor(total / 60);
  const s = total - m * 60;
  return `${sign}${m}:${s.toFixed(2).padStart(5, "0")}`;
}

export interface TimelineItem {
  segment: DebugSegment;
  /** Percent of the timeline width. */
  left: number;
  width: number;
  active: boolean;
}

export interface TimelineLayout {
  items: TimelineItem[];
  /** Playhead position in percent. */
  playhead: number;
}

/** Lays out segments over [now - before, now + after] as percentages. */
export function layoutTimeline(snap: DebugSnapshot, beforeMs = 2000, afterMs = 6000): TimelineLayout {
  const lo = snap.nowMs - beforeMs;
  const span = beforeMs + afterMs;
  const pct = (t: number) => ((t - lo) / span) * 100;
  const items = snap.segments
    .filter((s) => s.end > lo && s.start < lo + span)
    .map((s) => {
      const left = Math.max(0, pct(s.start));
      const right = Math.min(100, pct(s.end));
      return { segment: s, left, width: Math.max(0.5, right - left), active: snap.nowMs >= s.start && snap.nowMs < s.end };
    });
  return { items, playhead: pct(snap.nowMs) };
}

/** Compact labels for the clause's non-manual markers (neutral values omitted). */
export function nonManualChips(nm: NonManualMarkers): string[] {
  const chips: string[] = [nm.sentence_type.replace(/_/g, " ")];
  if (nm.eyebrows !== "neutral") chips.push(`brows ${nm.eyebrows}`);
  if (nm.head_motion !== "neutral") chips.push(`head ${nm.head_motion.replace(/_/g, " ")}`);
  if (nm.negation) chips.push("negation");
  if (nm.mouth_morpheme !== "neutral") chips.push(`mouth ${nm.mouth_morpheme}`);
  chips.push(`intensity ${nm.intensity.toFixed(2)}`);
  return chips;
}

export function clipLabel(s: DebugSegment): string {
  if (s.kind === "fingerspell") return s.fallback ? "missing → spelled" : "spelled";
  if (!s.clipWindow || s.clipDurationMs === null) return "clip";
  const [a, b] = s.clipWindow;
  return s.stroke === "full" ? `full ${s.clipDurationMs}ms` : `${a}–${b}/${s.clipDurationMs} ${s.stroke}`;
}

export interface DebuggerElements {
  container: HTMLElement;
  empty: HTMLElement;
  clock: HTMLElement;
  status: HTMLElement;
  gloss: HTMLElement;
  letter: HTMLElement;
  source: HTMLElement;
  nm: HTMLElement;
  timeline: HTMLElement;
  rows: HTMLElement;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  return e;
}

export function renderDebugger(ui: DebuggerElements, snap: DebugSnapshot | null, emptyText?: string): void {
  ui.container.hidden = !snap;
  ui.empty.hidden = !!snap;
  if (!snap) {
    if (emptyText) ui.empty.textContent = emptyText;
    return;
  }
  ui.clock.textContent = `${formatMs(snap.nowMs)} · ${snap.playing ? "playing" : "paused"} · ${snap.playbackRate}×`;
  ui.status.textContent = snap.status || snap.mode;
  ui.gloss.textContent = snap.active?.label ?? "—";
  ui.letter.textContent = snap.active?.letter ?? "";
  ui.source.textContent = snap.active?.sourceText ?? "";

  const clause = snap.clauses.find((c) => snap.nowMs >= c.start && snap.nowMs <= c.end);
  ui.nm.replaceChildren(...(clause ? nonManualChips(clause.nm).map((c) => el("span", c)) : []));

  const layout = layoutTimeline(snap);
  const blocks = layout.items.map((it) => {
    const d = el("div", it.segment.label);
    d.className = "seg";
    d.style.left = `${it.left}%`;
    d.style.width = `${it.width}%`;
    d.dataset.kind = it.segment.kind;
    d.dataset.fallback = String(it.segment.fallback);
    d.dataset.active = String(it.active);
    d.title = `${it.segment.label} ${formatMs(it.segment.start)}–${formatMs(it.segment.end)}`;
    return d;
  });
  const head = el("div");
  head.className = "playhead";
  head.style.left = `${layout.playhead}%`;
  ui.timeline.replaceChildren(...blocks, head);

  ui.rows.replaceChildren(
    ...snap.segments.map((s) => {
      const tr = el("tr");
      tr.dataset.active = String(snap.nowMs >= s.start && snap.nowMs < s.end);
      tr.dataset.past = String(s.end <= snap.nowMs);
      tr.append(
        el("td", formatMs(s.start)),
        el("td", s.label),
        el("td", s.locus.replace(/_/g, " ")),
        el("td", s.hand),
        el("td", clipLabel(s)),
      );
      return tr;
    }),
  );
}
