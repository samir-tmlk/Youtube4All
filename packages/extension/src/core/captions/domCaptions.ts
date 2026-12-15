/**
 * DOM fallback caption source: watches YouTube's rendered caption lines
 * (`.ytp-caption-segment`) when no `timedtext` track could be captured.
 *
 * Lines are emitted once they have been stable for `stableMs`. Rolling ASR
 * captions that grow word by word only emit their new suffix, so words are
 * not signed twice.
 */

import type { CaptionCue } from "@youtube4all/sign-dsl";

export interface DomCaptionOptions {
  /** Current video time in ms. */
  now(): number;
  onCue(cue: CaptionCue): void;
  stableMs?: number;
  /** Lower bound for the estimated duration of a live cue. */
  minDurationMs?: number;
  /** Estimated speaking time per word. */
  msPerWord?: number;
}

interface PendingLine {
  text: string;
  firstSeen: number;
  lastChange: number;
}

const SEGMENT_SELECTOR = ".ytp-caption-segment";
const LINE_SELECTOR = ".caption-visual-line";

export function readCaptionLines(root: ParentNode): string[] {
  const lines = Array.from(root.querySelectorAll(LINE_SELECTOR));
  const texts =
    lines.length > 0
      ? lines.map((l) =>
          Array.from(l.querySelectorAll(SEGMENT_SELECTOR))
            .map((s) => s.textContent ?? "")
            .join(" "),
        )
      : Array.from(root.querySelectorAll(SEGMENT_SELECTOR)).map((s) => s.textContent ?? "");
  return texts.map((t) => t.replace(/\s+/g, " ").trim()).filter(Boolean);
}

export class DomCaptionObserver {
  private observer: MutationObserver | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private pending = new Map<string, PendingLine>();
  private recent: Array<{ text: string; at: number }> = [];
  private counter = 0;
  private readonly stableMs: number;
  private readonly minDurationMs: number;
  private readonly msPerWord: number;

  constructor(
    private readonly root: HTMLElement,
    private readonly opts: DomCaptionOptions,
  ) {
    this.stableMs = opts.stableMs ?? 450;
    this.minDurationMs = opts.minDurationMs ?? 1200;
    this.msPerWord = opts.msPerWord ?? 330;
  }

  start(): void {
    if (this.observer) return;
    this.observer = new MutationObserver(() => this.scan());
    this.observer.observe(this.root, { childList: true, subtree: true, characterData: true });
    this.timer = setInterval(() => this.flush(), 150);
    this.scan();
  }

  stop(): void {
    this.observer?.disconnect();
    this.observer = null;
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.pending.clear();
  }

  reset(): void {
    this.pending.clear();
    this.recent = [];
  }

  /** Reads the current caption lines (exposed for tests). */
  scan(): void {
    const t = this.opts.now();
    const lines = readCaptionLines(this.root);
    for (const text of lines) {
      const existing = this.pending.get(text);
      if (!existing) this.pending.set(text, { text, firstSeen: t, lastChange: performance.now() });
    }
    // Lines that grew into a longer line are superseded.
    for (const key of [...this.pending.keys()]) {
      if (!lines.includes(key) && lines.some((l) => l.startsWith(key))) this.pending.delete(key);
    }
  }

  /** Emits lines that have been stable long enough (exposed for tests). */
  flush(wallNow = performance.now()): void {
    for (const [key, line] of this.pending) {
      if (wallNow - line.lastChange < this.stableMs) continue;
      this.pending.delete(key);
      const text = this.novelSuffix(line.text);
      if (!text) continue;
      const words = text.split(" ").length;
      const start = Math.round(line.firstSeen);
      const end = start + Math.max(this.minDurationMs, words * this.msPerWord);
      this.opts.onCue({ cue_id: `dom-${start}-${this.counter++}`, start_ms: start, end_ms: Math.round(end), text });
    }
  }

  private novelSuffix(text: string): string {
    const now = performance.now();
    this.recent = this.recent.filter((r) => now - r.at < 15_000);
    if (this.recent.some((r) => r.text === text)) return "";
    // Strip the longest previously emitted prefix (rolling ASR lines grow word by word).
    let prefix = "";
    for (const r of this.recent) if (text.startsWith(r.text) && r.text.length > prefix.length) prefix = r.text;
    this.recent.push({ text, at: now });
    return text.slice(prefix.length).trim();
  }
}
