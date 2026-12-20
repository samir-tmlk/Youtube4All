/**
 * Parsers for YouTube `/api/timedtext` responses (json3, srv3, srv1, WebVTT)
 * into contract `CaptionCue`s.
 */

import type { CaptionCue } from "@youtube4all/sign-dsl";

export type TrackKind = "asr" | "standard";

export interface TimedtextUrlInfo {
  videoId: string | null;
  lang: string | null;
  /** Translated-to language when YouTube auto-translates (`tlang`). */
  tlang: string | null;
  kind: TrackKind;
  fmt: string | null;
}

export interface CaptionTrack {
  videoId: string;
  lang: string;
  kind: TrackKind;
  source: "timedtext" | "dom";
  cues: CaptionCue[];
}

export function isTimedtextUrl(url: string): boolean {
  return /\/api\/timedtext(\?|$)/.test(url);
}

export function parseTimedtextUrl(url: string): TimedtextUrlInfo {
  let params: URLSearchParams;
  try {
    params = new URL(url, "https://www.youtube.com").searchParams;
  } catch {
    params = new URLSearchParams();
  }
  return {
    videoId: params.get("v"),
    lang: params.get("lang"),
    tlang: params.get("tlang"),
    kind: params.get("kind") === "asr" ? "asr" : "standard",
    fmt: params.get("fmt"),
  };
}

interface RawCue {
  start: number;
  end: number;
  text: string;
}

const NAMED_ENTITIES: Record<string, string> = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
};

export function decodeEntities(s: string): string {
  return s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, code: string) => {
    if (code[0] === "#") {
      const n = code[1] === "x" || code[1] === "X" ? parseInt(code.slice(2), 16) : parseInt(code.slice(1), 10);
      return Number.isFinite(n) && n > 0 && n < 0x110000 ? String.fromCodePoint(n) : m;
    }
    return NAMED_ENTITIES[code.toLowerCase()] ?? m;
  });
}

function cleanText(s: string): string {
  return decodeEntities(s.replace(/<[^>]*>/g, ""))
    .replace(/\s+/g, " ")
    .trim();
}

/** Hesitations that carry no meaning; they would be fingerspelled. */
const FILLER = /(?<![\p{L}\p{N}'])(?:u+m+|u+h+|e+r+m*|h+m+|m+h*m+)(?![\p{L}\p{N}'])/giu;

/** True for captions without words: "[Music]", ">> (applause)", "*laughs*", "♪♪", "um...". */
export function isSoundOnly(text: string): boolean {
  const words = text.replace(/\[[^\]]*\]|【[^】]*】|\([^)]*\)|\*[^*]*\*/g, " ").replace(FILLER, " ");
  return !/[\p{L}\p{N}]/u.test(words);
}

/** Generous signing time per word, so that shortening a cue never costs a sign. */
const MS_PER_WORD = 1300;
const MS_PER_LETTER = 300;
const MS_PER_SMALL_WORD = 250;
const SIGNING_MARGIN_MS = 700;
const SMALL_WORDS = new Set("a an the of to is are am was were be been do does did and or so that it its it's i'm you're we're they're at on in".split(" "));

/** The longest time it takes to sign `text`. Captions often stay up long after the last word. */
function signingTime(text: string): number {
  let ms = SIGNING_MARGIN_MS;
  for (const word of text.toLowerCase().match(/[\p{L}\p{N}']+/gu) ?? []) {
    ms += SMALL_WORDS.has(word) ? MS_PER_SMALL_WORD : Math.max(MS_PER_WORD, word.length * MS_PER_LETTER);
  }
  return ms;
}

interface Json3Event {
  tStartMs?: number;
  dDurationMs?: number;
  aAppend?: number;
  segs?: Array<{ utf8?: string }>;
}

function parseJson3(body: string): RawCue[] {
  const data = JSON.parse(body) as { events?: Json3Event[] };
  const out: RawCue[] = [];
  for (const ev of data.events ?? []) {
    if (!ev.segs || ev.aAppend) continue;
    const text = cleanText(ev.segs.map((s) => s.utf8 ?? "").join(""));
    if (!text) continue;
    const start = ev.tStartMs ?? 0;
    out.push({ start, end: start + (ev.dDurationMs ?? 0), text });
  }
  return out;
}

function attr(tag: string, name: string): string | null {
  const m = new RegExp(`\\s${name}="([^"]*)"`).exec(tag);
  return m ? m[1]! : null;
}

function parseXml(body: string): RawCue[] {
  const out: RawCue[] = [];
  // srv3: <p t="ms" d="ms">…</p>
  for (const m of body.matchAll(/<p(\s[^>]*)?>([\s\S]*?)<\/p>/g)) {
    const t = Number(attr(m[1] ?? "", "t"));
    const d = Number(attr(m[1] ?? "", "d") ?? 0);
    const text = cleanText(m[2] ?? "");
    if (Number.isFinite(t) && text) out.push({ start: t, end: t + (Number.isFinite(d) ? d : 0), text });
  }
  if (out.length > 0) return out;
  // srv1: <text start="s" dur="s">…</text>
  for (const m of body.matchAll(/<text(\s[^>]*)?>([\s\S]*?)<\/text>/g)) {
    const start = Number(attr(m[1] ?? "", "start")) * 1000;
    const dur = Number(attr(m[1] ?? "", "dur") ?? 0) * 1000;
    const text = cleanText(m[2] ?? "");
    if (Number.isFinite(start) && text) out.push({ start, end: start + (Number.isFinite(dur) ? dur : 0), text });
  }
  return out;
}

function vttTime(s: string): number {
  const parts = s.trim().split(":").map(Number);
  let secs = 0;
  for (const p of parts) secs = secs * 60 + p;
  return secs * 1000;
}

function parseVtt(body: string): RawCue[] {
  const out: RawCue[] = [];
  for (const block of body.replace(/\r\n?/g, "\n").split(/\n{2,}/)) {
    const lines = block.split("\n");
    const ti = lines.findIndex((l) => l.includes("-->"));
    if (ti < 0) continue;
    const [a, b] = lines[ti]!.split("-->");
    const start = vttTime(a ?? "");
    const end = vttTime((b ?? "").trim().split(/\s+/)[0] ?? "");
    const text = cleanText(lines.slice(ti + 1).join(" "));
    if (Number.isFinite(start) && Number.isFinite(end) && text) out.push({ start, end, text });
  }
  return out;
}

/**
 * Normalizes raw cues: sorts, drops empty and sound-only captions, merges
 * consecutive duplicates (rolling ASR windows), and clamps each cue so it
 * never overlaps the next one nor lasts longer than signing its words takes
 * (the signs would otherwise be stretched over the silence that follows).
 */
export function finalizeCues(raw: RawCue[], idPrefix = "yt"): CaptionCue[] {
  const sorted = raw
    .filter((c) => c.text && !isSoundOnly(c.text) && Number.isFinite(c.start))
    .sort((a, b) => a.start - b.start);
  const merged: RawCue[] = [];
  for (const c of sorted) {
    const prev = merged[merged.length - 1];
    if (prev && prev.text === c.text && c.start <= prev.end + 50) {
      prev.end = Math.max(prev.end, c.end);
      continue;
    }
    merged.push({ ...c });
  }
  const cues: CaptionCue[] = [];
  for (let i = 0; i < merged.length; i++) {
    const c = merged[i]!;
    const next = merged[i + 1];
    const start = Math.max(0, Math.round(c.start));
    let end = Math.round(c.end > c.start ? c.end : c.start + 2000);
    if (next) end = Math.min(end, Math.round(next.start));
    end = Math.min(end, start + signingTime(c.text));
    if (end <= start) end = start + 1;
    cues.push({ cue_id: `${idPrefix}-${start}-${i}`, start_ms: start, end_ms: end, text: c.text });
  }
  return cues;
}

/** Parses any supported timedtext body; returns [] for empty/unsupported input. */
export function parseTimedtextBody(body: string, idPrefix = "yt"): CaptionCue[] {
  const trimmed = body.trim();
  if (!trimmed) return [];
  try {
    if (trimmed.startsWith("{")) return finalizeCues(parseJson3(trimmed), idPrefix);
    if (trimmed.startsWith("WEBVTT")) return finalizeCues(parseVtt(trimmed), idPrefix);
    if (trimmed.startsWith("<")) return finalizeCues(parseXml(trimmed), idPrefix);
  } catch {
    return [];
  }
  return [];
}
