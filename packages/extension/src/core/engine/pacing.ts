/**
 * Plays signs at a steady, natural speed across captions, the way an interpreter does.
 *
 * The translator times each caption on its own, spreading its signs over the
 * caption's window. Automatic captions are short (a few words over one or two
 * seconds), so the same sign could play at 2-3x in one caption and in slow
 * motion in the next. Interpreters instead keep their own pace and run a little
 * behind the speaker, catching up in pauses.
 *
 * So the captions are paced as a chain, in video order:
 * - a caption's signs start when it is spoken, or when the previous caption's
 *   signs are done if that is later (never before the words are said);
 * - signs play at their natural length, one after the other, and the avatar
 *   waits at rest when they are done (no slow motion);
 * - when the signing would end after its caption, it speeds up smoothly with the
 *   lag, reaching `MAX_SPEED` at `LAG_MS` behind;
 * - to stay within `HARD_LAG_MS`, it first leaves out what carries least
 *   (pauses, function signs such as FOR or THAT, a sign repeated right after
 *   itself, then short spelled words; never content signs, numbers or names),
 *   as interpreters do, and speeds up to
 *   at most `RUSH_SPEED`. Faster signing cannot be read, so past that the lag
 *   grows instead, until the next pause in the speech;
 * - names (`is_name`: names, places, brands, acronyms, numbers) are never left
 *   out and play at their natural speed: a name spelled fast cannot be read, so
 *   the catch-up comes from the other signs.
 *
 * Every caption's timing depends only on the captions before it, so the result
 * is the same whatever order translations arrive in, and after any seek.
 */

import type { SignClip, SignScore, SignToken } from "@youtube4all/sign-dsl";
import { normalizeFingerspellText } from "./fingerspeller";
import { resolveStroke } from "./stroke";

/** How far the signing may run behind its caption before it speeds up (ms). */
export const LAG_MS = 1200;
/** Fastest comfortable playback, as a multiple of natural speed. */
export const MAX_SPEED = 1.3;
/** Lag the signing tries hard not to exceed (ms). */
export const HARD_LAG_MS = 2500;
/** Fastest playback at all, used only to stay within `HARD_LAG_MS`. */
export const RUSH_SPEED = 1.6;
/** Low-information signs, left out first when the signing falls behind (as in the translator). */
const FUNCTION_SIGNS = new Set(
  "AND FOR THE A AN TO OF IN ON AT WITH THAT THIS THESE THOSE IS ARE WAS WERE BE BEEN OR BUT SO THEN IF AS BY FROM ABOUT ALSO VERY JUST REALLY WELL OKAY MAYBE STILL EVEN ONLY TOO INTO OVER".split(" "),
);
const MIN_SIGN_MS = 420;
const LETTER_MS = 300;
const PAUSE_MS = 220;
/** Between two signs of a caption, and between captions (ms). */
const TOKEN_GAP_MS = 65;
const CUE_GAP_MS = 120;

type GetClip = (signId: string) => SignClip | undefined;

/** How long a token takes at natural speed (ms). */
export function naturalMs(tok: SignToken, getClip: GetClip): number {
  const spell = (text: string) => Math.max(1, normalizeFingerspellText(text).length) * LETTER_MS;
  if (tok.kind === "pause") return PAUSE_MS;
  if (tok.kind === "fingerspell") return spell(tok.text);
  const clip = getClip(tok.sign_id);
  const stroke = clip && resolveStroke(clip);
  return stroke ? Math.max(MIN_SIGN_MS, stroke.end - stroke.start) : spell(tok.sign_id);
}

/**
 * Times one caption's signs, given where the previous caption's signing ends
 * (`null` for none). Returns the paced score and where its signing ends.
 */
export function paceScore(score: SignScore, prevEnd: number | null, getClip: GetClip): { score: SignScore; end: number } {
  const all = score.clauses.flatMap((c) => c.tokens);
  if (all.length === 0) return { score, end: prevEnd ?? score.cue_start_ms };
  const spoken = Math.min(...all.map((t) => t.start_ms));
  const spokenEnd = Math.max(score.cue_end_ms, ...all.map((t) => t.end_ms));
  const start = Math.max(spoken, prevEnd === null ? -Infinity : prevEnd + CUE_GAP_MS);
  const natural = new Map(all.map((t) => [t, naturalMs(t, getClip)]));

  const kept = new Set(all);
  // Names keep their natural length; only the other signs speed up.
  const fixed = () => [...kept].reduce((a, t) => a + (t.is_name ? natural.get(t)! : 0), 0);
  const flex = () => [...kept].reduce((a, t) => a + (t.is_name ? 0 : natural.get(t)!), 0);
  const room = (lag: number) => spokenEnd + lag - start - TOKEN_GAP_MS * (kept.size - 1) - fixed();
  const need = (lag: number) => flex() / Math.max(1, room(lag));

  // Speed, as a multiple of natural, set like a spring: the further behind the
  // signing would end, the faster, up to MAX_SPEED at LAG_MS. It eases into a
  // faster pace instead of jumping when the lag reaches a threshold.
  const lagAt = (v: number) => start + fixed() + flex() / v + TOKEN_GAP_MS * (kept.size - 1) - spokenEnd;
  const pull = (v: number) => 1 + (MAX_SPEED - 1) * Math.min(1, Math.max(0, lagAt(v) / LAG_MS)) - v;
  let speed = 1;
  if (pull(1) > 0) {
    let lo = 1;
    let hi = MAX_SPEED;
    for (let i = 0; i < 24; i++) {
      const mid = (lo + hi) / 2;
      if (pull(mid) > 0) lo = mid;
      else hi = mid;
    }
    speed = lo;
  }
  if (need(HARD_LAG_MS) > speed) {
    for (const t of dropOrder(all, score.source_text)) {
      if (need(HARD_LAG_MS) <= MAX_SPEED || kept.size === 1) break;
      kept.delete(t);
    }
    speed = Math.min(RUSH_SPEED, Math.max(speed, need(HARD_LAG_MS)));
  }

  let cursor = start;
  const clauses = score.clauses
    .map((c) => ({
      ...c,
      tokens: c.tokens
        .filter((t) => kept.has(t))
        .map((t) => {
          const begin = Math.round(cursor);
          const end = Math.max(begin + 1, Math.round(cursor + natural.get(t)! / (t.is_name ? 1 : speed)));
          cursor = end + TOKEN_GAP_MS;
          return { ...t, start_ms: begin, end_ms: end };
        }),
    }))
    .filter((c) => c.tokens.length > 0);
  const end = Math.round(cursor - TOKEN_GAP_MS);
  return { score: { ...score, cue_end_ms: Math.max(score.cue_end_ms, end), clauses }, end };
}

/**
 * Tokens in the order they are left out when the signing falls behind: pauses,
 * function signs, adjacent repeats, then spelled words, shortest first (LET
 * before RECIPE). Content signs and names are never left out: tokens the
 * translator flagged `is_name`, plus numbers and capitalised words as a hint
 * when a score carries no flags (older servers, the offline fallback).
 */
function dropOrder(tokens: SignToken[], sourceText: string): SignToken[] {
  const names = spelledNames(sourceText);
  const droppable = tokens.filter((t) => !t.is_name);
  const pauses = droppable.filter((t) => t.kind === "pause");
  const functions = droppable.filter((t) => t.kind === "sign" && FUNCTION_SIGNS.has(t.sign_id));
  const repeats = tokens.filter((t, i) => !t.is_name && t.kind === "sign" && i > 0 && tokens[i - 1]!.kind === "sign" && (tokens[i - 1] as typeof t).sign_id === t.sign_id);
  const spelled = droppable
    .filter((t): t is Extract<SignToken, { kind: "fingerspell" }> => t.kind === "fingerspell")
    .filter((t) => !/[0-9]/.test(t.text) && !names.has(t.text.toUpperCase()))
    .sort((a, b) => a.text.length - b.text.length);
  return [...new Set([...pauses, ...functions, ...repeats, ...spelled])];
}

/**
 * Words of the caption written with a capital (likely names), uppercased as
 * they are spelled. A caption in all caps (3+ words) gives no such hint.
 */
function spelledNames(sourceText: string): Set<string> {
  const words = sourceText.match(/[A-Za-z0-9']+/g) ?? [];
  const letters = sourceText.replace(/[^A-Za-z]/g, "");
  const upper = letters.replace(/[^A-Z]/g, "").length;
  if (words.length >= 3 && upper > 0.6 * letters.length) return new Set();
  return new Set(words.filter((w) => /^[A-Z]/.test(w)).map((w) => w.replace(/'/g, "").toUpperCase()));
}

/** Paces a whole track (any order in, video order out). */
export function paceTrack(scores: readonly SignScore[], getClip: GetClip): SignScore[] {
  const pacer = new TrackPacer(getClip);
  for (const s of scores) pacer.add(s);
  return pacer.scores();
}

/**
 * Keeps a track paced as translations arrive, in any order. `add` returns the
 * scores whose timing is new or changed, to hand to the scheduler.
 */
export class TrackPacer {
  private raw: SignScore[] = [];
  private readonly paced = new Map<string, { score: SignScore; end: number }>();

  constructor(private readonly getClip: GetClip) {}

  add(score: SignScore): SignScore[] {
    this.raw = this.raw.filter((s) => s.cue_id !== score.cue_id);
    this.paced.delete(score.cue_id);
    let at = this.raw.findIndex((s) => s.cue_start_ms > score.cue_start_ms);
    if (at < 0) at = this.raw.length;
    this.raw.splice(at, 0, score);

    const changed: SignScore[] = [];
    let prevEnd = at > 0 ? this.paced.get(this.raw[at - 1]!.cue_id)!.end : null;
    for (let i = at; i < this.raw.length; i++) {
      const id = this.raw[i]!.cue_id;
      const next = paceScore(this.raw[i]!, prevEnd, this.getClip);
      const old = this.paced.get(id);
      // Later captions only move if this one's end did.
      if (i > at && old && old.end === next.end && sameTiming(old.score, next.score)) break;
      this.paced.set(id, next);
      changed.push(next.score);
      prevEnd = next.end;
    }
    return changed;
  }

  scores(): SignScore[] {
    return this.raw.map((s) => this.paced.get(s.cue_id)!.score);
  }

  clear(): void {
    this.raw = [];
    this.paced.clear();
  }
}

function sameTiming(a: SignScore, b: SignScore): boolean {
  const ta = a.clauses.flatMap((c) => c.tokens);
  const tb = b.clauses.flatMap((c) => c.tokens);
  return ta.length === tb.length && ta.every((t, i) => t.start_ms === tb[i]!.start_ms && t.end_ms === tb[i]!.end_ms);
}
