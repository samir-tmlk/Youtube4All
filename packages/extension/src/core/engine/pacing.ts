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
 * - hold the last pose after sentence punctuation or 300 ms of silence.
 *   Drop the hold after optional words but before skipping content signs
 *   (sentence pauses in Al-khazraji, Dingman & Huenerfauth, CHI 2020);
 * - signs play at their natural length, one after the other, and the avatar
 *   waits at rest when they are done (no slow motion);
 * - when the signing would end after its caption, it speeds up smoothly with the
 *   lag, reaching `MAX_SPEED` at `LAG_MS` behind;
 * - to stay within `HARD_LAG_MS`, it first leaves out what carries least
 *   (pauses, function signs such as FOR or THAT, a sign repeated right after
 *   itself, then short spelled words);
 * - if even the fastest readable playback would exceed MAX_LAG_MS, skip
 *   the oldest remaining material until the rest fits. Names, numbers and
 *   negations can exceed the ceiling and always survive;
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

/** Lag at which playback reaches the speed cap (ms). */
export const LAG_MS = 1200;
/** Fastest comfortable playback, as a multiple of natural speed. */
export const MAX_SPEED = 1.25;
/** Lag the signing tries hard not to exceed (ms). */
export const HARD_LAG_MS = 2500;
/** Maximum backlog before skipping old content, in milliseconds. */
export const MAX_LAG_MS = 6000;
/** Low-information signs, left out first when the signing falls behind (as in the translator). */
const FUNCTION_SIGNS = new Set(
  "AND FOR THE A AN TO OF IN ON AT WITH THAT THIS THESE THOSE IS ARE WAS WERE BE BEEN OR BUT SO THEN IF AS BY FROM ABOUT ALSO VERY JUST REALLY WELL OKAY MAYBE STILL EVEN ONLY TOO INTO OVER".split(" "),
);
// At full catch-up, a short stroke still has 425 ms after the 175 ms blend.
const MIN_SIGN_MS = 600;
const NATURAL_SIGN_MS = 665;
const LETTER_MS = 300;
const PAUSE_MS = 220;
/** Between two signs of a caption, and between captions (ms). */
const TOKEN_GAP_MS = 65;
const CUE_GAP_MS = TOKEN_GAP_MS;
export const SENTENCE_REST_MS = 300;
// Local playback metadata only. Symbols never enter the Sign DSL JSON.
export const sentenceRest = Symbol("sentenceRest");
const SPEECH_BREAK_MS = 300;
const SENTENCE_END = /[.!?]["'”’)]*\s*$/;

type GetClip = (signId: string) => SignClip | undefined;

/** How long a token takes at natural speed (ms). */
export function naturalMs(tok: SignToken, getClip: GetClip): number {
  const spell = (text: string) => Math.max(1, normalizeFingerspellText(text).length) * LETTER_MS;
  if (tok.kind === "pause") return PAUSE_MS;
  if (tok.kind === "fingerspell") return spell(tok.text);
  const clip = getClip(tok.sign_id);
  const stroke = clip && resolveStroke(clip);
  return stroke ? Math.max(NATURAL_SIGN_MS, stroke.end - stroke.start) : spell(tok.sign_id);
}

/**
 * Times one caption's signs, given where the previous caption's signing ends
 * (`null` for none). Returns the paced score and where its signing ends.
 */
export function paceScore(
  score: SignScore,
  prevEnd: number | null,
  getClip: GetClip,
  previous?: SignScore,
): { score: SignScore; end: number } {
  const all = score.clauses.flatMap((c) => c.tokens);
  if (all.length === 0) return { score, end: prevEnd ?? score.cue_start_ms };
  const spoken = Math.min(...all.map((t) => t.start_ms));
  const spokenEnd = Math.max(score.cue_end_ms, ...all.map((t) => t.end_ms));
  const start = Math.max(spoken, prevEnd === null ? -Infinity : prevEnd + CUE_GAP_MS);
  const boundary = previous && prevEnd !== null &&
    (SENTENCE_END.test(previous.source_text) || spoken - previous.cue_end_ms >= SPEECH_BREAK_MS);
  // Clauses have no text. Only infer internal boundaries when the sentence
  // count agrees with the translator's split (it can also split conjunctions).
  const aligned = score.clauses.length > 1 &&
    score.source_text.trim().split(/(?<=[.!?])\s+/).length === score.clauses.length;
  const natural = new Map(all.map((t) => [t, naturalMs(t, getClip)]));

  const kept = new Set(all);
  // A zero-cost hold still needs the scheduler marker when speech already
  // left enough time. Recompute the first surviving sign after optional cuts.
  const rests = new Map<SignToken, number>();
  function planRests() {
    rests.clear();
    if (!boundary && !aligned) return;
    let first = true;
    for (const clause of score.clauses) {
      const token = clause.tokens.find((t) => kept.has(t) && t.kind !== "pause");
      if (!token) continue;
      if (first && boundary && prevEnd !== null) {
        rests.set(token, Math.max(0, prevEnd + CUE_GAP_MS + SENTENCE_REST_MS - start));
      } else if (!first && aligned) {
        rests.set(token, SENTENCE_REST_MS);
      }
      first = false;
    }
  }
  planRests();
  const duration = (t: SignToken, speed: number) => {
    const ms = natural.get(t)!;
    if (t.is_name) return ms;
    return Math.max(t.kind === "sign" ? MIN_SIGN_MS : 1, Math.ceil(ms / speed));
  };
  const lagAt = (v: number) =>
    start + [...kept].reduce((sum, t) => sum + duration(t, v) + (rests.get(t) ?? 0), 0)
    + TOKEN_GAP_MS * (kept.size - 1) - spokenEnd;
  if (lagAt(1) > HARD_LAG_MS) {
    const names = spelledNames(score.source_text);
    const droppable = all.filter((t) => canDrop(t, names));
    for (const t of dropOrder(all, droppable)) {
      if (lagAt(1) <= HARD_LAG_MS || kept.size === 1) break;
      kept.delete(t);
      planRests();
    }
    // Keep a rest if normal catch-up can absorb it without a growing backlog.
    if (lagAt(MAX_SPEED) > HARD_LAG_MS) rests.clear();

    // Work in whole milliseconds, including the gap removed with each token.
    // Reuse the previous end for a skipped cue so it adds no phantom gap.
    let excess = lagAt(MAX_SPEED) - MAX_LAG_MS;
    for (const t of droppable) {
      if (excess <= 0) break;
      if (kept.delete(t)) excess -= duration(t, MAX_SPEED) + TOKEN_GAP_MS;
    }
    if (!kept.size) return { score: { ...score, clauses: [] }, end: prevEnd ?? spoken - CUE_GAP_MS };
  }

  // Speed, as a multiple of natural, set like a spring: the further behind the
  // signing would end, the faster, up to MAX_SPEED at LAG_MS. It eases into a
  // faster pace instead of jumping when the lag reaches a threshold.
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
    // Rounding up a near-maximum duration can otherwise miss the ceiling by 1 ms.
    speed = lagAt(lo) > MAX_LAG_MS ? MAX_SPEED : lo;
  }

  let cursor = start;
  const clauses = score.clauses
    .map((c) => ({
      ...c,
      tokens: c.tokens
        .filter((t) => kept.has(t))
        .map((t) => {
          cursor += rests.get(t) ?? 0;
          const begin = Math.round(cursor);
          const end = begin + duration(t, speed);
          cursor = end + TOKEN_GAP_MS;
          const token = { ...t, start_ms: begin, end_ms: end };
          return rests.has(t) ? { ...token, [sentenceRest]: true } : token;
        }),
    }))
    .filter((c) => c.tokens.length > 0);
  const end = Math.round(cursor - TOKEN_GAP_MS);
  return { score: { ...score, cue_end_ms: Math.max(score.cue_end_ms, end), clauses }, end };
}

function canDrop(t: SignToken, names: Set<string>): boolean {
  if (t.is_name) return false;
  if (t.kind === "pause") return true;
  const word = t.kind === "sign" ? t.sign_id : t.text.toUpperCase();
  if (t.kind === "fingerspell" && names.has(word)) return false;
  return !/^(NOT|NO|NEVER)$|[0-9]/.test(word);
}

/** Optional material first. The ceiling handles the remaining content in source order. */
function dropOrder(tokens: SignToken[], droppable: SignToken[]): SignToken[] {
  const pauses = droppable.filter((t) => t.kind === "pause");
  const functions = droppable.filter((t) => t.kind === "sign" && FUNCTION_SIGNS.has(t.sign_id));
  const optional = new Set(droppable);
  const repeats = tokens.filter((t, i) => {
    const prev = tokens[i - 1];
    return optional.has(t) && t.kind === "sign" && prev?.kind === "sign" && prev.sign_id === t.sign_id;
  });
  const spelled = droppable
    .filter((t): t is Extract<SignToken, { kind: "fingerspell" }> => t.kind === "fingerspell")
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
    let at = this.raw.findIndex((s) =>
      s.cue_start_ms > score.cue_start_ms || (s.cue_start_ms === score.cue_start_ms && s.cue_id > score.cue_id),
    );
    if (at < 0) at = this.raw.length;
    this.raw.splice(at, 0, score);

    const changed: SignScore[] = [];
    let prevEnd = at > 0 ? this.paced.get(this.raw[at - 1]!.cue_id)!.end : null;
    for (let i = at; i < this.raw.length; i++) {
      const id = this.raw[i]!.cue_id;
      const next = paceScore(this.raw[i]!, prevEnd, this.getClip, this.raw[i - 1]);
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
  return ta.length === tb.length && ta.every((t, i) =>
    t.start_ms === tb[i]!.start_ms && t.end_ms === tb[i]!.end_ms &&
    (sentenceRest in t) === (sentenceRest in tb[i]!),
  );
}
