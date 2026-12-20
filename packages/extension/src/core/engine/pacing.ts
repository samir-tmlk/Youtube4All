/**
 * Keeps signs at a natural speed when a caption leaves more time than they need.
 *
 * The translator spreads the signs over the whole caption, and captions often
 * stay up long after the last word. Instead of signing in slow motion into the
 * silence, the score is compressed towards its start and the avatar then waits.
 * Scores that are tight on time are left alone.
 */

import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { normalizeFingerspellText } from "./fingerspeller";
import { resolveStroke } from "./stroke";

/** Slowest playback, as a multiple of the natural length. */
const MAX_STRETCH = 1.15;
const MIN_SIGN_MS = 420;
const LETTER_MS = 300;
const PAUSE_MS = 220;

export function naturalPace(score: SignScore, getClip: (signId: string) => SignClip | undefined): SignScore {
  const tokens = score.clauses.flatMap((c) => c.tokens);
  if (tokens.length === 0) return score;
  const spell = (text: string) => Math.max(1, normalizeFingerspellText(text).length) * LETTER_MS;
  let natural = 0;
  let given = 0;
  for (const tok of tokens) {
    given += tok.end_ms - tok.start_ms;
    if (tok.kind === "pause") natural += PAUSE_MS;
    else if (tok.kind === "fingerspell") natural += spell(tok.text);
    else {
      const clip = getClip(tok.sign_id);
      const stroke = clip && resolveStroke(clip);
      natural += stroke ? Math.max(MIN_SIGN_MS, stroke.end - stroke.start) : spell(tok.sign_id);
    }
  }
  const scale = (MAX_STRETCH * natural) / given;
  if (!(scale < 1)) return score;
  const origin = Math.min(...tokens.map((t) => t.start_ms));
  const at = (ms: number) => Math.round(origin + (ms - origin) * scale);
  return {
    ...score,
    clauses: score.clauses.map((c) => ({
      ...c,
      tokens: c.tokens.map((t) => ({ ...t, start_ms: at(t.start_ms), end_ms: Math.max(at(t.start_ms) + 1, at(t.end_ms)) })),
    })),
  };
}
