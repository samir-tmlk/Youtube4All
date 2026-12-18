/**
 * One sign (or one fingerspelled word) as a short performance: the engine's own
 * preparation, the sign at its natural speed, then the return to rest. It uses
 * the extension's MotionScheduler, so the studio shows the same motion engine
 * that YouTube viewers see.
 */

import type { SignClip, SignScore, SignToken } from "@youtube4all/sign-dsl";
import { normalizeFingerspellText } from "@/core/engine/fingerspeller";
import { palmPosition } from "@/core/engine/kinematics";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import type { Pose } from "@/core/engine/pose";
import { resolveStroke } from "@/core/engine/stroke";
import { type Vec3, vLength, vSub } from "@/core/math/quat";
import type { TimeRange } from "./quality";

/** Room for the engine's longest preparation (650 ms) and hold + return (830 ms). */
const LEAD_MS = 700;
const TAIL_MS = 900;
const LETTER_MS = 300;
const MAX_LETTERS = 24;

export interface SpeedSample {
  t: number;
  right: number;
  left: number;
}

export interface SignPerformance {
  durationMs: number;
  /** When the sign itself plays, in performance time. */
  sign: TimeRange;
  frameMs: number;
  /** Added to performance time to get clip time (null when fingerspelling). */
  clipOffsetMs: number | null;
  sample(t: number): Pose;
  letterAt(t: number): string | null;
}

function schedule(token: SignToken, clip?: SignClip): MotionScheduler {
  const scheduler = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
  const score: SignScore = {
    version: "1.0",
    language: "ASL",
    cue_id: "studio",
    cue_start_ms: token.start_ms,
    cue_end_ms: token.end_ms,
    source_text: "",
    clauses: [
      {
        non_manual: {
          sentence_type: "statement",
          eyebrows: "neutral",
          head_motion: "neutral",
          negation: false,
          intensity: 0.5,
        },
        tokens: [token],
      },
    ],
  };
  scheduler.addScore(score);
  return scheduler;
}

export function performSign(clip: SignClip): SignPerformance {
  const stroke = resolveStroke(clip);
  const sign = { start: LEAD_MS, end: LEAD_MS + stroke.end - stroke.start };
  const scheduler = schedule(
    {
      kind: "sign",
      sign_id: clip.sign_id,
      start_ms: sign.start,
      end_ms: sign.end,
      locus: "center",
      dominant_hand: clip.anchor_hand ?? "right",
    },
    clip,
  );
  return {
    durationMs: sign.end + TAIL_MS,
    sign,
    frameMs: 1000 / clip.fps,
    clipOffsetMs: stroke.start - sign.start,
    sample: (t) => scheduler.sample(t),
    letterAt: () => null,
  };
}

/** Letters and digits that can be fingerspelled from free text, or "" if none. */
export function spellable(text: string): string {
  return normalizeFingerspellText(text).slice(0, MAX_LETTERS).join("");
}

export function performFingerspelling(text: string): SignPerformance {
  const letters = spellable(text);
  if (!letters) throw new Error("Nothing to fingerspell");
  const sign = { start: LEAD_MS, end: LEAD_MS + Math.max(600, letters.length * LETTER_MS) };
  const scheduler = schedule({
    kind: "fingerspell",
    text: letters,
    start_ms: sign.start,
    end_ms: sign.end,
    locus: "center",
    dominant_hand: "right",
  });
  return {
    durationMs: sign.end + TAIL_MS,
    sign,
    frameMs: 1000 / 30,
    clipOffsetMs: null,
    sample: (t) => scheduler.sample(t),
    letterAt: (t) => scheduler.describe(t)?.letter ?? null,
  };
}

/** Palm speed of both hands (m/s) over the performance, by central differences. */
export function palmSpeeds(p: SignPerformance, stepMs = 20): SpeedSample[] {
  const times: number[] = [];
  for (let t = 0; t < p.durationMs; t += stepMs) times.push(t);
  times.push(p.durationMs);
  const palms = times.map((t) => {
    const bones = p.sample(t).bones;
    return { right: palmPosition("right", bones), left: palmPosition("left", bones) };
  });
  const speed = (a: Vec3, b: Vec3, dt: number) => (dt > 0 ? (1000 * vLength(vSub(b, a))) / dt : 0);
  return times.map((t, i) => {
    const a = Math.max(0, i - 1);
    const b = Math.min(times.length - 1, i + 1);
    const dt = times[b]! - times[a]!;
    return {
      t,
      right: speed(palms[a]!.right, palms[b]!.right, dt),
      left: speed(palms[a]!.left, palms[b]!.left, dt),
    };
  });
}
