/**
 * What the avatar performs in a captured video, and when: the same motion
 * engine and pacing as the overlay, on a timeline that starts with the video.
 */

import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { naturalPace } from "@/core/engine/pacing";
import type { Pose } from "@/core/engine/pose";
import { resolveStroke } from "@/core/engine/stroke";

/** Room for the way from rest into the first sign and from the last one back to rest. */
const LEAD_MS = 700;
const TAIL_MS = 900;

/** A sign or fingerspelled word as it appears in the video (times from its first frame). */
export interface CapturedToken {
  kind: "sign" | "fingerspell";
  sign_id?: string;
  text?: string;
  cue_id: string;
  start_ms: number;
  end_ms: number;
  dominant_hand: string;
  locus: string;
}

export interface Capture {
  frames: number;
  durationMs: number;
  tokens: CapturedToken[];
  sample(frame: number): Pose;
}

/** One sign on its own, at its natural speed. */
export function soloScore(clip: SignClip): SignScore {
  const stroke = resolveStroke(clip);
  const length = stroke.end - stroke.start;
  return {
    version: "1.0",
    language: clip.language,
    cue_id: clip.sign_id,
    cue_start_ms: 0,
    cue_end_ms: length,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
        tokens: [
          {
            kind: "sign",
            sign_id: clip.sign_id,
            start_ms: 0,
            end_ms: length,
            locus: "center",
            dominant_hand: clip.anchor_hand ?? "right",
          },
        ],
      },
    ],
  };
}

export function capture(scores: SignScore[], getClip: (signId: string) => SignClip | undefined, fps: number): Capture {
  const scheduler = new MotionScheduler({ clips: { getClip } });
  const played: CapturedToken[] = [];
  for (const raw of scores) {
    const score = naturalPace(raw, getClip);
    scheduler.addScore(score);
    for (const t of score.clauses.flatMap((c) => c.tokens)) {
      if (t.kind === "pause") continue;
      const { start_ms, end_ms, dominant_hand, locus } = t;
      // The engine spells a sign it has no clip for, so that is what the video shows.
      const what =
        t.kind === "sign" && getClip(t.sign_id)
          ? { kind: "sign" as const, sign_id: t.sign_id }
          : { kind: "fingerspell" as const, text: t.kind === "sign" ? t.sign_id : t.text };
      played.push({ ...what, cue_id: score.cue_id, start_ms, end_ms, dominant_hand: dominant_hand ?? "right", locus });
    }
  }
  if (played.length === 0) throw new Error("Nothing to perform: no sign or fingerspelled word");
  played.sort((a, b) => a.start_ms - b.start_ms);
  const origin = played[0]!.start_ms - LEAD_MS;
  const end = Math.max(...played.map((t) => t.end_ms)) - origin + TAIL_MS;
  const frames = Math.ceil((end * fps) / 1000);
  return {
    frames,
    durationMs: Math.round((frames * 1000) / fps),
    tokens: played.map((t) => ({ ...t, start_ms: t.start_ms - origin, end_ms: t.end_ms - origin })),
    sample: (frame) => scheduler.sample(origin + (frame * 1000) / fps),
  };
}
