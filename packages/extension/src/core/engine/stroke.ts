/**
 * Stroke windows (Sign DSL v1.1, `SignClip.stroke`).
 *
 * A lexical sign has three phases: preparation (rest -> start of sign),
 * stroke (the meaningful movement) and retraction (back to rest). The engine
 * synthesizes preparation, retraction and coarticulation itself, so it only
 * wants to play the stroke of each clip.
 *
 * Resolution order:
 *  1. `clip.stroke` when present and valid (authoritative, set by Track B).
 *  2. Detected bookends: if the clip starts and/or ends with the palm in the
 *     canonical rest band, the stroke begins at the first keyframe where the
 *     palm has covered most of its excursion away from that rest frame (and
 *     symmetrically at the end). Uses forward kinematics on the shared
 *     canonical skeleton.
 *  3. The whole clip.
 */

import type { SignClip } from "@youtube4all/sign-dsl";
import { type Vec3, vLength, vSub } from "../math/quat";
import { type Side, armBones } from "./bones";
import { sampleClip } from "./clipSampler";
import { CONVENTIONS } from "./conventions";
import { palmPosition } from "./kinematics";

export type StrokeSource = "contract" | "detected" | "full";

export interface StrokeWindow {
  start: number;
  end: number;
  source: StrokeSource;
}

/** Fraction of the palm's maximum excursion that marks the stroke onset/offset. */
const ONSET_FRACTION = 0.35;
/** Below this excursion (meters) the clip has no meaningful prep/retraction. */
const MIN_EXCURSION_M = 0.08;
/** A detected stroke shorter than this fraction of the clip is not trusted. */
const MIN_STROKE_FRACTION = 0.3;

const cache = new WeakMap<SignClip, StrokeWindow>();

export function isValidStroke(clip: SignClip): boolean {
  const s = clip.stroke;
  return (
    !!s &&
    Number.isFinite(s.start_ms) &&
    Number.isFinite(s.end_ms) &&
    s.start_ms >= 0 &&
    s.end_ms > s.start_ms &&
    s.end_ms <= clip.duration_ms
  );
}

function activeSides(clip: SignClip): Side[] {
  return (["right", "left"] as const).filter((side) => !!clip.bone_tracks[armBones(side).upperArm]);
}

function armKeyTimes(clip: SignClip, sides: readonly Side[]): number[] {
  const times = new Set<number>([0, clip.duration_ms]);
  for (const side of sides) {
    const b = armBones(side);
    for (const bone of [b.upperArm, b.lowerArm, b.hand]) {
      for (const k of clip.bone_tracks[bone] ?? []) times.add(Math.min(clip.duration_ms, Math.max(0, k.t_ms)));
    }
  }
  return [...times].sort((a, b) => a - b);
}

function inRestBand(p: Readonly<Vec3>): boolean {
  const q = CONVENTIONS.qc_bounds;
  return p[1] >= q.rest_palm_y_min && p[1] <= q.rest_palm_y_max;
}

/** Detects rest-pose bookends from the clip's own motion; returns null if none. */
export function detectStroke(clip: SignClip): { start: number; end: number } | null {
  const sides = activeSides(clip);
  if (sides.length === 0 || clip.duration_ms <= 0) return null;
  const times = armKeyTimes(clip, sides);
  const palms = times.map((t) => {
    const bones = sampleClip(clip, t, "slerp").bones;
    return sides.map((side) => palmPosition(side, bones));
  });
  const first = palms[0]!;
  const last = palms[palms.length - 1]!;
  const leading = first.every(inRestBand);
  const trailing = last.every(inRestBand);
  if (!leading && !trailing) return null;

  const excursion = (ref: Vec3[], cur: Vec3[]) => Math.max(...cur.map((p, i) => vLength(vSub(p, ref[i]!))));
  let start = 0;
  let end = clip.duration_ms;
  if (leading) {
    const d = palms.map((p) => excursion(first, p));
    const max = Math.max(...d);
    if (max >= MIN_EXCURSION_M) start = times[d.findIndex((v) => v >= ONSET_FRACTION * max)]!;
  }
  if (trailing) {
    const d = palms.map((p) => excursion(last, p));
    const max = Math.max(...d);
    if (max >= MIN_EXCURSION_M) {
      for (let i = d.length - 1; i >= 0; i--) {
        if (d[i]! >= ONSET_FRACTION * max) {
          end = times[i]!;
          break;
        }
      }
    }
  }
  if (end - start < MIN_STROKE_FRACTION * clip.duration_ms) return null;
  if (start === 0 && end === clip.duration_ms) return null;
  return { start, end };
}

/** The clip-time window the engine should play for this clip (cached). */
export function resolveStroke(clip: SignClip): StrokeWindow {
  const hit = cache.get(clip);
  if (hit) return hit;
  let win: StrokeWindow;
  if (isValidStroke(clip)) {
    win = { start: clip.stroke!.start_ms, end: clip.stroke!.end_ms, source: "contract" };
  } else {
    const d = detectStroke(clip);
    win = d ? { ...d, source: "detected" } : { start: 0, end: clip.duration_ms, source: "full" };
  }
  cache.set(clip, win);
  return win;
}
