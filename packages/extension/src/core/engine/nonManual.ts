/**
 * Non-manual markers (NMM): facial grammar and head movement applied over a
 * whole clause (see docs/API_CONTRACT.md, "Timing & Fallback Invariants" #3).
 *
 * Output expressions use ARKit 52 blendshape names; the ExpressionMapper
 * resolves them to whatever the active avatar supports.
 */

import type { NonManualMarkers } from "@youtube4all/sign-dsl";
import { type Quat, clamp01, fromEuler, smoothstep } from "../math/quat";

export interface NonManualFrame {
  expressions: Record<string, number>;
  /** Extra local rotation for the head bone. */
  head: Quat;
  /** Extra local rotation for the neck bone. */
  neck: Quat;
  /** Forward lean of the torso (rad). */
  lean: number;
}

export const NMM_ATTACK_MS = 160;
export const NMM_RELEASE_MS = 220;

/** Envelope (0..1) for a marker spanning [start, end] sampled at `t`. */
export function nonManualEnvelope(t: number, start: number, end: number): number {
  if (t < start || t > end + NMM_RELEASE_MS) return 0;
  const attack = smoothstep((t - start) / NMM_ATTACK_MS);
  const release = t <= end ? 1 : 1 - smoothstep((t - end) / NMM_RELEASE_MS);
  return attack * release;
}

const MOUTH_MORPHEMES: Record<string, Record<string, number>> = {
  neutral: {},
  cha: { jawOpen: 0.5, mouthStretchLeft: 0.35, mouthStretchRight: 0.35 },
  mm: { mouthPressLeft: 0.6, mouthPressRight: 0.6, mouthRollLower: 0.4 },
  oo: { mouthPucker: 0.7, mouthFunnel: 0.45 },
  puff: { cheekPuff: 0.85, mouthClose: 0.3 },
  tight: { mouthPressLeft: 0.8, mouthPressRight: 0.8, mouthStretchLeft: 0.2, mouthStretchRight: 0.2 },
};

/**
 * Nods and shakes as people do them: the first one is the largest, the rhythm is
 * a little uneven, and nods go further down than up. `t` in seconds, about -1..1.
 */
function nod(t: number): number {
  const phase = 2 * Math.PI * (1.8 * t + 0.07 * Math.sin(3.1 * t));
  return (0.5 + 0.5 * Math.exp(-t / 0.9)) * (Math.sin(phase) + 0.15 * (1 - Math.cos(2 * phase)));
}

function shake(t: number): number {
  const phase = 2 * Math.PI * (2.1 * t + 0.06 * Math.sin(2.7 * t));
  return (0.6 + 0.4 * Math.exp(-t / 1.1)) * (1 + 0.12 * Math.sin(1.9 * t + 1)) * Math.sin(phase);
}

/**
 * Computes the NMM frame at `elapsedMs` into the clause, scaled by `envelope`
 * (attack/release) and the marker intensity.
 */
export function nonManualFrame(nm: NonManualMarkers, elapsedMs: number, envelope: number): NonManualFrame {
  const k = clamp01(nm.intensity) * clamp01(envelope);
  const ex: Record<string, number> = {};
  const add = (name: string, v: number) => {
    const w = clamp01(v * k);
    if (w > 1e-4) ex[name] = Math.max(ex[name] ?? 0, w);
  };

  switch (nm.eyebrows) {
    case "raised":
      add("browInnerUp", 0.85);
      add("browOuterUpLeft", 0.75);
      add("browOuterUpRight", 0.75);
      add("eyeWideLeft", 0.3);
      add("eyeWideRight", 0.3);
      break;
    case "furrowed":
      add("browDownLeft", 0.8);
      add("browDownRight", 0.8);
      add("eyeSquintLeft", 0.3);
      add("eyeSquintRight", 0.3);
      break;
    default:
      break;
  }

  let headMotion = nm.head_motion;
  if (nm.negation) {
    add("browDownLeft", 0.35);
    add("browDownRight", 0.35);
    add("mouthFrownLeft", 0.4);
    add("mouthFrownRight", 0.4);
    if (headMotion === "neutral") headMotion = "shake";
  }

  for (const [name, v] of Object.entries(MOUTH_MORPHEMES[nm.mouth_morpheme ?? "neutral"] ?? {})) {
    add(name, v);
  }
  if (nm.sentence_type === "exclamation") {
    add("mouthSmileLeft", 0.25);
    add("mouthSmileRight", 0.25);
  }

  // Head motion. Positive X pitches the face down (VRM 1.0 faces +Z).
  const t = elapsedMs / 1000;
  let pitch = 0;
  let yaw = 0;
  let roll = 0;
  let lean = 0;
  switch (headMotion) {
    case "nod":
      pitch = 0.15 * nod(t);
      break;
    case "shake":
      yaw = 0.2 * shake(t);
      roll = -0.12 * yaw;
      pitch = 0.02;
      break;
    case "tilt_forward":
      pitch = 0.16;
      lean = 0.05;
      break;
    case "tilt_side":
      roll = 0.14;
      break;
    default:
      if (nm.sentence_type === "polar_question") pitch = 0.08;
      if (nm.sentence_type === "wh_question") roll = 0.06;
      if (nm.sentence_type === "polar_question" || nm.sentence_type === "wh_question") lean = 0.04;
      break;
  }
  pitch *= k;
  yaw *= k;
  roll *= k;
  return {
    expressions: ex,
    head: fromEuler(pitch * 0.6, yaw * 0.6, roll * 0.6),
    neck: fromEuler(pitch * 0.4, yaw * 0.4, roll * 0.4),
    lean: lean * k,
  };
}
