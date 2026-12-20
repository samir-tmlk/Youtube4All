/**
 * Simple procedural hands: the relaxed hand and the offline demo signs.
 * Letters and numbers need exact contacts and live in `alphabet.ts`.
 *
 * Handshapes are described anatomically (per-joint flexion fractions, finger
 * spread, thumb abduction/opposition/curl) and converted into VRM 1.0
 * normalized finger bone rotations. All angles are authored for the RIGHT
 * hand; left-hand poses are produced by mirroring.
 *
 * Right hand axes in the normalized T-pose: fingers point to -X, the palm
 * faces -Y and the thumb side is +Z. Finger flexion is therefore a positive
 * rotation about local Z and abduction a rotation about local Y.
 */

import { type Quat, fromEuler } from "../math/quat";
import { type FingerName, fingerBone } from "./bones";

/** Flexion fractions (0 = straight, 1 = fully bent) for the three finger joints. */
export type FingerCurl = readonly [number, number, number];

export interface ThumbShape {
  /** 0 = resting against the index side, 1 = fully abducted (as in "L"). */
  abduct: number;
  /** 0 = in the palm plane, 1 = fully opposed across the palm. */
  oppose: number;
  /** 0 = straight, 1 = fully curled. */
  curl: number;
}

export interface Handshape {
  index: FingerCurl;
  middle: FingerCurl;
  ring: FingerCurl;
  little: FingerCurl;
  /** -0.3 (squeezed) .. 1 (fully spread). */
  spread: number;
  thumb: ThumbShape;
}

/** Relaxed, slightly curled hand used outside of fingerspelling. */
export const RELAXED_HAND: Handshape = {
  index: [0.15, 0.2, 0.1],
  middle: [0.18, 0.22, 0.12],
  ring: [0.22, 0.25, 0.12],
  little: [0.25, 0.28, 0.15],
  thumb: { abduct: 0, oppose: 0.35, curl: 0.35 },
  spread: 0,
};

/** Maximum flexion angles (radians) for proximal, intermediate, distal joints. */
const MAX_FLEX: readonly [number, number, number] = [1.5, 1.75, 1.2];

/** Abduction (radians) at full spread, from the index (thumb side) to the little finger. */
const SPREAD_RAD: Record<Exclude<FingerName, "Thumb">, number> = {
  Index: 0.18,
  Middle: 0.04,
  Ring: -0.1,
  Little: -0.24,
};

/** Thumb metacarpal abduction range (radians about local Y) around its rest direction. */
const THUMB_ADDUCTED = -0.6;
const THUMB_ABDUCTED = 0.55;

/** Converts a handshape into RIGHT-hand finger bone rotations. */
export function handshapeToBones(hs: Handshape): Record<string, Quat> {
  const out: Record<string, Quat> = {};
  const fingers: Array<[Exclude<FingerName, "Thumb">, FingerCurl]> = [
    ["Index", hs.index],
    ["Middle", hs.middle],
    ["Ring", hs.ring],
    ["Little", hs.little],
  ];
  for (const [name, curl] of fingers) {
    let abduction = SPREAD_RAD[name] * hs.spread;
    // Abduction fades as the finger closes into a fist.
    abduction *= 1 - 0.7 * curl[0];
    out[fingerBone("right", name, 0)] = fromEuler(0, abduction, curl[0] * MAX_FLEX[0]);
    out[fingerBone("right", name, 1)] = fromEuler(0, 0, curl[1] * MAX_FLEX[1]);
    out[fingerBone("right", name, 2)] = fromEuler(0, 0, curl[2] * MAX_FLEX[2]);
  }
  const t = hs.thumb;
  // Metacarpal, relative to the rest thumb (~45° from the index):
  //  - abduction about Y: 0 = adducted alongside the index, 0.5 = rest, 1 = "L";
  //  - opposition swings the thumb under the palm (-Y) toward the little finger.
  const abduction = THUMB_ADDUCTED + (THUMB_ABDUCTED - THUMB_ADDUCTED) * t.abduct;
  out[fingerBone("right", "Thumb", 0)] = fromEuler(
    0.9 * t.oppose,
    abduction * (1 - 0.5 * t.oppose) - 0.45 * t.oppose,
    0.15 * t.oppose,
  );
  out[fingerBone("right", "Thumb", 1)] = fromEuler(0.55 * t.curl, 0, 0.35 * t.curl);
  out[fingerBone("right", "Thumb", 2)] = fromEuler(0.7 * t.curl, 0, 0.3 * t.curl);
  return out;
}
