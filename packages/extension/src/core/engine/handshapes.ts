/**
 * Procedural ASL manual alphabet (A–Z) and number (0–9) handshapes.
 *
 * Handshapes are described anatomically (per-joint flexion fractions, finger
 * spread, thumb abduction/opposition/curl and an optional hand orientation)
 * and converted into VRM 1.0 normalized finger bone rotations. All angles are
 * authored for the RIGHT hand; left-hand poses are produced by mirroring.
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

/** Named world-space hand orientations relative to the fingerspelling pose. */
export type HandOrientation =
  | "up_forward" // default: fingers up, palm toward the viewer
  | "up_inward" // fingers up, palm toward the signer (numbers 1–5)
  | "side" // fingers pointing across the body (G, H)
  | "down" // fingers pointing down/forward (P, Q)
  | "quarter_turn"; // palm turned sideways so the curve is visible (C, O)

export type HandMotion = "J" | "Z";

export interface Handshape {
  index: FingerCurl;
  middle: FingerCurl;
  ring: FingerCurl;
  little: FingerCurl;
  /** -0.3 (squeezed) .. 1 (fully spread). */
  spread: number;
  thumb: ThumbShape;
  /** Middle finger crossed over the index (letter R). */
  cross?: boolean;
  orientation?: HandOrientation;
  motion?: HandMotion;
}

const STRAIGHT: FingerCurl = [0, 0, 0];
const FIST: FingerCurl = [1, 1, 0.9];
const CURVED: FingerCurl = [0.35, 0.45, 0.35];
const ROUND: FingerCurl = [0.5, 0.7, 0.5];
const TOUCH_THUMB: FingerCurl = [0.6, 0.8, 0.6];
const OVER_THUMB: FingerCurl = [0.85, 0.7, 0.5];

const THUMB_SIDE: ThumbShape = { abduct: 0.05, oppose: 0, curl: 0 };
const THUMB_ACROSS: ThumbShape = { abduct: 0, oppose: 0.85, curl: 0.6 };
const THUMB_OUT: ThumbShape = { abduct: 1, oppose: 0, curl: 0 };
const THUMB_TUCKED: ThumbShape = { abduct: 0, oppose: 1, curl: 0.85 };

function shape(
  index: FingerCurl,
  middle: FingerCurl,
  ring: FingerCurl,
  little: FingerCurl,
  thumb: ThumbShape,
  extra: Partial<Handshape> = {},
): Handshape {
  return { index, middle, ring, little, thumb, spread: 0, ...extra };
}

export const HANDSHAPES: Readonly<Record<string, Handshape>> = Object.freeze({
  A: shape(FIST, FIST, FIST, FIST, THUMB_SIDE),
  B: shape(STRAIGHT, STRAIGHT, STRAIGHT, STRAIGHT, { abduct: 0, oppose: 1, curl: 0.6 }),
  C: shape(CURVED, CURVED, CURVED, CURVED, { abduct: 0.6, oppose: 0.3, curl: 0.3 }, { orientation: "quarter_turn" }),
  D: shape(STRAIGHT, TOUCH_THUMB, TOUCH_THUMB, TOUCH_THUMB, { abduct: 0, oppose: 0.8, curl: 0.5 }),
  E: shape([0.5, 1, 1], [0.5, 1, 1], [0.5, 1, 1], [0.5, 1, 1], THUMB_TUCKED),
  F: shape([0.55, 0.6, 0.4], STRAIGHT, STRAIGHT, STRAIGHT, { abduct: 0, oppose: 0.6, curl: 0.4 }, { spread: 0.6 }),
  G: shape(STRAIGHT, FIST, FIST, FIST, { abduct: 0.5, oppose: 0, curl: 0 }, { orientation: "side" }),
  H: shape(STRAIGHT, STRAIGHT, FIST, FIST, { abduct: 0, oppose: 0.7, curl: 0.6 }, { orientation: "side" }),
  I: shape(FIST, FIST, FIST, STRAIGHT, { abduct: 0, oppose: 0.8, curl: 0.6 }),
  J: shape(FIST, FIST, FIST, STRAIGHT, { abduct: 0, oppose: 0.8, curl: 0.6 }, { motion: "J" }),
  K: shape(STRAIGHT, [0.45, 0, 0], FIST, FIST, { abduct: 0.3, oppose: 0.4, curl: 0.1 }, { spread: 0.4 }),
  L: shape(STRAIGHT, FIST, FIST, FIST, THUMB_OUT),
  M: shape(OVER_THUMB, OVER_THUMB, OVER_THUMB, FIST, THUMB_TUCKED),
  N: shape(OVER_THUMB, OVER_THUMB, FIST, FIST, THUMB_TUCKED),
  O: shape(ROUND, ROUND, ROUND, ROUND, { abduct: 0, oppose: 0.9, curl: 0.5 }, { orientation: "quarter_turn" }),
  P: shape(STRAIGHT, [0.45, 0, 0], FIST, FIST, { abduct: 0.3, oppose: 0.4, curl: 0.1 }, { spread: 0.4, orientation: "down" }),
  Q: shape(STRAIGHT, FIST, FIST, FIST, { abduct: 0.5, oppose: 0, curl: 0 }, { orientation: "down" }),
  R: shape(STRAIGHT, STRAIGHT, FIST, FIST, { abduct: 0, oppose: 0.8, curl: 0.6 }, { cross: true }),
  S: shape(FIST, FIST, FIST, FIST, { abduct: 0, oppose: 0.9, curl: 0.3 }),
  T: shape([0.75, 0.8, 0.6], FIST, FIST, FIST, { abduct: 0, oppose: 0.6, curl: 0.2 }),
  U: shape(STRAIGHT, STRAIGHT, FIST, FIST, THUMB_ACROSS, { spread: -0.2 }),
  V: shape(STRAIGHT, STRAIGHT, FIST, FIST, THUMB_ACROSS, { spread: 1 }),
  W: shape(STRAIGHT, STRAIGHT, STRAIGHT, FIST, { abduct: 0, oppose: 0.9, curl: 0.7 }, { spread: 1 }),
  X: shape([0.3, 1, 0.8], FIST, FIST, FIST, { abduct: 0, oppose: 0.6, curl: 0.4 }),
  Y: shape(FIST, FIST, FIST, STRAIGHT, THUMB_OUT, { spread: 0.6 }),
  Z: shape(STRAIGHT, FIST, FIST, FIST, THUMB_ACROSS, { motion: "Z" }),
  "0": shape(ROUND, ROUND, ROUND, ROUND, { abduct: 0, oppose: 0.9, curl: 0.5 }, { orientation: "quarter_turn" }),
  "1": shape(STRAIGHT, FIST, FIST, FIST, THUMB_ACROSS, { orientation: "up_inward" }),
  "2": shape(STRAIGHT, STRAIGHT, FIST, FIST, THUMB_ACROSS, { spread: 1, orientation: "up_inward" }),
  "3": shape(STRAIGHT, STRAIGHT, FIST, FIST, THUMB_OUT, { spread: 1, orientation: "up_inward" }),
  "4": shape(STRAIGHT, STRAIGHT, STRAIGHT, STRAIGHT, { abduct: 0, oppose: 1, curl: 0.6 }, { spread: 1, orientation: "up_inward" }),
  "5": shape(STRAIGHT, STRAIGHT, STRAIGHT, STRAIGHT, THUMB_OUT, { spread: 1, orientation: "up_inward" }),
  "6": shape(STRAIGHT, STRAIGHT, STRAIGHT, TOUCH_THUMB, { abduct: 0, oppose: 1, curl: 0.5 }, { spread: 1 }),
  "7": shape(STRAIGHT, STRAIGHT, TOUCH_THUMB, STRAIGHT, { abduct: 0, oppose: 0.85, curl: 0.5 }, { spread: 1 }),
  "8": shape(STRAIGHT, TOUCH_THUMB, STRAIGHT, STRAIGHT, { abduct: 0, oppose: 0.75, curl: 0.45 }, { spread: 1 }),
  "9": shape([0.55, 0.6, 0.4], STRAIGHT, STRAIGHT, STRAIGHT, { abduct: 0, oppose: 0.6, curl: 0.4 }, { spread: 0.6 }),
});

/** Relaxed, slightly curled hand used outside of fingerspelling. */
export const RELAXED_HAND: Handshape = shape(
  [0.15, 0.2, 0.1],
  [0.18, 0.22, 0.12],
  [0.22, 0.25, 0.12],
  [0.25, 0.28, 0.15],
  { abduct: 0.45, oppose: 0.15, curl: 0.15 },
);

export function getHandshape(ch: string): Handshape | undefined {
  return HANDSHAPES[ch.toUpperCase()];
}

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
    if (hs.cross) {
      if (name === "Index") abduction -= 0.1;
      if (name === "Middle") abduction += 0.22;
    }
    // Abduction fades as the finger closes into a fist.
    abduction *= 1 - 0.7 * curl[0];
    out[fingerBone("right", name, 0)] = fromEuler(0, abduction, curl[0] * MAX_FLEX[0]);
    out[fingerBone("right", name, 1)] = fromEuler(0, 0, curl[1] * MAX_FLEX[1]);
    out[fingerBone("right", name, 2)] = fromEuler(0, 0, curl[2] * MAX_FLEX[2]);
  }
  return { ...out, ...thumbToBones(hs.thumb) };
}

/** Converts a thumb shape into RIGHT-hand bone rotations. `tipCurl` bends the last joint separately. */
export function thumbToBones(t: ThumbShape, tipCurl = t.curl): Record<string, Quat> {
  // Metacarpal, relative to the rest thumb (~45° from the index):
  //  - abduction about Y: 0 = adducted alongside the index, 0.5 = rest, 1 = "L";
  //  - opposition swings the thumb under the palm (-Y) toward the little finger.
  const abduction = THUMB_ADDUCTED + (THUMB_ABDUCTED - THUMB_ADDUCTED) * t.abduct;
  return {
    [fingerBone("right", "Thumb", 0)]: fromEuler(
      0.9 * t.oppose,
      abduction * (1 - 0.5 * t.oppose) - 0.45 * t.oppose,
      0.15 * t.oppose,
    ),
    [fingerBone("right", "Thumb", 1)]: fromEuler(0.55 * t.curl, 0, 0.35 * t.curl),
    [fingerBone("right", "Thumb", 2)]: fromEuler(0.7 * tipCurl, 0, 0.3 * tipCurl),
  };
}
