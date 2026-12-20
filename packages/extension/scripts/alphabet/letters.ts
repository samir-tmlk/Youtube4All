/**
 * The manual alphabet as a signer would explain it: roughly how each finger is
 * bent, and what has to touch what. `solve.ts` finds the exact joint angles on
 * the avatar's real hand.
 */

import type { FingerAngles, HandAngles, ThumbAngles } from "../../src/core/engine/handModel";
import type { FingerName } from "../../src/core/engine/bones";
import type { Vec3 } from "../../src/core/math/quat";

/** A place on a finger: which bone, and how far along it (0..1). */
export type Spot = readonly [finger: FingerName, joint: 0 | 1 | 2, along: number];

export type Goal =
  /** The skin at two spots touches (or stays `gap` meters apart). */
  | { touch: readonly [Spot, Spot]; gap?: number }
  /** Two fingertips press together with the sides that feel. */
  | { pinch: readonly [Spot, Spot]; gap?: number }
  /** A bone points this way (hand at rest: fingers -X, palm -Y, thumb side +Z). */
  | { point: Spot; dir: Vec3; weight?: number }
  /** A spot sits here, relative to the wrist (m). */
  | { at: Spot; place: Vec3 };

export interface Letter extends HandAngles {
  goals: Goal[];
  /** How far the solver may move from the angles given here (1 = normal). */
  loose?: Partial<Record<FingerName, number>>;
}

const UP: FingerAngles = [2, 0, 3, 2];
const FIST: FingerAngles = [78, 0, 98, 55];
const spread = (a: FingerAngles, deg: number): FingerAngles => [a[0], deg, a[2], a[3]];

const tip = (f: FingerName): Spot => [f, 2, 0.6];
const THUMB_TIP = tip("Thumb");

/** Thumb lying over the front of folded fingers. */
const ACROSS: ThumbAngles = [30, 50, 0, 25, 25];
const across = (f: FingerName, along = 0.5): Goal[] => [
  { touch: [THUMB_TIP, [f, 1, along]] },
  { point: ["Thumb", 2, 0], dir: [-0.35, 0, -0.94], weight: 0.5 },
];
const OUT: ThumbAngles = [78, 12, 0, 0, -8];
const FOLDED: ThumbAngles = [32, 48, 0, 35, 40];
/** Where the tip of a thumb folded over an open palm rests. */
const ON_PALM: Goal = { at: THUMB_TIP, place: [-0.066, -0.031, -0.006] };

const V = { index: spread(UP, 11), middle: spread(UP, -6) };
const FAN = { index: spread(UP, 12), middle: spread(UP, 2), ring: spread(UP, -8), little: spread(UP, -19) };

const K: Letter = {
  index: spread(UP, 5),
  middle: [52, -4, 5, 3],
  ring: FIST,
  little: FIST,
  thumb: [28, 35, 0, 5, 0],
  goals: [{ touch: [THUMB_TIP, ["Middle", 0, 0.85]] }, { point: ["Thumb", 2, 0], dir: [-0.9, -0.43, 0], weight: 0.4 }],
};
const G: Letter = {
  index: [12, 0, 3, 2],
  middle: FIST,
  ring: FIST,
  little: FIST,
  thumb: [40, 20, 0, 25, 5],
  loose: { Thumb: 2 },
  goals: [
    { touch: [["Thumb", 2, 0.9], ["Index", 0, 0.95]], gap: 0.012 },
    { point: ["Thumb", 2, 0], dir: [-0.97, -0.2, 0] },
    // Beside the finger, not under it: both must show.
    { at: ["Thumb", 2, 0.9], place: [-0.112, -0.028, 0.048] },
  ],
};
/** Fingers that meet end to end, as around a circle. */
const end = (f: FingerName): Spot => [f, 2, 0.9];
const O: Letter = {
  index: [46, -1, 56, 40],
  middle: [48, 0, 60, 40],
  ring: [52, 2, 60, 38],
  little: [52, 4, 52, 34],
  thumb: [28, 52, 0, 18, 25],
  loose: { Middle: 1.5, Ring: 2, Little: 2, Thumb: 1.5 },
  goals: [{ pinch: [end("Thumb"), end("Index")] }, { touch: [end("Thumb"), end("Middle")] }, { touch: [tip("Middle"), tip("Ring")] }, { touch: [tip("Ring"), tip("Little")] }],
};
const F: Letter = {
  index: [50, 0, 55, 25],
  middle: spread(UP, 2),
  ring: spread(UP, -7),
  little: spread(UP, -16),
  thumb: [30, 45, 0, 15, 15],
  goals: [{ pinch: [THUMB_TIP, tip("Index")] }],
};
const ONE: Letter = { index: UP, middle: FIST, ring: FIST, little: FIST, thumb: ACROSS, goals: across("Middle") };
const I: Letter = { index: FIST, middle: FIST, ring: FIST, little: UP, thumb: ACROSS, goals: across("Middle", 0.45) };
const U: Letter = { index: spread(UP, -2), middle: spread(UP, 2), ring: FIST, little: FIST, thumb: ACROSS, goals: across("Ring") };
const pinchOne = (finger: "middle" | "ring" | "little", name: FingerName, bend: FingerAngles): Letter => ({
  ...FAN,
  [finger]: bend,
  thumb: [28, 52, 0, 25, 25],
  goals: [{ pinch: [THUMB_TIP, tip(name)] }],
});

export const LETTERS: Readonly<Record<string, Letter>> = {
  A: {
    index: FIST, middle: FIST, ring: FIST, little: FIST,
    thumb: [25, 18, 0, 0, -5],
    goals: [{ touch: [["Thumb", 2, 0.3], ["Index", 0, 0.6]] }, { point: ["Thumb", 2, 0], dir: [-0.97, -0.2, 0.1] }],
  },
  B: { index: spread(UP, -2), middle: UP, ring: spread(UP, 1), little: spread(UP, 4), thumb: FOLDED, goals: [ON_PALM] },
  C: {
    index: [28, -1, 38, 24], middle: [30, 0, 40, 24], ring: [32, 2, 40, 24], little: [32, 4, 38, 24],
    thumb: [42, 52, 0, 8, 18],
    goals: [{ pinch: [THUMB_TIP, tip("Index")], gap: 0.045 }, { point: ["Thumb", 2, 0], dir: [-0.5, -0.86, 0], weight: 0.4 }],
  },
  D: {
    index: UP, middle: [55, 0, 62, 30], ring: [60, 2, 66, 32], little: [62, 4, 66, 32],
    thumb: [28, 50, 0, 18, 18],
    goals: [{ pinch: [THUMB_TIP, tip("Middle")] }, { touch: [tip("Middle"), tip("Ring")] }, { touch: [tip("Ring"), tip("Little")] }],
  },
  E: {
    index: [38, 0, 100, 48], middle: [40, 0, 100, 48], ring: [42, 0, 100, 48], little: [42, 0, 98, 48],
    thumb: [28, 45, 0, 40, 30],
    goals: [
      { touch: [["Index", 2, 1], ["Thumb", 1, 0.75]] },
      { touch: [["Middle", 2, 1], ["Thumb", 2, 0.35]] },
      { touch: [["Ring", 2, 1], ["Thumb", 2, 1]] },
      { point: ["Thumb", 2, 0], dir: [-0.25, 0, -0.97], weight: 0.6 },
    ],
  },
  F,
  G,
  H: U,
  I,
  J: I,
  K,
  L: { index: UP, middle: FIST, ring: FIST, little: FIST, thumb: OUT, goals: [] },
  M: {
    index: [66, 0, 66, 25], middle: [66, 0, 66, 25], ring: [66, 0, 66, 25], little: FIST,
    thumb: [25, 40, 0, 25, 15],
    loose: { Index: 2, Middle: 2, Ring: 2, Thumb: 2 },
    goals: [
      { touch: [["Index", 2, 0.4], ["Thumb", 1, 0.4]] },
      { touch: [["Middle", 2, 0.4], ["Thumb", 2, 0]] },
      { touch: [["Ring", 2, 0.4], ["Thumb", 2, 0.7]] },
    ],
  },
  N: {
    index: [66, 0, 66, 25], middle: [66, 0, 66, 25], ring: FIST, little: FIST,
    thumb: [25, 40, 0, 20, 10],
    loose: { Index: 2, Middle: 2, Thumb: 2 },
    goals: [{ touch: [["Index", 2, 0.4], ["Thumb", 1, 0.9]] }, { touch: [["Middle", 2, 0.4], ["Thumb", 2, 0.7]] }],
  },
  O,
  P: K,
  Q: G,
  R: {
    index: [14, -6, 6, 3], middle: [4, 15, 14, 10], ring: FIST, little: FIST, thumb: ACROSS,
    goals: [...across("Ring"), { touch: [["Middle", 2, 0.3], ["Index", 2, 0.4]] }, { at: ["Middle", 2, 0.9], place: [-0.168, 0.004, 0.031] }],
  },
  S: { index: FIST, middle: FIST, ring: FIST, little: FIST, thumb: ACROSS, goals: [...across("Middle", 0.4), { touch: [["Thumb", 1, 0.7], ["Index", 1, 0.4]] }] },
  T: {
    // The index finger hooks over the thumb, whose tip shows between it and the middle finger.
    index: [68, 8, 84, 52], middle: FIST, ring: FIST, little: FIST,
    thumb: [20, 32, 0, 10, 20],
    loose: { Index: 0.3, Thumb: 3 },
    goals: [{ touch: [["Index", 1, 0.5], ["Thumb", 2, 0.2]] }, { at: ["Thumb", 2, 1], place: [-0.1, -0.03, 0.01] }],
  },
  U,
  V: { ...U, ...V },
  W: { ...FAN, little: FIST, thumb: FOLDED, goals: [{ touch: [THUMB_TIP, ["Little", 1, 0.7]] }] },
  X: { index: [22, 0, 95, 48], middle: FIST, ring: FIST, little: FIST, thumb: ACROSS, goals: across("Middle") },
  Y: { index: FIST, middle: FIST, ring: FIST, little: spread(UP, -16), thumb: OUT, goals: [] },
  Z: ONE,
  "0": O,
  "1": ONE,
  "2": { ...U, ...V },
  "3": { ...V, ring: FIST, little: FIST, thumb: OUT, goals: [] },
  "4": { ...FAN, thumb: FOLDED, goals: [ON_PALM] },
  "5": { ...FAN, thumb: [70, 12, 0, 0, -5], goals: [] },
  "6": pinchOne("little", "Little", [58, 0, 50, 25]),
  "7": pinchOne("ring", "Ring", [56, -2, 55, 28]),
  "8": pinchOne("middle", "Middle", [54, 0, 55, 28]),
  "9": F,
};
