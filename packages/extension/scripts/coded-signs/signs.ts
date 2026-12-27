/**
 * Signs of the starter pack that are written, not recorded, because no open video of them was available.
 *
 * Each key says, for one or both hands: the handshape, where straight fingers would point, which way the
 * palm faces, and which point of the hand goes where. +X is the signer's left, +Y up, +Z the viewer; metres.
 * The descriptions come from general knowledge of ASL, not from a recording. No fluent signer has checked them.
 */

import type { HandAngles } from "@/core/engine/handModel";
import type { Vec3 } from "@/core/math/quat";

export type Point = "wrist" | "knuckles" | "palm" | "index" | "middle" | "thumb" | "little" | "heel" | "edge" | "tips" | "pinch" | "ring" | "hook";

export interface Hold {
  /** A name in SHAPES, or a letter or number of the manual alphabet. */
  shape: string;
  fingers: Vec3;
  palm: Vec3;
  /** The point of the hand that goes to `at` (default: the middle of the palm). */
  point?: Point;
  at: Vec3;
  /** Then `at` counts from this point of the other hand. */
  on?: Point;
  /** How far the way here bends out of a straight line, at its middle. */
  arc?: Vec3;
  /** Where the hand backs off to when it would sink into the other one, so that they just touch. */
  clear?: Vec3;
  /** Highest the elbow may go. */
  elbow?: number;
}

export interface Key {
  t: number;
  right?: Hold;
  left?: Hold;
}

export interface SignSpec {
  id: string;
  keys: Key[];
  /** Face shapes held during the sign. */
  face?: Record<string, number>;
}

const STRAIGHT = [2, 0, 3, 2] as const;
const FOLDED = [78, 0, 98, 55] as const;
const ALONGSIDE = [18, 6, 3, 12, 0] as const;
const FANNED = { index: [2, 12, 3, 2], middle: [2, 2, 3, 2], ring: [2, -8, 3, 2], little: [2, -19, 3, 2] } as const;

export const SHAPES: Readonly<Record<string, HandAngles>> = {
  flat: { index: [2, -2, 3, 2], middle: STRAIGHT, ring: [2, 1, 3, 2], little: [2, 4, 3, 2], thumb: ALONGSIDE },
  /** Flat hand folded at the knuckles. */
  bent: { index: [62, -2, 6, 4], middle: [62, 0, 6, 4], ring: [62, 1, 6, 4], little: [62, 4, 6, 4], thumb: ALONGSIDE },
  cupped: { index: [22, -2, 20, 10], middle: [22, 0, 20, 10], ring: [22, 1, 20, 10], little: [22, 4, 20, 10], thumb: ALONGSIDE },
  /** Fingertips together on the thumb. */
  flatO: { index: [58, -2, 14, 6], middle: [58, 0, 14, 6], ring: [59, 2, 14, 6], little: [60, 5, 14, 6], thumb: [18, 58, -20, 6, 4] },
  claw: { index: [18, 12, 48, 28], middle: [18, 2, 48, 28], ring: [18, -8, 48, 28], little: [18, -19, 48, 28], thumb: [58, 26, 0, 22, 18] },
  /** Open hand with the middle finger bent forward. */
  open8: { ...FANNED, middle: [42, 2, 12, 6], thumb: [62, 12, 0, 0, -5] },
  bentV: { index: [22, 9, 88, 42], middle: [22, -6, 88, 42], ring: FOLDED, little: FOLDED, thumb: [16.9, 41.7, 2.4, 41.5, 43.5] },
  thumbUp: { index: FOLDED, middle: FOLDED, ring: FOLDED, little: FOLDED, thumb: [72, 2, 0, 0, -8] },
  /** Index finger bent at the knuckle, to point back at the signer. */
  pointIn: { index: [58, 0, 10, 5], middle: FOLDED, ring: FOLDED, little: FOLDED, thumb: [16.9, 41.7, 2.4, 41.5, 43.5] },
  /** As if holding a pen. */
  pen: { index: [46, 0, 40, 18], middle: FOLDED, ring: FOLDED, little: FOLDED, thumb: [18, 44, -8, 16, 8] },
};

/** The same for both hands, as in a mirror. */
const both = (h: Hold): Pick<Key, "right" | "left"> => {
  const m = (v: Vec3): Vec3 => [-v[0], v[1], v[2]];
  return { right: h, left: { ...h, fingers: m(h.fingers), palm: m(h.palm), at: m(h.at), ...(h.arc ? { arc: m(h.arc) } : {}), ...(h.clear ? { clear: m(h.clear) } : {}) } };
};

const UP: Vec3 = [0, 1, 0];
const OUT: Vec3 = [-1, 0, 0];

const POINT_AT_SELF: Omit<Hold, "at"> = { shape: "pointIn", fingers: [0.84, 0.2, 0.02], palm: [-0.05, -0.28, -0.96], point: "index" };
/** The other hand held out flat, palm up. */
const PALM_UP: Hold = { shape: "flat", fingers: [-0.72, 0.02, 0.7], palm: [0, 1, -0.08], at: [0.05, 1.18, 0.31] };
const raised = (h: Hold, by: Vec3): Hold => ({ ...h, at: [h.at[0] + by[0], h.at[1] + by[1], h.at[2] + by[2]] });

const FIST_ON_PALM: Hold = { shape: "thumbUp", fingers: [0.62, 0.05, 0.78], palm: [0.78, 0, -0.62], on: "palm", at: [-0.01, 0.05, 0], clear: UP };
const TAP = { shape: "flatO", fingers: [0.93, 0.12, 0.35], palm: [0.15, -0.5, -0.85], point: "pinch", clear: OUT } as const;
const KNOW: Hold = { shape: "bent", fingers: [0.35, 0.92, 0.12], palm: [0.42, 0.05, -0.9], point: "tips", at: [-0.055, 1.655, 0.132], elbow: 1.3 };
const HOOK_DOWN: Hold = { shape: "X", fingers: [0.86, 0.05, 0.5], palm: [0.05, -1, 0], point: "hook", at: [0.0, 1.25, 0.3] };
const HOOK_UP: Hold = { shape: "X", fingers: [-0.86, 0.05, 0.5], palm: [0.05, 1, -0.1], point: "hook", at: [0, 0, 0], clear: [0, -1, 0] };
const flip = (h: Hold): Hold => ({ ...h, fingers: [-h.fingers[0], h.fingers[1], h.fingers[2]], palm: [-h.palm[0], h.palm[1], h.palm[2]], at: [-h.at[0], h.at[1], h.at[2]] });
const FIST: Hold = { shape: "S", fingers: [-0.78, 0, 0.62], palm: [0, -1, 0.05], at: [0.03, 1.21, 0.29] };
const Y_HAND = { shape: "Y", fingers: [0.18, 0.92, 0.35] } as const;
const world = (right: Vec3, left: Vec3): Pick<Key, "right" | "left"> => ({
  right: { shape: "W", fingers: [0.62, 0.25, 0.75], palm: [0.72, -0.2, -0.62], at: right, clear: OUT },
  left: { shape: "W", fingers: [-0.62, 0.25, 0.75], palm: [-0.72, -0.2, -0.62], at: left, clear: [1, 0, 0] },
});
const PEOPLE = { shape: "P", fingers: [0.12, 0.45, 0.88], palm: [0.15, -0.85, 0.45] } as const;
const ring = (at: Vec3, r: number, turn: number, plane: "side" | "front" = "side"): Vec3 => {
  const [c, s] = [r * Math.cos(2 * Math.PI * turn), r * Math.sin(2 * Math.PI * turn)];
  return plane === "side" ? [at[0], at[1] + c, at[2] + s] : [at[0] - s, at[1] + c, at[2]];
};
const people = (turn: number): Pick<Key, "right" | "left"> => ({
  right: { ...PEOPLE, at: ring([-0.11, 1.25, 0.31], 0.045, turn) },
  left: { ...PEOPLE, fingers: [-0.12, 0.45, 0.88], palm: [-0.15, -0.85, 0.45], at: ring([0.11, 1.25, 0.31], 0.045, turn + 0.5) },
});
const stack = (right: number, left: number, arc = false): Pick<Key, "right" | "left"> => ({
  right: { shape: "bent", fingers: [0.93, 0.3, 0.2], palm: [0.25, -0.95, 0.05], point: "tips", at: [0.012, right, 0.29], clear: OUT, ...(arc ? { arc: [-0.06, 0, 0] } : {}) },
  left: { shape: "bent", fingers: [-0.93, 0.3, 0.2], palm: [-0.25, -0.95, 0.05], point: "tips", at: [-0.012, left, 0.29], clear: [1, 0, 0], ...(arc ? { arc: [0.06, 0, 0] } : {}) },
});
const SCREEN: Hold = { shape: "5", fingers: [-0.6, 0.72, 0.35], palm: [-0.62, -0.1, -0.78], at: [0.06, 1.24, 0.24] };
const flicker = (lean: number): Hold => ({ shape: "5", fingers: [lean, 0.93, 0.3], palm: [0.3, -0.3, 0.9], point: "heel", on: "palm", at: [-0.03, 0, 0.045], clear: [0, 0, 1] });
const PEN: Hold = { shape: "pen", fingers: [0.62, -0.32, 0.7], palm: [0.25, -0.85, -0.45], point: "pinch", on: "palm", at: [0.035, 0.018, 0], clear: UP };
const KEYHOLE: Hold = { shape: "5", fingers: [-0.55, 0.25, 0.8], palm: [-0.75, 0.1, -0.55], at: [0.05, 1.2, 0.29] };
const SPEAK: Hold = { shape: "4", fingers: [0.12, 0.99, -0.05], palm: [0.95, -0.05, -0.3], point: "index", at: [-0.012, 1.55, 0.165], elbow: 1.25 };
const circleOnChest = (turn: number): Hold => ({ shape: "A", fingers: [0.92, 0.25, -0.15], palm: [0.1, 0, -1], at: ring([-0.015, 1.27, 0.19], 0.045, turn, "front") });
const sweep = (x: number, lean: number): Hold => ({ shape: "flat", fingers: [0.75 + lean, 0.02, 0.6 - lean], palm: [0.45, -0.35, -0.82], at: [x, 1.28, 0.27] });

export const SIGNS: readonly SignSpec[] = [
  {
    id: "ANSWER",
    keys: [
      { t: 0, right: { shape: "1", fingers: [0.05, 1, 0.1], palm: [0.1, -0.1, 1], at: [-0.06, 1.4, 0.2] }, left: { shape: "1", fingers: [-0.05, 1, 0.1], palm: [-0.1, -0.1, 1], at: [0.08, 1.35, 0.29] } },
      { t: 280, right: { shape: "1", fingers: [0.05, 0.12, 1], palm: [0.1, -1, 0.1], at: [-0.07, 1.3, 0.3] }, left: { shape: "1", fingers: [-0.05, 0.12, 1], palm: [-0.1, -1, 0.1], at: [0.09, 1.26, 0.36] } },
      { t: 400 },
    ],
  },
  { id: "BUILD", keys: [{ t: 0, ...stack(1.18, 1.15) }, { t: 230, ...stack(1.18, 1.22, true) }, { t: 460, ...stack(1.26, 1.22, true) }, { t: 690, ...stack(1.26, 1.3, true) }, { t: 780 }] },
  {
    id: "COMPUTER",
    keys: [
      { t: 0, left: { shape: "S", fingers: [-0.98, 0, 0.2], palm: [0, -1, 0], at: [-0.09, 1.2, 0.29] }, right: { shape: "C", fingers: [0.55, 0.45, 0.7], palm: [0.8, -0.35, -0.5], at: [-0.045, 1.315, 0.31] } },
      { t: 260, right: { shape: "C", fingers: [0.55, 0.45, 0.7], palm: [0.8, -0.35, -0.5], at: [0.02, 1.315, 0.3], arc: [0, 0.04, 0] } },
      { t: 520, right: { shape: "C", fingers: [0.55, 0.45, 0.7], palm: [0.8, -0.35, -0.5], at: [0.085, 1.315, 0.28], arc: [0, 0.04, 0] } },
      { t: 600 },
    ],
  },
  {
    id: "EASY",
    face: { mouthSmileLeft: 0.3, mouthSmileRight: 0.3 },
    keys: [0, 220, 380, 600].map((t, i) => ({
      t,
      left: { shape: "cupped", fingers: [-0.72, 0.35, 0.6], palm: [0.1, 0.8, -0.6], at: [0.05, 1.2, 0.28] } as Hold,
      right: { shape: "cupped", fingers: [0.7, 0.35, 0.6], palm: [-0.1, 0.8, -0.6], point: "tips", on: "tips", at: i % 2 ? [0.02, 0.06, 0.03] : [0.03, -0.035, 0.035], ...(i === 2 ? { arc: [-0.03, 0, 0.05] } : {}), clear: [-0.6, 0, 0.8] } as Hold,
    })),
  },
  {
    id: "FEEL",
    keys: [1.21, 1.33, 1.21, 1.33].map((y, i) => ({
      t: [0, 280, 460, 740][i]!,
      right: { shape: "open8", fingers: [0.9, 0.3, 0.05], palm: [0.15, 0, -1], point: "middle", at: [-0.005, y, 0.15], ...(i === 2 ? { arc: [0, 0, 0.05] } : {}) } as Hold,
    })),
  },
  {
    id: "FRIEND",
    face: { mouthSmileLeft: 0.3, mouthSmileRight: 0.3 },
    keys: [
      { t: 0, right: HOOK_DOWN, left: { ...HOOK_UP, on: "hook", at: [0, -0.012, 0] } },
      { t: 160 },
      { t: 390, right: { ...HOOK_DOWN, palm: [0.6, -0.6, -0.4], at: [-0.06, 1.26, 0.3] }, left: flip({ ...HOOK_DOWN, palm: [0.6, -0.6, -0.4], at: [-0.06, 1.22, 0.3] }) },
      { t: 640, left: flip(HOOK_DOWN), right: { ...flip(HOOK_UP), on: "hook", at: [0, -0.012, 0] } },
      { t: 800 },
    ],
  },
  {
    id: "GOOD",
    face: { mouthSmileLeft: 0.4, mouthSmileRight: 0.4 },
    keys: [
      { t: 0, left: PALM_UP, right: { shape: "flat", fingers: [0.5, 0.86, 0.05], palm: [0.2, 0.05, -0.97], point: "tips", at: [-0.01, 1.52, 0.145], elbow: 1.25 } },
      { t: 100 },
      { t: 420, right: { shape: "flat", fingers: [0.6, 0.05, 0.8], palm: [0.05, 1, -0.1], on: "palm", at: [0, 0.034, 0], arc: [0, 0.02, 0.05], clear: UP } },
      { t: 520 },
    ],
  },
  {
    id: "GOODBYE",
    face: { mouthSmileLeft: 0.4, mouthSmileRight: 0.4 },
    keys: ["flat", "bent", "flat", "bent", "flat"].map((shape, i) => ({ t: i * 170, right: { shape, fingers: [0.02, 1, 0.05], palm: [0.1, -0.05, 1], at: [-0.25, 1.4, 0.23] } as Hold })),
  },
  {
    id: "HARD",
    face: { browDownLeft: 0.3, browDownRight: 0.3 },
    keys: [0.15, 0.062, 0.062].map((up, i) => ({
      t: [0, 200, 340][i]!,
      left: { shape: "bentV", fingers: [-0.75, 0.05, 0.66], palm: [-0.4, -0.55, -0.72], at: [0.03, 1.2, 0.28] } as Hold,
      right: { shape: "bentV", fingers: [0.7, 0.05, 0.7], palm: [0.45, -0.55, -0.7], on: "palm", at: [-0.012, up, 0.004], clear: UP } as Hold,
    })),
  },
  { id: "HELP", keys: [{ t: 0, left: raised(PALM_UP, [0, -0.04, 0]), right: FIST_ON_PALM }, { t: 120 }, { t: 420, left: raised(PALM_UP, [0, 0.07, 0]), right: FIST_ON_PALM }, { t: 520 }] },
  {
    id: "HERE",
    keys: [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5].map((turn, i) => ({
      t: i * 110,
      ...both({ shape: "flat", fingers: [0.12, 0.05, 1], palm: [0.05, 1, 0], at: [-0.13 - 0.035 * Math.cos(2 * Math.PI * turn), 1.18, 0.33 + 0.03 * Math.sin(2 * Math.PI * turn)] }),
    })),
  },
  {
    id: "HOW",
    face: { browDownLeft: 0.4, browDownRight: 0.4 },
    keys: [
      { t: 0, ...both({ shape: "bent", fingers: [0.72, 0.1, 0.55], palm: [0.5, -0.35, -0.79], point: "knuckles", at: [-0.02, 1.25, 0.28], clear: OUT }) },
      { t: 100 },
      { t: 400, ...both({ shape: "bent", fingers: [0.35, 0.1, 0.93], palm: [0.25, 0.95, -0.2], point: "knuckles", at: [-0.045, 1.22, 0.32], clear: OUT }) },
      { t: 520 },
    ],
  },
  { id: "I", keys: [{ t: 0, right: { ...POINT_AT_SELF, at: [-0.03, 1.28, 0.2] } }, { t: 170, right: { ...POINT_AT_SELF, at: [-0.005, 1.28, 0.142] } }, { t: 380 }] },
  {
    id: "IMPORTANT",
    keys: [
      { t: 0, ...both({ shape: "F", fingers: [0.2, 0.1, 0.97], palm: [0.35, 0.93, -0.1], point: "knuckles", at: [-0.03, 1.2, 0.3], clear: OUT }) },
      { t: 420, ...both({ shape: "F", fingers: [0.02, 0.72, 0.69], palm: [0.72, -0.48, 0.48], point: "ring", at: [-0.004, 1.35, 0.31], arc: [-0.12, 0, 0], clear: OUT }) },
      { t: 560 },
    ],
  },
  { id: "KNOW", keys: [{ t: 0, right: KNOW }, { t: 140, right: raised(KNOW, [-0.02, 0, 0.045]) }, { t: 280, right: KNOW }, { t: 420 }] },
  {
    id: "LEARN",
    keys: [
      { t: 0, left: PALM_UP, right: { shape: "cupped", fingers: [0.45, -0.72, 0.5], palm: [-0.1, -0.6, -0.78], point: "tips", on: "palm", at: [0, 0.016, 0], clear: UP } },
      { t: 120 },
      { t: 480, right: { shape: "flatO", fingers: [0.45, 0.72, 0.1], palm: [0.4, -0.3, -0.85], point: "pinch", at: [-0.03, 1.675, 0.15], elbow: 1.3 } },
      { t: 600 },
    ],
  },
  { id: "MORE", keys: [0, 0.045, 0, 0.045, 0].map((x, i) => ({ t: [0, 130, 260, 390, 520][i]!, ...both({ ...TAP, at: [-x, 1.25, 0.29] }) })) },
  {
    id: "MUSIC",
    keys: [0, 1, 0, 1, 0].map((k, i) => ({
      t: i * 210,
      left: { shape: "flat", fingers: [-0.45, 0.02, 0.9], palm: [0.05, 1, 0], at: [0.09, 1.16, 0.37] } as Hold,
      right: sweep(k ? 0.075 : -0.045, k ? 0.1 : -0.2),
    })),
  },
  {
    id: "NEED",
    keys: [0, 1, 0, 1].map((k, i) => ({
      t: i * 170,
      right: { shape: "X", fingers: k ? [0.15, -0.42, 0.9] : [0.15, 0.42, 0.9], palm: k ? [0.05, -0.9, -0.42] : [0.05, -0.9, 0.42], at: [-0.16, k ? 1.22 : 1.27, 0.31] } as Hold,
    })),
  },
  {
    id: "NEW",
    keys: [
      { t: 0, left: PALM_UP, right: { shape: "cupped", fingers: [0.72, -0.05, 0.6], palm: [0.05, 1, -0.1], on: "tips", at: [-0.04, 0.06, 0], clear: UP } },
      { t: 180, right: { shape: "cupped", fingers: [0.75, 0.05, 0.55], palm: [0, 1, -0.1], on: "palm", at: [-0.02, 0.034, 0], clear: UP } },
      { t: 400, right: { shape: "cupped", fingers: [0.8, 0.3, 0.4], palm: [-0.3, 0.85, -0.3], on: "palm", at: [0.07, 0.1, -0.01] } },
      { t: 460 },
    ],
  },
  { id: "PEOPLE", keys: [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5].map((turn, i) => ({ t: i * 110, ...people(turn) })) },
  {
    id: "PLAY",
    face: { mouthSmileLeft: 0.4, mouthSmileRight: 0.4 },
    keys: [0, 1, 0, 1, 0].map((k, i) => ({ t: i * 130, ...both({ ...Y_HAND, palm: k ? [0.95, -0.1, 0.25] : [0.45, 0, -0.9], at: [-0.16, 1.27, 0.29] }) })),
  },
  {
    id: "QUESTION",
    face: { browInnerUp: 0.4 },
    keys: [
      { t: 0, right: { shape: "1", fingers: [0.05, 0.92, 0.4], palm: [0.05, -0.4, 0.92], at: [-0.19, 1.4, 0.27] } },
      { t: 170, right: { shape: "1", fingers: [0.05, 0.92, 0.4], palm: [0.05, -0.4, 0.92], at: [-0.23, 1.39, 0.29], arc: [0, 0.03, 0] } },
      { t: 380, right: { shape: "X", fingers: [0.05, 0.85, 0.52], palm: [0.05, -0.52, 0.85], at: [-0.19, 1.3, 0.3], arc: [-0.02, 0, 0] } },
      { t: 540, right: { shape: "1", fingers: [0.05, 0.55, 0.83], palm: [0.05, -0.83, 0.55], at: [-0.19, 1.28, 0.34] } },
    ],
  },
  { id: "SORRY", face: { browInnerUp: 0.5, mouthFrownLeft: 0.25, mouthFrownRight: 0.25 }, keys: [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2].map((turn, i) => ({ t: i * 100, right: circleOnChest(turn) })) },
  { id: "SPEAK", keys: [{ t: 0, right: SPEAK }, { t: 180, right: raised(SPEAK, [0, -0.005, 0.075]) }, { t: 360, right: SPEAK }, { t: 540, right: raised(SPEAK, [0, -0.005, 0.075]) }] },
  {
    id: "START",
    keys: [
      { t: 0, left: KEYHOLE, right: { shape: "1", fingers: [0.7, -0.05, 0.6], palm: [0.1, -1, 0.05], point: "index", on: "knuckles", at: [0.012, 0.022, 0.02], clear: OUT } },
      { t: 100 },
      { t: 380, right: { shape: "1", fingers: [0.7, -0.05, 0.6], palm: [-0.6, 0.45, -0.65], point: "index", on: "knuckles", at: [0.012, 0.022, 0.02], clear: OUT } },
      { t: 500 },
    ],
  },
  {
    id: "STOP",
    keys: [0.19, 0.022, 0.022].map((up, i) => ({
      t: [0, 200, 360][i]!,
      left: PALM_UP,
      right: { shape: "flat", fingers: [0.42, 0.42, 0.8], palm: [0.86, -0.1, -0.45], point: "edge", on: "palm", at: [-0.005, up, 0], clear: UP } as Hold,
    })),
  },
  {
    id: "THEY",
    keys: [
      { t: 0, right: { shape: "1", fingers: [-0.3, 0.02, 0.95], palm: [-0.1, -1, 0.05], at: [-0.2, 1.24, 0.33] } },
      { t: 330, right: { shape: "1", fingers: [-0.8, 0.02, 0.6], palm: [-0.1, -1, 0.05], at: [-0.34, 1.24, 0.25] } },
      { t: 420 },
    ],
  },
  { id: "TODAY", keys: [1.24, 1.15, 1.21, 1.15].map((y, i) => ({ t: [0, 180, 320, 480][i]!, ...both({ shape: "Y", fingers: [0.2, 0.15, 0.97], palm: [0.15, 0.97, -0.15], at: [-0.13, y, 0.3] }) })) },
  {
    id: "UNDERSTAND",
    face: { browInnerUp: 0.3, browOuterUpLeft: 0.3, browOuterUpRight: 0.3 },
    keys: ["S", "S", "1", "1"].map((shape, i) => ({ t: [0, 130, 230, 420][i]!, right: { shape, fingers: [0.08, 1, 0.02], palm: [0.5, 0.02, -0.86], at: [-0.17, 1.56, 0.16], elbow: 1.27 } as Hold })),
  },
  { id: "VIDEO", keys: [-0.28, 0.2, -0.28, 0.2, -0.28].map((lean, i) => ({ t: i * 140, left: SCREEN, right: raised(flicker(lean), i ? [0, 0, 0] : [-0.05, 0.02, 0.09]) })) },
  {
    id: "WANT",
    keys: [
      { t: 0, ...both({ shape: "5", fingers: [0.05, 0.12, 1], palm: [0.1, 1, -0.1], at: [-0.15, 1.21, 0.35] }) },
      { t: 330, ...both({ shape: "claw", fingers: [0.1, 0.2, 0.97], palm: [0.1, 0.97, -0.2], at: [-0.13, 1.18, 0.27] }) },
      { t: 440 },
    ],
  },
  {
    id: "WATCH",
    keys: [
      { t: 0, right: { shape: "V", fingers: [0.05, 0.12, 1], palm: [0.15, -1, 0.1], at: [-0.12, 1.47, 0.24], elbow: 1.36 } },
      { t: 330, right: { shape: "V", fingers: [0.08, 0, 1], palm: [0.15, -1, 0], at: [-0.1, 1.41, 0.37], elbow: 1.33 } },
      { t: 440 },
    ],
  },
  { id: "WE", keys: [{ t: 0, right: { ...POINT_AT_SELF, at: [-0.105, 1.29, 0.145] } }, { t: 90 }, { t: 400, right: { ...POINT_AT_SELF, at: [0.085, 1.29, 0.145], arc: [0, 0, 0.09] } }, { t: 480 }] },
  {
    id: "WELCOME",
    face: { mouthSmileLeft: 0.5, mouthSmileRight: 0.5 },
    keys: [
      { t: 0, right: { shape: "flat", fingers: [-0.25, 0.1, 0.96], palm: [0.2, 0.97, -0.05], at: [-0.3, 1.24, 0.33] } },
      { t: 420, right: { shape: "flat", fingers: [0.85, 0.03, 0.5], palm: [0.02, 0.95, -0.3], at: [-0.05, 1.15, 0.25], arc: [0, -0.02, 0.05] } },
      { t: 520 },
    ],
  },
  { id: "WHAT", face: { browDownLeft: 0.45, browDownRight: 0.45 }, keys: [0, 1, 0, 1, 0].map((k, i) => ({ t: i * 130, ...both({ shape: "5", fingers: [-0.15, 0.12, 1], palm: [0.12, 1, -0.05], at: [k ? -0.23 : -0.17, 1.19, 0.33] }) })) },
  { id: "WORK", keys: [0.105, 0.052, 0.105, 0.052].map((up, i) => ({ t: i * 140, left: FIST, right: { shape: "S", fingers: [0.62, 0, 0.78], palm: [0, -1, 0.05], point: "wrist", on: "wrist", at: [0, up, 0.01] } as Hold })) },
  {
    id: "WORLD",
    keys: [0, 0.25, 0.5, 0.75, 1].map((turn, i) => ({ t: i * 140, ...world(ring([-0.05, 1.23, 0.3], 0.072, turn), ring([0.05, 1.21, 0.3], 0.055, turn + 0.5)) })).concat([{ t: 680 } as never]),
  },
  {
    id: "WRITE",
    keys: [
      { t: 0, left: PALM_UP, right: PEN },
      ...[0.02, 0.0, -0.02, -0.045].map((x, i) => ({ t: 150 + i * 130, right: { ...PEN, at: [x, 0.022, i % 2 ? -0.012 : 0.012] as Vec3 } })),
    ],
  },
  { id: "YOU", keys: [{ t: 0, right: { shape: "1", fingers: [0.12, 0.04, 1], palm: [0.25, -0.96, 0], at: [-0.15, 1.27, 0.3] } }, { t: 180, right: { shape: "1", fingers: [0.12, 0.04, 1], palm: [0.25, -0.96, 0], at: [-0.13, 1.27, 0.37] } }, { t: 380 }] },
];
