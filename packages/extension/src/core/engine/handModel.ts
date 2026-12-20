/**
 * The realistic avatar's right hand: joint positions, bone lengths, skin
 * thickness and the way its thumb bends, all measured on the model itself
 * (`tests/handModel.test.ts` checks them against the file).
 *
 * Handshapes whose thumb must touch a given finger can only be authored and
 * checked against real dimensions, and so can the way from one to the next.
 */

import {
  type Quat,
  type Vec3,
  IDENTITY,
  fromAxisAngle,
  fromEuler,
  fromUnitVectors,
  multiply,
  normalize,
  rotateVec,
  vAdd,
  vCross,
  vNormalize,
  vScale,
} from "../math/quat";
import { segmentDistance } from "./armContact";
import { type FingerName, FINGER_NAMES, fingerBone } from "./bones";

interface FingerShape {
  /** First joint, relative to the wrist (m). */
  base: Vec3;
  /** Direction at rest. */
  dir: Vec3;
  lengths: Vec3;
  /** Skin thickness around each bone (m). */
  radii: Vec3;
  /** Side of the finger that touches things, at rest. */
  pad: Vec3;
}

const ALONG: Vec3 = [-1, 0, 0];
const PALMAR: Vec3 = [0, -1, 0];
const THUMB_REST = vNormalize([-0.6, -0.15, 0.78]);
/** Joint axis of the thumb: it bends across the palm, not towards it. */
const THUMB_HINGE = vNormalize([0.228, -0.974, -0.012]);

export const HAND: Readonly<Record<FingerName, FingerShape>> = {
  Thumb: {
    base: [-0.0239, -0.0227, 0.0252],
    dir: THUMB_REST,
    lengths: [0.0325, 0.0338, 0.0255],
    radii: [0.012, 0.0104, 0.009],
    pad: vNormalize(vCross(THUMB_HINGE, THUMB_REST)),
  },
  Index: { base: [-0.0832, -0.0074, 0.0211], dir: ALONG, lengths: [0.0379, 0.0243, 0.0212], radii: [0.01, 0.0081, 0.0072], pad: PALMAR },
  Middle: { base: [-0.0821, 0, 0], dir: ALONG, lengths: [0.0429, 0.0275, 0.0235], radii: [0.0102, 0.0083, 0.0074], pad: PALMAR },
  Ring: { base: [-0.0748, -0.0019, -0.0194], dir: ALONG, lengths: [0.039, 0.0266, 0.0222], radii: [0.0097, 0.0079, 0.0073], pad: PALMAR },
  Little: { base: [-0.0639, -0.0074, -0.0375], dir: ALONG, lengths: [0.0307, 0.0203, 0.0204], radii: [0.0082, 0.0074, 0.0066], pad: PALMAR },
};
const PALM_RADIUS = 0.011;

/** Knuckle flexion, sideways spread (+ towards the thumb), then the two outer joints, in degrees. */
export type FingerAngles = readonly [knuckle: number, spread: number, middle: number, end: number];
/**
 * In degrees: where the thumb's base bone points (from along the fingers (0) to
 * straight out sideways (90), and down from the palm's plane), its roll, then
 * the flexion of its two outer joints.
 */
export type ThumbAngles = readonly [out: number, down: number, roll: number, middle: number, end: number];

export interface HandAngles {
  index: FingerAngles;
  middle: FingerAngles;
  ring: FingerAngles;
  little: FingerAngles;
  thumb: ThumbAngles;
}

const RAD = Math.PI / 180;

/** Right-hand finger bone rotations for the given joint angles. */
export function handBones(hand: HandAngles): Record<string, Quat> {
  const out: Record<string, Quat> = {};
  for (const [finger, a] of [["Index", hand.index], ["Middle", hand.middle], ["Ring", hand.ring], ["Little", hand.little]] as const) {
    out[fingerBone("right", finger, 0)] = fromEuler(0, a[1] * RAD, a[0] * RAD);
    out[fingerBone("right", finger, 1)] = fromEuler(0, 0, a[2] * RAD);
    out[fingerBone("right", finger, 2)] = fromEuler(0, 0, a[3] * RAD);
  }
  const [sideways, down, roll, middle, end] = hand.thumb.map((v) => v * RAD) as [number, number, number, number, number];
  const base: Vec3 = [-Math.cos(down) * Math.cos(sideways), -Math.sin(down), Math.cos(down) * Math.sin(sideways)];
  out[fingerBone("right", "Thumb", 0)] = normalize(multiply(fromAxisAngle(base, roll), fromUnitVectors(THUMB_REST, base)));
  out[fingerBone("right", "Thumb", 1)] = fromAxisAngle(THUMB_HINGE, middle);
  out[fingerBone("right", "Thumb", 2)] = fromAxisAngle(THUMB_HINGE, end);
  return out;
}

/** A finger bone with its skin, relative to the wrist. */
export interface HandSegment {
  finger: FingerName;
  joint: 0 | 1 | 2;
  line: readonly [Vec3, Vec3];
  radius: number;
  /** Unit vectors: along the bone, and out of the side that touches things. */
  along: Vec3;
  pad: Vec3;
}

export function handSegments(bones: Readonly<Record<string, Readonly<Quat>>>): HandSegment[] {
  const out: HandSegment[] = [];
  for (const finger of FINGER_NAMES) {
    const { base, dir, lengths, radii, pad } = HAND[finger];
    let rotation: Quat = [...IDENTITY] as Quat;
    let from = base;
    for (const joint of [0, 1, 2] as const) {
      rotation = multiply(rotation, bones[fingerBone("right", finger, joint)] ?? IDENTITY);
      const along = rotateVec(rotation, dir);
      const to = vAdd(from, vScale(along, lengths[joint]));
      out.push({ finger, joint, line: [from, to], radius: radii[joint], along, pad: rotateVec(rotation, pad) });
      from = to;
    }
  }
  return out;
}

const PALM: readonly (readonly [Vec3, Vec3])[] = (["Index", "Middle", "Ring", "Little"] as const).map((f) => [[0, 0, 0], HAND[f].base]);

export interface HandOverlap {
  depth: number;
  parts: string;
}

/** Every pair of finger bones (and fingertips with the palm) closer than their skin allows, in meters. */
export function handOverlaps(segments: readonly HandSegment[]): HandOverlap[] {
  const out: HandOverlap[] = [];
  segments.forEach((a, i) => {
    for (const b of segments.slice(i + 1)) {
      if (a.finger === b.finger) continue;
      // Neighbouring fingers grow out of the same knuckles, the thumb's base out of the palm.
      if (a.joint === 0 && b.joint === 0) continue;
      const depth = a.radius + b.radius - segmentDistance([...a.line], [...b.line]);
      if (depth > 0) out.push({ depth, parts: `${a.finger}${a.joint}/${b.finger}${b.joint}` });
    }
    if (a.joint === 0) return;
    for (const ray of PALM) {
      const depth = a.radius + PALM_RADIUS - segmentDistance([...a.line], [...ray]);
      if (depth > 0) out.push({ depth, parts: `${a.finger}${a.joint}/palm` });
    }
  });
  return out;
}

/** Deepest overlap in the hand, 0 when everything is clear. */
export function handOverlap(bones: Readonly<Record<string, Readonly<Quat>>>): HandOverlap {
  return handOverlaps(handSegments(bones)).reduce((w, o) => (o.depth > w.depth ? o : w), { depth: 0, parts: "" });
}
