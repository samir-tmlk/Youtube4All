/**
 * Canonical hand: finger bone layout shared by the mannequin and by contact
 * handling, which needs to know where the fingers are, not only the palm.
 */

import { type Quat, type Vec3, IDENTITY, multiply, rotateVec, vAdd, vNormalize, vScale } from "../math/quat";
import { type FingerName, type Side, FINGER_NAMES, armBones, fingerBone } from "./bones";
import { worldTransform } from "./kinematics";

export interface FingerLayout {
  base: Vec3;
  dir: Vec3;
  lengths: Vec3;
  radius: number;
}

/** Right-hand finger layout relative to the hand joint (left is mirrored), in meters. */
export const RIGHT_FINGERS: Readonly<Record<FingerName, FingerLayout>> = {
  Thumb: { base: [-0.02, -0.006, 0.026], dir: [-0.6, -0.15, 0.78], lengths: [0.04, 0.032, 0.028], radius: 0.0105 },
  Index: { base: [-0.088, 0, 0.026], dir: [-1, 0, 0], lengths: [0.044, 0.027, 0.022], radius: 0.0095 },
  Middle: { base: [-0.092, 0, 0.008], dir: [-1, 0, 0], lengths: [0.048, 0.03, 0.023], radius: 0.0095 },
  Ring: { base: [-0.088, 0, -0.01], dir: [-1, 0, 0], lengths: [0.045, 0.028, 0.022], radius: 0.009 },
  Little: { base: [-0.08, 0, -0.027], dir: [-1, 0, 0], lengths: [0.036, 0.022, 0.019], radius: 0.008 },
};

const PALM_RADIUS = 0.011;
/** Thumbs of realistic hands are fleshier than the mannequin's. */
const THUMB_CONTACT_RADIUS = 0.02;

/** A bone of the hand in world space, as a line with a thickness. */
export interface HandPart {
  line: readonly [Vec3, Vec3];
  radius: number;
}

/** Every finger bone, then the four palm rays (wrist to knuckle). */
export function handParts(side: Side, bones: Readonly<Record<string, Readonly<Quat>>>): HandPart[] {
  const hand = worldTransform(armBones(side).hand, bones);
  const place = ([x, y, z]: Readonly<Vec3>): Vec3 => [side === "right" ? x : -x, y, z];
  const fingers: HandPart[] = [];
  const palm: HandPart[] = [];
  for (const finger of FINGER_NAMES) {
    const { base, dir, lengths, radius } = RIGHT_FINGERS[finger];
    const along = vNormalize(place(dir));
    let rotation = hand.rotation;
    let from = vAdd(hand.position, rotateVec(rotation, place(base)));
    if (finger !== "Thumb") palm.push({ line: [hand.position, from], radius: PALM_RADIUS });
    for (const j of [0, 1, 2] as const) {
      rotation = multiply(rotation, bones[fingerBone(side, finger, j)] ?? IDENTITY);
      const to = vAdd(from, rotateVec(rotation, vScale(along, lengths[j])));
      fingers.push({ line: [from, to], radius: finger === "Thumb" ? THUMB_CONTACT_RADIUS : radius });
      from = to;
    }
  }
  return [...fingers, ...palm];
}
