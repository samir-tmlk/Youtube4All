/**
 * Hand-to-hand contact: hands that meet should touch, not pass through each other.
 *
 * Authored two-handed signs (MORE, FRIEND, WORK) bring both palms to the same
 * point, which ignores the length of the fingers. Like crossed arms, they get one
 * constant offset for the whole sign: the hands are moved apart just enough to
 * touch at their closest moment, so the rhythm of the contact is kept.
 */

import { type Quat, type Vec3, vAdd, vLength, vScale, vSub } from "../math/quat";
import { type Steps, finish, segmentDistance } from "./armContact";
import { handParts } from "./handGeometry";
import { offsetArm } from "./ik";
import { palmPosition } from "./kinematics";

type Bones = Record<string, Quat>;

/** Deeper than this (m) is a visible collision; skin gives way up to here. */
const TOLERANCE_M = 0.004;
const COARSE_M = 0.02;
const FINE_M = 0.005;
/** Most that each hand moves (m). */
const MAX_OFFSET_M = 0.14;
/** Palms further apart than this cannot touch, fingers included. */
const REACH_M = 0.34;

/** How deep the two hands are inside each other (m); negative is the gap between them. */
export function handOverlap(bones: Readonly<Bones>): number {
  const palms = vLength(vSub(palmPosition("right", bones), palmPosition("left", bones)));
  if (palms > REACH_M) return REACH_M - palms;
  const left = handParts("left", bones);
  let depth = -Infinity;
  for (const a of handParts("right", bones)) {
    for (const b of left) depth = Math.max(depth, a.radius + b.radius - segmentDistance(a.line, b.line));
  }
  return depth;
}

/** Moves the right hand by `offset` and the left hand by its opposite. */
export function spreadHands(bones: Bones, offset: Readonly<Vec3>): void {
  Object.assign(bones, offsetArm("right", bones, offset).bones);
  Object.assign(bones, offsetArm("left", bones, vScale(offset, -1)).bones);
}

/**
 * The offset of the right hand (the left gets the opposite) that stops the hands
 * from overlapping in any of the poses, or null when they never do. `settle`
 * applies the corrections that follow at playback.
 */
export function findHandSpread(poses: readonly Readonly<Bones>[], settle: (bones: Bones) => void): Vec3 | null {
  return finish(handSpreadSearch(poses, settle));
}

/** `findHandSpread` in short steps, so it can be spread over several frames. */
export function* handSpreadSearch(poses: readonly Readonly<Bones>[], settle: (bones: Bones) => void): Steps<Vec3 | null> {
  const settled = (pose: Readonly<Bones>, offset?: Vec3): Bones => {
    const bones = { ...pose };
    if (offset) spreadHands(bones, offset);
    settle(bones);
    return bones;
  };
  const colliding = poses
    .map((pose) => ({ pose, bones: settled(pose) }))
    .map((c) => ({ ...c, depth: handOverlap(c.bones) }))
    .filter((c) => c.depth > -COARSE_M)
    .sort((x, y) => y.depth - x.depth);
  if (!colliding.length || colliding[0]!.depth <= TOLERANCE_M) return null;
  // Apart means back the way they came: along the line between the palms.
  const between = colliding.reduce<Vec3>(
    (sum, { bones }) => vAdd(sum, vSub(palmPosition("right", bones), palmPosition("left", bones))),
    [0, 0, 0],
  );
  const distance = vLength(between);
  const apart: Vec3 = distance / colliding.length > 0.02 ? vScale(between, 1 / distance) : [-1, 0, 0];

  // Worst pose first, so an offset that is too small is dismissed at once.
  const clear = (m: number) => colliding.every(({ pose }) => handOverlap(settled(pose, vScale(apart, m))) <= TOLERANCE_M);

  // Search from the outside in: from the inside, the first gap found can be one
  // where the fingers are interlocked without touching.
  let m = MAX_OFFSET_M;
  for (const step of [COARSE_M, FINE_M]) {
    while (m - step > 0 && clear(m - step)) {
      m -= step;
      yield;
    }
    yield;
  }
  return vScale(apart, m);
}
