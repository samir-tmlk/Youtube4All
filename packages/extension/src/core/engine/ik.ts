/**
 * Analytical two-bone IK for the arms (shoulder -> elbow -> wrist).
 *
 * Used to move a sign to a spatial locus: the palm is translated by a world
 * offset while the hand's world orientation (palm facing, finger direction)
 * and the arm's swivel plane are preserved, so the handshape still reads
 * correctly from the viewer.
 *
 * Steps (closed form, no iteration):
 *  1. Clamp the wrist target to the reachable shell, respecting the elbow's
 *     flexion limit, and project it out of the torso volume.
 *  2. Elbow: law of cosines gives the interior angle for the target
 *     distance; the forearm is rotated about the elbow hinge axis (the
 *     normal of the current arm plane, or the anatomical hinge when the arm
 *     is straight).
 *  3. Shoulder: shortest-arc rotation of the whole chain onto the target
 *     direction, which keeps the swivel (elbow pole) close to the source pose.
 *  4. Wrist: the hand's local rotation is recomputed so its world rotation
 *     is unchanged.
 */

import {
  type Quat,
  type Vec3,
  IDENTITY,
  clamp,
  conjugate,
  fromAxisAngle,
  fromUnitVectors,
  multiply,
  normalize,
  rotateVec,
  vAdd,
  vCross,
  vDot,
  vLength,
  vNormalize,
  vScale,
  vSub,
} from "../math/quat";
import { type Side, armBones } from "./bones";
import { CANONICAL_TORSO, worldTransform } from "./kinematics";

/** Maximum elbow flexion (radians); the interior angle never drops below pi - this. */
export const MAX_ELBOW_FLEXION = (150 * Math.PI) / 180;
/** Keeps the chain a hair short of full extension to avoid the singular straight arm. */
const REACH_EPS = 0.995;

export interface ArmIkResult {
  /** New local rotations for upperArm, lowerArm and hand. */
  bones: Record<string, Quat>;
  /** Distance (m) between the requested and the achieved wrist position. */
  error: number;
}

export interface ArmIkOptions {
  /** Keep the target in front of the torso box inflated by this margin (m). Default 0.04. */
  torsoMargin?: number;
}

/** Anatomical elbow flexion axis in the upper arm's local frame (VRM 1.0 normalized). */
function localFlexionAxis(side: Side): Vec3 {
  return side === "right" ? [0, 1, 0] : [0, -1, 0];
}

function angleBetweenVecs(a: Readonly<Vec3>, b: Readonly<Vec3>): number {
  return Math.atan2(vLength(vCross(a, b)), vDot(a, b));
}

/** Pushes a point that lies inside the (inflated) torso box out through its front face. */
export function projectOutOfTorso(p: Readonly<Vec3>, margin = 0.04): Vec3 {
  const t = CANONICAL_TORSO;
  const inside =
    Math.abs(p[0]) < t.halfWidth + margin &&
    p[1] > t.minY - margin &&
    p[1] < t.maxY + margin &&
    p[2] < t.frontZ + margin &&
    p[2] > t.backZ - margin;
  return inside ? [p[0], p[1], t.frontZ + margin] : [p[0], p[1], p[2]];
}

/** Applies a world-space rotation to a bone, expressed back in its parent's frame. */
function rotateInWorld(local: Readonly<Quat>, parentWorld: Readonly<Quat>, delta: Readonly<Quat>): Quat {
  return normalize(multiply(conjugate(parentWorld), multiply(delta, multiply(parentWorld, local))));
}

/**
 * Solves the arm so that the wrist reaches `wristTarget` (world space).
 * `rotations` is not modified.
 */
export function solveArmIk(
  side: Side,
  rotations: Readonly<Record<string, Readonly<Quat>>>,
  wristTarget: Readonly<Vec3>,
  options: ArmIkOptions = {},
): ArmIkResult {
  const b = armBones(side);
  const work: Record<string, Quat> = {};
  for (const [k, v] of Object.entries(rotations)) work[k] = [...v] as Quat;
  for (const bone of [b.upperArm, b.lowerArm, b.hand]) work[bone] ??= [...IDENTITY] as Quat;

  const shoulderParent = worldTransform(b.shoulder, work).rotation;
  const upperW = worldTransform(b.upperArm, work);
  const lowerW = worldTransform(b.lowerArm, work);
  const handW = worldTransform(b.hand, work);
  const S = upperW.position;
  const E = lowerW.position;
  const W = handW.position;
  const lenA = vLength(vSub(E, S));
  const lenB = vLength(vSub(W, E));

  // 1. Reachable, collision-free target.
  let target = projectOutOfTorso(wristTarget, options.torsoMargin ?? 0.04);
  const minInterior = Math.PI - MAX_ELBOW_FLEXION;
  const minReach = Math.sqrt(lenA * lenA + lenB * lenB - 2 * lenA * lenB * Math.cos(minInterior));
  const maxReach = (lenA + lenB) * REACH_EPS;
  const toTarget = vSub(target, S);
  const dist = vLength(toTarget);
  const d = clamp(dist, minReach, maxReach);
  if (dist > 1e-9 && d !== dist) target = vAdd(S, vScale(toTarget, d / dist));

  // 2. Elbow hinge.
  const u = vSub(S, E);
  const v = vSub(W, E);
  const interiorNow = angleBetweenVecs(u, v);
  const interiorGoal = Math.acos(clamp((lenA * lenA + lenB * lenB - d * d) / (2 * lenA * lenB), -1, 1));
  let flexAxis = vNormalize(vCross(v, u)); // rotating v about (v x u) closes the elbow
  if (vLength(flexAxis) < 1e-6) flexAxis = vNormalize(rotateVec(upperW.rotation, localFlexionAxis(side)));
  const flexDelta = interiorNow - interiorGoal;
  if (Math.abs(flexDelta) > 1e-9) {
    work[b.lowerArm] = rotateInWorld(work[b.lowerArm]!, upperW.rotation, fromAxisAngle(flexAxis, flexDelta));
  }

  // 3. Shoulder: aim the shoulder->wrist line at the target.
  const wristNow = worldTransform(b.hand, work).position;
  const aim = fromUnitVectors(vSub(wristNow, S), vSub(target, S));
  work[b.upperArm] = rotateInWorld(work[b.upperArm]!, shoulderParent, aim);

  // 4. Keep the hand's world orientation.
  const lowerWorldNew = worldTransform(b.lowerArm, work).rotation;
  work[b.hand] = normalize(multiply(conjugate(lowerWorldNew), handW.rotation));

  const achieved = worldTransform(b.hand, work).position;
  return {
    bones: { [b.upperArm]: work[b.upperArm]!, [b.lowerArm]: work[b.lowerArm]!, [b.hand]: work[b.hand]! },
    error: vLength(vSub(achieved, wristTarget)),
  };
}

/** Convenience: translate the wrist by a world-space offset. */
export function offsetArm(
  side: Side,
  rotations: Readonly<Record<string, Readonly<Quat>>>,
  offset: Readonly<Vec3>,
  options?: ArmIkOptions,
): ArmIkResult {
  const wrist = worldTransform(armBones(side).hand, rotations).position;
  return solveArmIk(side, rotations, vAdd(wrist, offset), options);
}
