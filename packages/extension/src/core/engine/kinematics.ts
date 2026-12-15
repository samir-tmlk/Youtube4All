/**
 * Lightweight forward kinematics on a canonical VRM 1.0 normalized skeleton.
 *
 * In three-vrm's normalized humanoid every bone has an identity rest rotation
 * (T-pose, model facing +Z, character's left along +X). Bone lengths differ
 * between avatars but the rotational frame logic does not, so a canonical set
 * of proportions is enough to reason about hand placement (torso avoidance,
 * loci, unit tests) without loading any 3D asset.
 */

import {
  type Quat,
  type Vec3,
  IDENTITY,
  conjugate,
  fromAxisAngle,
  multiply,
  normalize,
  rotateVec,
  vAdd,
  vCross,
  vLength,
  vNormalize,
  vSub,
} from "../math/quat";
import { type Side, armBones } from "./bones";

/** Bone offset from its parent in normalized (rest) space, meters. */
export interface BoneDef {
  parent: string | null;
  offset: Vec3;
}

/** Canonical adult proportions (also used to build the procedural mannequin). */
export const CANONICAL_SKELETON: Record<string, BoneDef> = {
  hips: { parent: null, offset: [0, 0.95, 0] },
  spine: { parent: "hips", offset: [0, 0.1, 0] },
  chest: { parent: "spine", offset: [0, 0.14, 0] },
  upperChest: { parent: "chest", offset: [0, 0.12, 0] },
  neck: { parent: "upperChest", offset: [0, 0.14, 0] },
  head: { parent: "neck", offset: [0, 0.09, 0] },
  leftShoulder: { parent: "upperChest", offset: [0.03, 0.1, 0] },
  leftUpperArm: { parent: "leftShoulder", offset: [0.13, 0, 0] },
  leftLowerArm: { parent: "leftUpperArm", offset: [0.27, 0, 0] },
  leftHand: { parent: "leftLowerArm", offset: [0.24, 0, 0] },
  rightShoulder: { parent: "upperChest", offset: [-0.03, 0.1, 0] },
  rightUpperArm: { parent: "rightShoulder", offset: [-0.13, 0, 0] },
  rightLowerArm: { parent: "rightUpperArm", offset: [-0.27, 0, 0] },
  rightHand: { parent: "rightLowerArm", offset: [-0.24, 0, 0] },
};

/** Distance from the wrist joint to the palm center, along the finger axis. */
export const PALM_CENTER_OFFSET = 0.08;

export type BoneRotations = Readonly<Record<string, Readonly<Quat>>>;

export interface WorldTransform {
  position: Vec3;
  rotation: Quat;
}

/** Computes world transforms for `bone` and all its ancestors. */
export function worldTransform(
  bone: string,
  rotations: BoneRotations,
  skeleton: Record<string, BoneDef> = CANONICAL_SKELETON,
): WorldTransform {
  const chain: string[] = [];
  let cur: string | null = bone;
  while (cur) {
    chain.unshift(cur);
    cur = skeleton[cur]?.parent ?? null;
  }
  let position: Vec3 = [0, 0, 0];
  let rotation: Quat = [0, 0, 0, 1];
  for (const name of chain) {
    const def = skeleton[name];
    if (!def) continue;
    position = vAdd(position, rotateVec(rotation, def.offset));
    rotation = normalize(multiply(rotation, rotations[name] ?? IDENTITY));
  }
  return { position, rotation };
}

/** World-space position of the palm center of one hand. */
export function palmPosition(side: Side, rotations: BoneRotations): Vec3 {
  const hand = worldTransform(armBones(side).hand, rotations);
  const dir: Vec3 = side === "right" ? [-PALM_CENTER_OFFSET, 0, 0] : [PALM_CENTER_OFFSET, 0, 0];
  return vAdd(hand.position, rotateVec(hand.rotation, dir));
}

/** Axis-aligned torso volume in normalized avatar space (meters). */
export interface TorsoVolume {
  halfWidth: number;
  minY: number;
  maxY: number;
  /** Front surface of the chest/abdomen (+Z is the avatar's front). */
  frontZ: number;
  backZ: number;
}

export const CANONICAL_TORSO: TorsoVolume = {
  halfWidth: 0.16,
  minY: 0.9,
  maxY: 1.42,
  frontZ: 0.11,
  backZ: -0.12,
};

/**
 * How far (meters) a point must move forward (+Z) to clear the torso volume
 * inflated by `margin`. Returns 0 when the point is already clear.
 */
export function torsoPenetration(p: Readonly<Vec3>, margin = 0.04, torso = CANONICAL_TORSO): number {
  const insideX = Math.abs(p[0]) < torso.halfWidth + margin;
  const insideY = p[1] > torso.minY - margin && p[1] < torso.maxY + margin;
  const insideZ = p[2] < torso.frontZ + margin && p[2] > torso.backZ - margin;
  if (!(insideX && insideY && insideZ)) return 0;
  return torso.frontZ + margin - p[2];
}

/**
 * Rotates the upper arm about the shoulder (in parent space) so that the palm
 * swings toward the avatar's front by approximately `angle` radians.
 *
 * Returns the new local rotation for the upper arm.
 */
export function swingArmForward(
  side: Side,
  rotations: BoneRotations,
  angle: number,
): Quat {
  const bones = armBones(side);
  const upperLocal = rotations[bones.upperArm] ?? IDENTITY;
  if (Math.abs(angle) < 1e-6) return [...upperLocal] as Quat;
  const shoulderJoint = worldTransform(bones.upperArm, rotations);
  const parentRot = worldTransform(bones.shoulder, rotations).rotation;
  const palm = palmPosition(side, rotations);
  const reach = vSub(palm, shoulderJoint.position);
  let axis = vCross(reach, [0, 0, 1]);
  if (vLength(axis) < 1e-6) {
    // Reach already points straight forward/backward: swing about the X axis.
    axis = [1, 0, 0];
  }
  const worldSwing = fromAxisAngle(vNormalize(axis), angle);
  // newLocal = P^-1 * R * P * local  (apply the swing in world space).
  return normalize(
    multiply(conjugate(parentRot), multiply(worldSwing, multiply(parentRot, upperLocal))),
  );
}

/**
 * Pushes a hand out of the torso volume by swinging the arm forward.
 * Iterates a few times because the swing is a rotation, not a translation.
 */
export function resolveTorsoCollision(
  side: Side,
  rotations: Record<string, Quat>,
  margin = 0.04,
): boolean {
  const bones = armBones(side);
  let changed = false;
  for (let i = 0; i < 4; i++) {
    const palm = palmPosition(side, rotations);
    const depth = torsoPenetration(palm, margin);
    if (depth <= 1e-4) break;
    const shoulder = worldTransform(bones.upperArm, rotations).position;
    const radius = Math.max(0.15, vLength(vSub(palm, shoulder)));
    rotations[bones.upperArm] = swingArmForward(side, rotations, Math.min(0.6, (depth * 1.1) / radius));
    changed = true;
  }
  return changed;
}
