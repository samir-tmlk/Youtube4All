/**
 * Arm-to-arm contact: keeps crossed arms (LOVE) from passing through each
 * other by placing one arm in front of the other.
 *
 * The correction is a single forward offset for the whole sign, found once from
 * a few of its poses. A per-frame push was tried first: it has to turn on while
 * the arms close in on each other, which multiplies their speed and makes them
 * pop. A constant offset adds no speed, and signs without overlap are untouched.
 *
 * Only forearm-forearm and forearm-hand overlap counts. Hand-to-hand contact is
 * meaningful in ASL (MORE, FRIEND) and is left alone.
 */

import { type Quat, type Vec3, clamp, vAdd, vDot, vLength, vScale, vSub } from "../math/quat";
import { type Side, armBones } from "./bones";
import { offsetArm } from "./ik";
import { palmPosition, worldTransform } from "./kinematics";

type Bones = Readonly<Record<string, Readonly<Quat>>>;
type Segment = readonly [Vec3, Vec3];

/** Center lines closer than this (m) mean the arms are visibly inside each other. */
export const ARM_OVERLAP_M = 0.055;
/** Center-line distance (m) after the correction: about two forearm radii. */
export const ARM_CLEARANCE_M = 0.075;
const STEP_M = 0.01;
const MAX_FORWARD_M = 0.2;
/** Only used when the front arm runs out of reach (signs directed at the viewer). */
const MAX_BACKWARD_M = 0.12;
/** The left arm goes in front only when it already is, by this much (m). */
const LEFT_IN_FRONT_M = 0.03;

export interface ArmSeparation {
  /** The arm that moves toward the viewer. */
  side: Side;
  /** How far it moves (m). */
  forward: number;
  /** How far the other arm moves toward the signer's body (m); usually 0. */
  backward: number;
}

/** Shortest distance (m) between two segments. */
export function segmentDistance([p1, q1]: Segment, [p2, q2]: Segment): number {
  const d1 = vSub(q1, p1);
  const d2 = vSub(q2, p2);
  const r = vSub(p1, p2);
  const a = Math.max(vDot(d1, d1), 1e-12);
  const e = Math.max(vDot(d2, d2), 1e-12);
  const b = vDot(d1, d2);
  const c = vDot(d1, r);
  const f = vDot(d2, r);
  const denom = a * e - b * b;
  let s = denom > 1e-12 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
  const tRaw = (b * s + f) / e;
  const t = clamp(tRaw, 0, 1);
  if (t !== tRaw) s = clamp((b * t - c) / a, 0, 1);
  return vLength(vSub(vAdd(p1, vScale(d1, s)), vAdd(p2, vScale(d2, t))));
}

function armSegments(side: Side, bones: Bones): { forearm: Segment; hand: Segment } {
  const names = armBones(side);
  const wrist = worldTransform(names.hand, bones).position;
  return {
    forearm: [worldTransform(names.lowerArm, bones).position, wrist],
    hand: [wrist, palmPosition(side, bones)],
  };
}

/** Closest the arms get (m), ignoring hand-to-hand contact. */
export function armDistance(bones: Bones): number {
  const r = armSegments("right", bones);
  const l = armSegments("left", bones);
  return Math.min(
    segmentDistance(r.forearm, l.forearm),
    segmentDistance(r.forearm, l.hand),
    segmentDistance(r.hand, l.forearm),
  );
}

export function applySeparation(bones: Record<string, Quat>, sep: ArmSeparation): void {
  Object.assign(bones, offsetArm(sep.side, bones, [0, 0, sep.forward]).bones);
  if (sep.backward > 0) {
    Object.assign(bones, offsetArm(sep.side === "right" ? "left" : "right", bones, [0, 0, -sep.backward]).bones);
  }
}

/**
 * The offset that keeps the arms apart in every given pose of a sign, or null
 * when they never overlap. The right (usually dominant) arm goes in front
 * unless the left one already is.
 */
export function findSeparation(poses: readonly Bones[]): ArmSeparation | null {
  const overlapping = poses.filter((b) => armDistance(b) < ARM_OVERLAP_M);
  if (overlapping.length === 0) return null;
  const depth = (side: Side, b: Bones) => worldTransform(armBones(side).hand, b).position[2];
  const leftLead = overlapping.reduce((sum, b) => sum + depth("left", b) - depth("right", b), 0) / overlapping.length;
  const side: Side = leftLead > LEFT_IN_FRONT_M ? "left" : "right";

  let best: ArmSeparation = { side, forward: 0, backward: 0 };
  let bestDistance = 0;
  /** Keeps `sep` if it is an improvement; true once the arms are clear. */
  const tryOffset = (sep: ArmSeparation): boolean => {
    let distance = Infinity;
    for (const b of poses) {
      const moved = { ...b } as Record<string, Quat>;
      applySeparation(moved, sep);
      distance = Math.min(distance, armDistance(moved));
    }
    if (distance > bestDistance + 1e-4) {
      best = sep;
      bestDistance = distance;
    }
    return distance >= ARM_CLEARANCE_M;
  };
  for (let cm = 1; cm * STEP_M <= MAX_FORWARD_M + 1e-9; cm++) {
    if (tryOffset({ side, forward: cm * STEP_M, backward: 0 })) return best;
  }
  const { forward } = best;
  for (let cm = 1; cm * STEP_M <= MAX_BACKWARD_M + 1e-9; cm++) {
    if (tryOffset({ side, forward, backward: cm * STEP_M })) return best;
  }
  return best.forward > 0 ? best : null;
}
