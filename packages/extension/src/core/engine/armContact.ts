/**
 * Arm-to-arm contact: keeps crossed arms (LOVE) from passing through each
 * other by placing one arm in front of the other.
 *
 * The correction is a single forward offset for the whole sign, found once from
 * a few of its poses. A per-frame push was tried first: it has to turn on while
 * the arms close in on each other, which multiplies their speed and makes them
 * pop. A constant offset adds no speed, and signs without overlap are untouched.
 *
 * Movements between two signs use the same search, with the offset faded in and
 * out (`weights`) so it is gone when either sign is being made.
 *
 * Only forearm-forearm and forearm-hand overlap counts. Hand-to-hand contact is
 * meaningful in ASL (MORE, FRIEND) and is left alone. A hand resting on the
 * other forearm or elbow is meaningful too (FRINGE, COUNTRY, ITCH, POOR): its
 * centre line is only ~4.5 cm from the forearm's, so hand-forearm pairs have
 * their own, closer limits. They are moved only when the hand goes into the
 * arm, and only until it touches it.
 */

import { type Quat, type Vec3, clamp, vAdd, vDot, vLength, vScale, vSub } from "../math/quat";
import { type Side, armBones } from "./bones";
import { offsetArm } from "./ik";
import { palmPosition, worldTransform } from "./kinematics";

type Bones = Readonly<Record<string, Readonly<Quat>>>;
type Segment = readonly [Vec3, Vec3];

/** Work that pauses between short steps. */
export type Steps<T> = Generator<void, T, void>;

export function finish<T>(steps: Steps<T>): T {
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
  }
}

/** Forearm center lines closer than this (m) mean the arms are visibly inside each other. */
export const ARM_OVERLAP_M = 0.055;
/** Forearm center-line distance (m) after the correction: about two forearm radii. */
export const ARM_CLEARANCE_M = 0.075;
/** Hand to forearm center lines closer than this (m): the hand is ~1.5 cm into the arm. */
export const HAND_OVERLAP_M = 0.03;
/** Hand to forearm center-line distance (m) after the correction: the palm just touches. */
export const HAND_CLEARANCE_M = 0.045;
const STEP_M = 0.01;
const MAX_FORWARD_M = 0.2;
/** Only used when the front arm runs out of reach (signs directed at the viewer). */
const MAX_BACKWARD_M = 0.12;
/** In a movement the rear arm may also pass right below the front one. */
const MAX_DROP_M = 0.16;
/** In a sign it may only sit slightly higher, with the front arm moved this far forward. */
const RAISE_M = [0.02, 0.04, 0.06];
const RAISE_FORWARD_M = [0.1, 0.14, 0.18];
const RAISE_BACKWARD_M = [0, 0.05, 0.1];
/** The left arm goes in front only when it already is, by this much (m). */
const LEFT_IN_FRONT_M = 0.03;

export interface ArmSeparation {
  /** The arm that moves toward the viewer. */
  side: Side;
  /** How far it moves (m). */
  forward: number;
  /** How far the other arm moves toward the signer's body (m); usually 0. */
  backward: number;
  /** How far the other arm moves down (m); negative raises it. */
  drop?: number;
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
  let s = denom > 1e-9 * a * e ? clamp((b * f - c * e) / denom, 0, 1) : 0;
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

/** Closest the forearms get, and closest a hand gets to the other forearm (m). Hand-to-hand is ignored. */
export function armDistances(bones: Bones): { arms: number; hand: number } {
  const r = armSegments("right", bones);
  const l = armSegments("left", bones);
  return {
    arms: segmentDistance(r.forearm, l.forearm),
    hand: Math.min(segmentDistance(r.forearm, l.hand), segmentDistance(r.hand, l.forearm)),
  };
}

/** How far (m) the arms are from overlapping: negative when one is inside the other. */
export function armOverlap(bones: Bones): number {
  const { arms, hand } = armDistances(bones);
  return Math.min(arms - ARM_OVERLAP_M, hand - HAND_OVERLAP_M);
}

/** How far (m) the arms are past the clearance a correction aims for: >= 0 once clear. */
function armMargin(bones: Bones): number {
  const { arms, hand } = armDistances(bones);
  return Math.min(arms - ARM_CLEARANCE_M, hand - HAND_CLEARANCE_M);
}

export function applySeparation(bones: Record<string, Quat>, sep: ArmSeparation, weight = 1): void {
  if (weight <= 0) return;
  Object.assign(bones, offsetArm(sep.side, bones, [0, 0, sep.forward * weight]).bones);
  const drop = sep.drop ?? 0;
  if (sep.backward > 0 || drop !== 0) {
    const other = sep.side === "right" ? "left" : "right";
    Object.assign(bones, offsetArm(other, bones, [0, -drop * weight, -sep.backward * weight]).bones);
  }
}

/**
 * The offset that keeps the arms apart in every given pose of a sign, or null
 * when they never overlap. The right (usually dominant) arm goes in front
 * unless the left one already is. `settle` applies the corrections that follow
 * the separation at playback, so the result is measured as it will be seen. Pass `weights` (the share of the offset applied
 * to each pose) for a movement between signs; one arm may then also pass right
 * below the other, which would change the look of a sign but not of a movement.
 */
export function findSeparation(
  poses: readonly Bones[],
  settle?: (bones: Record<string, Quat>) => void,
  weights?: readonly number[],
): ArmSeparation | null {
  return finish(separationSearch(poses, settle, weights));
}

/** `findSeparation` in short steps, so it can be spread over several frames. */
export function* separationSearch(
  poses: readonly Bones[],
  settle: (bones: Record<string, Quat>) => void = () => undefined,
  weights?: readonly number[],
): Steps<ArmSeparation | null> {
  const settled = (b: Bones, sep?: ArmSeparation, weight?: number) => {
    const moved = { ...b } as Record<string, Quat>;
    if (sep) applySeparation(moved, sep, weight);
    settle(moved);
    return moved;
  };
  const start = poses.map((b) => settled(b));
  const overlapping = start.filter((b) => armOverlap(b) < 0);
  if (overlapping.length === 0) return null;
  const depth = (side: Side, b: Bones) => worldTransform(armBones(side).hand, b).position[2];
  const leftLead = overlapping.reduce((sum, b) => sum + depth("left", b) - depth("right", b), 0) / overlapping.length;
  const side: Side = leftLead > LEFT_IN_FRONT_M ? "left" : "right";

  let best: ArmSeparation = { side, forward: 0, backward: 0 };
  const startMargin = Math.min(...start.map(armMargin));
  let bestMargin = startMargin;
  /** Keeps `sep` if it is an improvement; true once the arms are clear. */
  const tryOffset = (sep: ArmSeparation): boolean => {
    let margin = Infinity;
    for (let i = 0; i < poses.length && margin > bestMargin; i++) {
      margin = Math.min(margin, armMargin(settled(poses[i]!, sep, weights?.[i])));
    }
    if (margin > bestMargin + 1e-4) {
      best = sep;
      bestMargin = margin;
    }
    return margin >= 0;
  };
  for (let cm = 1; cm * STEP_M <= MAX_FORWARD_M + 1e-9; cm++) {
    if (tryOffset({ side, forward: cm * STEP_M, backward: 0 })) return best;
    yield;
  }
  const { forward } = best;
  for (let cm = 1; cm * STEP_M <= MAX_BACKWARD_M + 1e-9; cm++) {
    if (tryOffset({ side, forward, backward: cm * STEP_M })) return best;
    yield;
  }
  if (weights) {
    for (const lead of [0, forward]) {
      for (let cm = 1; cm * STEP_M <= MAX_DROP_M + 1e-9; cm++) {
        if (tryOffset({ side, forward: lead, backward: 0, drop: cm * STEP_M })) return best;
        yield;
      }
    }
  } else {
    for (const back of RAISE_BACKWARD_M) {
      for (const lead of RAISE_FORWARD_M) {
        for (const raise of RAISE_M) {
          if (tryOffset({ side, forward: lead, backward: back, drop: -raise })) return best;
          yield;
        }
      }
    }
  }
  return bestMargin > startMargin ? best : null;
}
