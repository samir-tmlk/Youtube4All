/**
 * Places a point of the hand on a target with the shoulder and the elbow only, in closed form.
 *
 * After McDonald et al. (2002): the wrist keeps its angle to the forearm, so the hand point is
 * rigid with the forearm. The elbow is bent until shoulder and hand point are as far apart as
 * shoulder and target; then the whole arm is turned about the shoulder onto the target. The
 * turn is the shortest one, which keeps the height of the elbow (their angle psi).
 */

import { type Quat, type Vec3, clamp, conjugate, fromAxisAngle, fromUnitVectors, multiply, normalize, rotateVec, vAdd, vCross, vDot, vLength, vNormalize, vScale, vSub } from "@/core/math/quat";
import { MAX_ELBOW_FLEXION } from "@/core/engine/ik";

export interface ArmState {
  shoulder: Vec3;
  elbow: Vec3;
  wrist: Vec3;
  /** World rotations of the upper arm's parent, the upper arm and the forearm. */
  parent: Quat;
  upper: Quat;
  lower: Quat;
  /** Bend axis to use when the arm is straight. */
  hinge: Vec3;
}

/** New local rotations of upper arm and forearm that bring `point` (moving with the hand) to `target`. */
export function reach(arm: ArmState, point: Vec3, target: Vec3): { upper: Quat; lower: Quat; error: number } {
  const { shoulder: S, elbow: E, wrist: W } = arm;
  const back = vSub(S, E);
  const fore = vSub(W, E);
  let axis = vNormalize(vCross(fore, back)); // turning the forearm about it closes the elbow
  if (vLength(axis) < 0.5) axis = vNormalize(rotateVec(arm.upper, arm.hinge));

  const v = vSub(point, E);
  const along = vScale(axis, vDot(v, axis));
  const across = vSub(v, along);
  const side = vCross(axis, across);
  const w = vSub(E, S);
  const distance = vLength(vSub(target, S));
  // |S -> point| as a function of the bend t: k + 2 (a cos t + b sin t)
  const a = vDot(w, across);
  const b = vDot(w, side);
  const k = vDot(w, w) + vDot(v, v) + 2 * vDot(w, along);
  const spread = Math.acos(clamp((distance * distance - k) / (2 * Math.hypot(a, b)), -1, 1));
  const middle = Math.atan2(b, a);
  const interior = Math.atan2(vLength(vCross(back, fore)), vDot(back, fore));
  // The bend may close the elbow up to its limit and open it to straight, never past it.
  const most = Math.max(0, interior - (Math.PI - MAX_ELBOW_FLEXION));
  const least = -(Math.PI - interior);
  const wrap = (t: number) => Math.atan2(Math.sin(t), Math.cos(t));
  const bend = [wrap(middle + spread), wrap(middle - spread)]
    .map((t) => clamp(t, least, most))
    .map((t) => ({ t, off: Math.abs(Math.sqrt(Math.max(0, k + 2 * (a * Math.cos(t) + b * Math.sin(t)))) - distance) }))
    .sort((x, y) => (Math.abs(x.off - y.off) > 1e-6 ? x.off - y.off : Math.abs(x.t) - Math.abs(y.t)))[0]!.t;

  const bent = fromAxisAngle(axis, bend);
  const moved = vAdd(E, rotateVec(bent, v));
  const aim = fromUnitVectors(vSub(moved, S), vSub(target, S));
  const upperWorld = normalize(multiply(aim, arm.upper));
  const lowerWorld = normalize(multiply(aim, multiply(bent, arm.lower)));
  return {
    upper: normalize(multiply(conjugate(arm.parent), upperWorld)),
    lower: normalize(multiply(conjugate(upperWorld), lowerWorld)),
    error: vLength(vSub(vAdd(S, rotateVec(aim, vSub(moved, S))), target)),
  };
}
