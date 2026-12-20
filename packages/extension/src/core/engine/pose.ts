/**
 * Pose representation shared by the clip sampler, fingerspeller, scheduler
 * and renderer. A pose is renderer-agnostic: local bone rotations in VRM 1.0
 * normalized space plus expression weights (ARKit 52 or VRM 1.0 preset names).
 */

import { type Quat, IDENTITY, alignHemisphere, cloneQuat, fromEuler, lerp, mirrorX, slerp } from "../math/quat";
import { mirrorBoneName } from "./bones";

export interface Pose {
  bones: Record<string, Quat>;
  expressions: Record<string, number>;
}

export function emptyPose(): Pose {
  return { bones: {}, expressions: {} };
}

export function clonePose(p: Pose): Pose {
  const bones: Record<string, Quat> = {};
  for (const [k, v] of Object.entries(p.bones)) bones[k] = cloneQuat(v);
  return { bones, expressions: { ...p.expressions } };
}

/**
 * Waiting pose: arms along the body, hands relaxed at the thighs. The arm that a
 * one-handed sign does not use hangs like this too, where it cannot be mistaken
 * for a part of the sign.
 * In VRM 1.0 normalized space the right arm points to -X, so lowering it is a
 * positive rotation about Z (and negative for the left arm).
 */
export const REST_POSE: Readonly<Pose> = Object.freeze({
  bones: {
    rightUpperArm: fromEuler(0.05, -0.05, 1.35),
    rightLowerArm: fromEuler(0.5, 0.35, 0),
    rightHand: fromEuler(0.05, 0, 0.1),
    leftUpperArm: fromEuler(0.05, 0.05, -1.35),
    leftLowerArm: fromEuler(0.5, -0.35, 0),
    leftHand: fromEuler(0.05, 0, -0.1),
  },
  expressions: {},
});

export function restRotation(bone: string): Readonly<Quat> {
  return REST_POSE.bones[bone] ?? IDENTITY;
}

/** Fills in missing bones from the rest pose. */
export function withRestDefaults(p: Pose): Pose {
  const out = clonePose(p);
  for (const [k, v] of Object.entries(REST_POSE.bones)) {
    if (!out.bones[k]) out.bones[k] = cloneQuat(v);
  }
  return out;
}

/** Fixed poses that decide which way bones turn during a blend. */
export interface BlendRoute {
  from: Pose;
  to: Pose;
}

/**
 * Blends two poses: SLERP for every bone present in either pose (a missing
 * bone resolves to its rest rotation) and linear blend for expressions.
 *
 * When `a` or `b` moves during the blend, pass a fixed `route`: every bone then
 * turns the way that is shortest between the route's poses. Without it, a bone
 * about half a turn from its target can switch sides midway and visibly flip.
 */
export function blendPoses(a: Pose, b: Pose, t: number, route?: BlendRoute): Pose {
  const out = emptyPose();
  const names = new Set([...Object.keys(a.bones), ...Object.keys(b.bones)]);
  for (const name of names) {
    const qa = a.bones[name] ?? restRotation(name);
    const qb = b.bones[name] ?? restRotation(name);
    if (route) {
      const from = route.from.bones[name] ?? restRotation(name);
      const to = alignHemisphere(from, route.to.bones[name] ?? restRotation(name));
      out.bones[name] = slerp(alignHemisphere(from, qa), alignHemisphere(to, qb), t, true);
    } else {
      out.bones[name] = slerp(qa, qb, t);
    }
  }
  const exprNames = new Set([...Object.keys(a.expressions), ...Object.keys(b.expressions)]);
  for (const name of exprNames) {
    const v = lerp(a.expressions[name] ?? 0, b.expressions[name] ?? 0, t);
    if (v > 1e-4) out.expressions[name] = v;
  }
  return out;
}

/** Combines expression maps by taking the maximum weight per name. */
export function mergeExpressionsMax(
  target: Record<string, number>,
  source: Readonly<Record<string, number>>,
): Record<string, number> {
  for (const [k, v] of Object.entries(source)) {
    target[k] = Math.max(target[k] ?? 0, v);
  }
  return target;
}

const ARKIT_SIDE_PAIRS: Array<[string, string]> = [["Left", "Right"]];

function mirrorExpressionName(name: string): string {
  for (const [l, r] of ARKIT_SIDE_PAIRS) {
    if (name.endsWith(l)) return name.slice(0, -l.length) + r;
    if (name.endsWith(r)) return name.slice(0, -r.length) + l;
  }
  return name;
}

/** Mirrors a whole pose across the sagittal plane (right hand <-> left hand). */
export function mirrorPose(p: Pose): Pose {
  const out = emptyPose();
  for (const [name, q] of Object.entries(p.bones)) {
    out.bones[mirrorBoneName(name)] = mirrorX(q);
  }
  for (const [name, v] of Object.entries(p.expressions)) {
    out.expressions[mirrorExpressionName(name)] = v;
  }
  return out;
}
