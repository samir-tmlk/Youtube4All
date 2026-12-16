/**
 * ASL signing space: the volume in front of the signer where the hands
 * operate (roughly waist to just above the head, shoulder width plus a
 * forearm on each side). Shared by:
 *  - the engine, which softly constrains palms into it so clips authored too
 *    wide (stiff sideways arms) stay readable and inside the frame;
 *  - the renderer, which frames the camera so the whole box is always visible
 *    whatever the overlay's aspect ratio.
 *
 * Units are meters in VRM 1.0 normalized space for the canonical skeleton
 * (eye height ~1.62 m); renderers scale by the avatar's actual eye height.
 */

import { type Quat, type Vec3 } from "../math/quat";
import { type Side } from "./bones";
import { offsetArm } from "./ik";
import { palmPosition } from "./kinematics";

export const CANONICAL_EYE_HEIGHT = 1.62;

/** Soft limits for the palm center (knee = where compression starts). */
export const PALM_LIMITS = {
  lateralKnee: 0.46,
  lateralMax: 0.58,
  highKnee: 1.78,
  highMax: 1.88,
  /** Forward (+Z) reach added per meter of lateral compression. */
  forwardPerLateral: 0.5,
} as const;

/** Visible box the camera must always contain (palm limits + hand size). */
export const FRAMING_BOX = {
  halfWidth: PALM_LIMITS.lateralMax + 0.1,
  minY: 0.76,
  maxY: PALM_LIMITS.highMax + 0.1,
  /** Depth of the signing plane in front of the avatar (camera aim point). */
  planeZ: 0.25,
  /**
   * Nearest depth hands reach (forward loci + envelope push). The box is fitted
   * at this depth: closer hands look bigger in perspective, so fitting the
   * mid plane alone would let fingertips touch the edges.
   */
  nearZ: 0.5,
} as const;

/**
 * Smooth saturation: identity below `knee`, then approaches `max`
 * asymptotically with a continuous first derivative (no velocity kinks).
 */
export function softLimit(v: number, knee: number, max: number): number {
  if (v <= knee) return v;
  const range = max - knee;
  return knee + range * Math.tanh((v - knee) / range);
}

/** Where a palm at `p` should be after applying the signing-space envelope. */
export function constrainPalm(p: Readonly<Vec3>): Vec3 {
  const L = PALM_LIMITS;
  const ax = Math.abs(p[0]);
  const x = Math.sign(p[0]) * softLimit(ax, L.lateralKnee, L.lateralMax);
  const y = softLimit(p[1], L.highKnee, L.highMax);
  const z = p[2] + (ax - Math.abs(x)) * L.forwardPerLateral;
  return [x, y, z];
}

/**
 * Pulls both palms into the signing space with two-bone IK (hand world
 * orientation preserved). Mutates `bones`; returns true if anything moved.
 */
export function constrainToSigningSpace(bones: Record<string, Quat>): boolean {
  let changed = false;
  for (const side of ["right", "left"] as Side[]) {
    const p = palmPosition(side, bones);
    const target = constrainPalm(p);
    const delta: Vec3 = [target[0] - p[0], target[1] - p[1], target[2] - p[2]];
    if (Math.abs(delta[0]) + Math.abs(delta[1]) + Math.abs(delta[2]) < 1e-5) continue;
    Object.assign(bones, offsetArm(side, bones, delta).bones);
    changed = true;
  }
  return changed;
}

export interface CameraFrame {
  position: Vec3;
  target: Vec3;
}

/**
 * Closed-form camera placement for a perspective camera (vertical FOV in
 * degrees) so the framing box, scaled to the avatar, fits the viewport for
 * the given aspect ratio (width / height), with a small margin.
 */
export function fitSigningSpace(fovDeg: number, aspect: number, eyeHeight = CANONICAL_EYE_HEIGHT, margin = 1.04): CameraFrame {
  const s = eyeHeight / CANONICAL_EYE_HEIGHT;
  const halfW = FRAMING_BOX.halfWidth * s * margin;
  const halfH = ((FRAMING_BOX.maxY - FRAMING_BOX.minY) / 2) * s * margin;
  const cy = ((FRAMING_BOX.maxY + FRAMING_BOX.minY) / 2) * s;
  const planeZ = FRAMING_BOX.planeZ * s;
  const nearZ = FRAMING_BOX.nearZ * s;
  const t = Math.tan(((fovDeg * Math.PI) / 180) / 2);
  const a = Math.max(0.05, aspect);
  const distance = Math.max(halfH / t, halfW / (t * a));
  return { position: [0, cy, nearZ + distance], target: [0, cy, planeZ] };
}
