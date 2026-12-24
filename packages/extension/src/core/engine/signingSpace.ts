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

import { type Quat, type Vec3, vAdd, vScale, vSub } from "../math/quat";
import { type Side, armBones } from "./bones";
import { handParts } from "./handGeometry";
import { offsetArm } from "./ik";
import { CANONICAL_TORSO, palmPosition, worldTransform } from "./kinematics";

export const CANONICAL_EYE_HEIGHT = 1.62;

/**
 * Soft limits for the palm center (knee = where compression starts).
 *
 * The width sets how large the signer appears in the overlay. Measured on the
 * 291-sign pack: 99% of centered signs keep their fingertips within 0.45 m, so
 * only signs placed far to one side are drawn in, and they still read as such.
 */
export const PALM_LIMITS = {
  /** Well outside the hands at rest, so resting arms are never moved. */
  lateralKnee: 0.35,
  lateralMax: 0.41,
  highKnee: 1.78,
  highMax: 1.88,
  /** Forward (+Z) reach added per meter of lateral compression. */
  forwardPerLateral: 0.5,
} as const;

/** Visible box the camera must always contain (palm limits + hand size). */
export const FRAMING_BOX = {
  halfWidth: PALM_LIMITS.lateralMax + 0.13,
  /** Just below the waist: keeps resting fingertips in view without showing the legs. */
  minY: 0.81,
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

/** 0 below `a`, 1 above `b`, C1 smooth in between. */
function smoothstep(a: number, b: number, v: number): number {
  const x = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return x * x * (3 - 2 * x);
}

/**
 * Forward (+Z) push that moves a palm in front of the torso box (plus
 * `margin`). Full strength inside the box's footprint, fading to zero over
 * `feather` meters outside its sides, top, bottom and back, so the push is a
 * continuous function of the palm position: no pops when a hand slides
 * across the chest edge (hard box tests made mocap contact signs jump).
 */
export function torsoPush(p: Readonly<Vec3>, margin = 0.04, feather = 0.1, torso = CANONICAL_TORSO): number {
  const depth = torso.frontZ + margin - p[2];
  if (depth <= 0) return 0;
  const wx = 1 - smoothstep(torso.halfWidth, torso.halfWidth + feather, Math.abs(p[0]));
  const wy = smoothstep(torso.minY - feather, torso.minY, p[1]) * (1 - smoothstep(torso.maxY, torso.maxY + feather, p[1]));
  const wz = smoothstep(torso.backZ - feather, torso.backZ, p[2]);
  return depth * wx * wy * wz;
}

/** Half width (m) of the flat front of the chest, and where its side has curved back by `SIDE_DROP_M`. */
const FLAT_HALF_WIDTH_M = 0.08;
const SIDE_HALF_WIDTH_M = 0.19;
const SIDE_DROP_M = 0.13;
/** Heights (m) between which the wide hips turn into the curved chest. */
const CURVE_FROM_Y = 1.0;
const CURVE_FULL_Y = 1.15;
/** From here (m) the chest slopes back to the neck, by `SLOPE_DROP_M` at the second height. */
const SLOPE_FROM_Y = 1.31;
const SLOPE_TO_Y = 1.44;
const SLOPE_DROP_M = 0.058;

/**
 * How much further back (m) the body is than at the middle of the chest. Measured on the realistic
 * avatar's shirt, which curves away by 2, 4, 6.5 and 12 cm at 11, 13, 15 and 17 cm from the
 * middle, and by 1.5, 3.5 and 6 cm at 1.35, 1.40 and 1.44 m of height; the curve here stays a
 * little in front of it. The hips are as wide as the box.
 */
export function chestCurve([x, y]: Readonly<Vec3>): number {
  const t = Math.max(0, (Math.abs(x) - FLAT_HALF_WIDTH_M) / (SIDE_HALF_WIDTH_M - FLAT_HALF_WIDTH_M));
  const up = Math.max(0, y - SLOPE_FROM_Y) / (SLOPE_TO_Y - SLOPE_FROM_Y);
  return SIDE_DROP_M * t * t * smoothstep(CURVE_FROM_Y, CURVE_FULL_Y, y) + SLOPE_DROP_M * up * up;
}

/**
 * Distance (m) to keep in front of the chest: the skeleton used here has its shoulders 3 cm further
 * forward than the realistic avatar, whose hand is therefore that much nearer to its chest.
 */
const HAND_ON_CHEST_M = 0.055;

/** A hand is wide and the chin is above the slope: it follows the curve of the chest only in part. */
const HAND_FOLLOWS = 0.3;

/** Extra room for a hand on the chest, none at the hips. */
function handMargin(p: Readonly<Vec3>, margin: number): number {
  return margin + Math.max(0, HAND_ON_CHEST_M - margin) * smoothstep(CURVE_FROM_Y, CURVE_FULL_Y, p[1]) - HAND_FOLLOWS * chestCurve(p);
}

/** Finger joints come closer to the chest than the palm center does. */
const FINGER_MARGIN_M = 0.025;
/** Forearm points kept out of the torso, as a fraction of the way from elbow to wrist. */
const FOREARM_POINTS = [0.5, 0.75, 1];
/** 1 for an arm that hangs beside the body: there it may be close to the torso. Fades out as the hand comes up or in. */
export function hanging(palm: Readonly<Vec3>): number {
  return (1 - smoothstep(0.88, 1.02, palm[1])) * smoothstep(0.12, 0.2, Math.abs(palm[0]));
}

/** The elbow moves less than the wrist, so a forearm correction needs a second look. */
const TORSO_PASSES = 2;

/**
 * Keeps both hands (palm and fingers) and forearms out of the torso by moving
 * them forward with the two-bone IK (hand orientation preserved). Continuous in
 * the input pose. `share` applies only part of the correction. Mutates `bones`; returns true if anything moved.
 */
export function resolveTorsoContact(bones: Record<string, Quat>, margin = 0.04, share = 1): boolean {
  let changed = false;
  for (const side of ["right", "left"] as Side[]) {
    const strength = share * (1 - hanging(palmPosition(side, bones)));
    if (strength <= 0) continue;
    for (let pass = 0; pass < TORSO_PASSES; pass++) {
      const palm = palmPosition(side, bones);
      let push = torsoPush(palm, handMargin(palm, margin));
      for (const { line } of handParts(side, bones)) push = Math.max(push, torsoPush(line[1], handMargin(line[1], Math.min(margin, FINGER_MARGIN_M))));
      const arm = armBones(side);
      const elbow = worldTransform(arm.lowerArm, bones).position;
      const wrist = worldTransform(arm.hand, bones).position;
      for (const f of FOREARM_POINTS) {
        const p = vAdd(elbow, vScale(vSub(wrist, elbow), f));
        // The forearm passes beside the chest when a hand touches the chest or the ear: a flat box
        // would push it, and the hand with it, away from a body that is not there.
        push = Math.max(push, torsoPush(p, margin - chestCurve(p)) / f);
      }
      push *= strength;
      if (push < 1e-5) break;
      Object.assign(bones, offsetArm(side, bones, [0, 0, push]).bones);
      changed = true;
    }
  }
  return changed;
}

export interface InsetRect {
  /** CSS px from the canvas' left edge. */
  x: number;
  /** CSS px from the canvas' top edge. */
  y: number;
  size: number;
}

/** Smallest canvas side (CSS px) that still gets a face close-up. */
export const FACE_INSET_MIN_CANVAS = 180;

/**
 * Square face close-up in the canvas' top-right corner (the signer's left,
 * non-dominant side, above shoulder height: the least used part of the
 * signing space), or null when the canvas is too small.
 */
export function faceInsetRect(width: number, height: number): InsetRect | null {
  const side = Math.min(width, height);
  if (side < FACE_INSET_MIN_CANVAS) return null;
  const size = Math.round(Math.min(150, Math.max(56, side * 0.24)));
  const pad = Math.max(4, Math.round(side * 0.02));
  return { x: width - size - pad, y: pad, size };
}

/**
 * Face camera: frames ~0.28 m around the face (a point `faceUp` above the head
 * joint), from straight ahead.
 */
export function faceCameraFrame(head: Readonly<Vec3>, eyeHeight = CANONICAL_EYE_HEIGHT, fovDeg = 22): CameraFrame {
  const s = eyeHeight / CANONICAL_EYE_HEIGHT;
  const face: Vec3 = [head[0], head[1] + 0.1 * s, head[2] + 0.04 * s];
  const distance = (0.14 * s) / Math.tan(((fovDeg * Math.PI) / 180) / 2);
  return { position: [face[0], face[1], face[2] + distance], target: face };
}
