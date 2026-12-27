/**
 * How the hand is held for each group of letters. The solver finds the arm
 * that holds it there with the least strain on the wrist.
 */

import { worldTransform, palmPosition } from "../../src/core/engine/kinematics";
import { resolveTorsoContact } from "../../src/core/engine/signingSpace";
import { type Quat, type Vec3, conjugate, fromEuler, multiply, rotateVec, vCross, vDot, vLength, vNormalize, vScale, vSub } from "../../src/core/math/quat";
import { descend } from "./solve";

interface ArmGoal {
  /** Where the fingers would point if straight, and which way the palm faces (+Z: the viewer, +X: the signer's left). */
  fingers: Vec3;
  palm: Vec3;
  /** Palm center (m). */
  at: Vec3;
  /** Highest the elbow may go (m). */
  elbow?: number;
}

export const ARMS: Readonly<Record<string, ArmGoal>> = {
  /** Most letters: palm to the viewer. */
  front: { fingers: [0, 1, 0.04], palm: [0.12, 0, 1], at: [-0.22, 1.37, 0.21] },
  /** C, O: turned so that the opening shows. */
  open: { fingers: [0, 1, 0.04], palm: [0.8, 0, 0.6], at: [-0.22, 1.37, 0.21] },
  /** G, H: fingers sideways and a little forward, palm in. */
  side: { fingers: [0.87, 0.08, 0.48], palm: [0.48, 0, -0.87], at: [-0.24, 1.33, 0.23] },
  /** P: index finger sideways, palm down. */
  over: { fingers: [0.72, -0.12, 0.68], palm: [0, -1, -0.1], at: [-0.24, 1.35, 0.23] },
  /** Q: finger and thumb down, palm in. */
  down: { fingers: [0.35, -0.72, 0.6], palm: [0.4, -0.6, -0.7], at: [-0.23, 1.28, 0.27], elbow: 1.27 },
  /** 1 to 5: palm to the signer. */
  back: { fingers: [0, 1, 0.04], palm: [0.3, 0, -0.95], at: [-0.22, 1.37, 0.21] },
  /** J: the little finger goes down, hooks to the signer's left and up as the palm turns in. */
  j1: { fingers: [-0.05, 0.3, 0.95], palm: [0.1, -0.95, 0.3], at: [-0.23, 1.31, 0.23] },
  j2: { fingers: [0.65, 0.1, 0.75], palm: [0.6, -0.3, -0.6], at: [-0.19, 1.29, 0.23] },
  j3: { fingers: [0.4, 0.9, 0.15], palm: [0.4, -0.1, -0.9], at: [-0.17, 1.35, 0.21] },
  /** Z: its four corners, as the signer would write it. */
  z0: { fingers: [0.1, 0.94, 0.33], palm: [0.1, -0.33, 0.94], at: [-0.18, 1.39, 0.22] },
  z1: { fingers: [-0.1, 0.94, 0.33], palm: [0.1, -0.33, 0.94], at: [-0.26, 1.39, 0.22] },
  z2: { fingers: [0.1, 0.9, 0.43], palm: [0.1, -0.43, 0.9], at: [-0.18, 1.32, 0.22] },
  z3: { fingers: [-0.1, 0.9, 0.43], palm: [0.1, -0.43, 0.9], at: [-0.26, 1.32, 0.22] },
};

const DEG = 180 / Math.PI;
const q = (v: readonly number[]) => fromEuler(v[0]! / DEG, v[1]! / DEG, v[2]! / DEG);

/** Turns the resting hand (fingers -X, palm -Y, thumb side +Z) to face as asked. */
export function handRotation({ fingers, palm }: ArmGoal): Quat {
  const x = vScale(vNormalize(fingers), -1);
  const y = vNormalize(vSub(vScale(palm, -1), vScale(x, vDot(x, vScale(palm, -1)))));
  const z = vCross(x, y);
  const trace = x[0] + y[1] + z[2];
  const candidates: Quat[] = [
    [y[2] - z[1], z[0] - x[2], x[1] - y[0], 1 + trace],
    [1 + x[0] - y[1] - z[2], x[1] + y[0], z[0] + x[2], y[2] - z[1]],
    [x[1] + y[0], 1 - x[0] + y[1] - z[2], y[2] + z[1], z[0] - x[2]],
    [z[0] + x[2], y[2] + z[1], 1 - x[0] - y[1] + z[2], x[1] - y[0]],
  ];
  const best = candidates.reduce((a, b) => (Math.hypot(...b) > Math.hypot(...a) ? b : a));
  const n = Math.hypot(...best);
  return best.map((v) => v / n) as Quat;
}

/** Splits the hand's rotation into the forearm's turn (0: thumb on top of a bent elbow) and the wrist's bend. */
export function strain(hand: Quat): { turn: number; bend: number } {
  const turn = 2 * Math.atan2(hand[0], hand[3]);
  return { turn: Math.atan2(Math.sin(turn), Math.cos(turn)) * DEG, bend: Math.acos(Math.min(1, -rotateVec(hand, [-1, 0, 0])[0])) * DEG };
}

function euler(r: Quat): [number, number, number] {
  const [x, y, z] = [rotateVec(r, [1, 0, 0]), rotateVec(r, [0, 1, 0]), rotateVec(r, [0, 0, 1])];
  return [Math.atan2(-z[1], z[2]) * DEG, Math.asin(Math.max(-1, Math.min(1, z[0]))) * DEG, Math.atan2(-y[0], x[0]) * DEG];
}

function clear(bones: Record<string, Quat>): Record<string, Quat> {
  const out = { ...bones };
  resolveTorsoContact(out);
  return out;
}

/** `near`: an arm pose to stay close to, so that the elbow stays quiet between letters. */
export function solveArm(goal: ArmGoal, near?: readonly number[]) {
  const target = handRotation(goal);
  const pose = (x: readonly number[]) => {
    const bones: Record<string, Quat> = { rightUpperArm: q(x.slice(0, 3)), rightLowerArm: q([-44.9, x[3]!, 0]) };
    bones.rightHand = multiply(conjugate(worldTransform("rightLowerArm", bones).rotation), target);
    return bones;
  };
  const over = (v: number, max: number) => Math.max(0, Math.abs(v) - max);
  const start = near ?? [25.9, 51.3, 44.5, 105.5];
  const ease = near ? 20 : 60;
  const x = descend([...start], (x) => {
    const bones = pose(x);
    const { turn, bend } = strain(bones.rightHand!);
    const elbow = worldTransform("rightLowerArm", bones).position;
    return [
      ...vSub(palmPosition("right", bones), goal.at).map((v) => v * 500),
      bend / 12,
      over(turn, 60) / 4,
      over(x[3]! - 80, 50) / 3,
      // Clear of the body, or the engine would push the hand away from the face.
      ...vSub(palmPosition("right", clear(bones)), palmPosition("right", bones)).map((v) => v * 400),
      // The elbow hangs: not above the chest, not behind the back.
      Math.max(0, elbow[1] - (goal.elbow ?? 1.16)) * 60,
      Math.max(0, 0.02 - elbow[2]) * 60,
      ...x.map((v, i) => (v - start[i]!) / ease),
    ];
  }).x;
  const bones = pose(x);
  return {
    x,
    angles: { upperArm: x.slice(0, 3), lowerArm: [-44.9, x[3]!, 0], hand: euler(bones.rightHand!) },
    wrist: strain(bones.rightHand!),
    off: 1000 * vLength(vSub(palmPosition("right", bones), goal.at)),
  };
}
