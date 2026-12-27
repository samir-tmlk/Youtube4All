import { describe, expect, it } from "vitest";
import { type Quat, type Vec3, fromAxisAngle, multiply, rotateVec, vAdd, vLength, vSub } from "@/core/math/quat";
import { type ArmState, reach } from "../scripts/contact-points/armSolve";

const S: Vec3 = [-0.18, 1.42, 0];
const UPPER: Vec3 = [-0.26, 0, 0];
const FORE: Vec3 = [-0.24, 0, 0];
/** A hand point off the axis of the forearm, like a thumb tip. */
const POINT: Vec3 = [-0.34, 0.03, 0.05];

function arm(upper: Quat, bend: Quat): { state: ArmState; point: Vec3 } {
  const lower = multiply(upper, bend);
  const elbow = vAdd(S, rotateVec(upper, UPPER));
  return {
    state: { shoulder: S, elbow, wrist: vAdd(elbow, rotateVec(lower, FORE)), parent: [0, 0, 0, 1], upper, lower, hinge: [0, 1, 0] },
    point: vAdd(elbow, rotateVec(lower, POINT)),
  };
}

/** Where the hand point ends up with the solved rotations. */
function place(solved: { upper: Quat; lower: Quat }): Vec3 {
  const elbow = vAdd(S, rotateVec(solved.upper, UPPER));
  return vAdd(elbow, rotateVec(multiply(solved.upper, solved.lower), POINT));
}

describe("reach", () => {
  const { state, point } = arm(fromAxisAngle([0, 0, 1], 0.9), fromAxisAngle([0, 1, 0], 1.7));

  it("puts an off-axis hand point exactly on the target", () => {
    for (const target of [[0, 1.53, 0.13], [-0.06, 1.65, 0.08], [-0.02, 1.3, 0.13], [-0.3, 1.5, 0.3]] as Vec3[]) {
      const solved = reach(state, point, target);
      expect(solved.error).toBeLessThan(1e-6);
      expect(vLength(vSub(place(solved), target))).toBeLessThan(1e-6);
    }
  });

  it("changes nothing when the point is already there", () => {
    const solved = reach(state, point, point);
    solved.upper.forEach((v, i) => expect(Math.abs(v)).toBeCloseTo(Math.abs(state.upper[i]!), 5));
    expect(vLength(vSub(place(solved), point))).toBeLessThan(1e-6);
  });

  it("goes as near as the arm allows to a target out of reach", () => {
    const target: Vec3 = [-0.18, 1.42, 2];
    const solved = reach(state, point, target);
    const placed = vSub(place(solved), S);
    expect(solved.error).toBeGreaterThan(1);
    expect(Math.abs(placed[0]) + Math.abs(placed[1])).toBeLessThan(1e-5);
    expect(placed[2]).toBeGreaterThan(0.55);
  });

  it("solves a straight arm, which has no bend axis of its own", () => {
    const straight = arm([0, 0, 0, 1], [0, 0, 0, 1]);
    expect(reach(straight.state, straight.point, [-0.1, 1.5, 0.25]).error).toBeLessThan(1e-6);
  });
});
