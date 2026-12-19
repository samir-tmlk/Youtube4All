import { describe, expect, it } from "vitest";
import { type Pose, blendPoses } from "@/core/engine/pose";
import { type Quat, angleBetween, fromEuler } from "@/core/math/quat";

const twist = (degrees: number): Pose => ({
  bones: { leftHand: fromEuler((degrees * Math.PI) / 180, 0, 0) },
  expressions: {},
});

/** Largest turn (degrees) between frames while the target drifts past half a turn away. */
function largestStep(route?: { from: Pose; to: Pose }): number {
  const from = twist(0);
  let previous: Quat | undefined;
  let largest = 0;
  for (let i = 0; i <= 100; i++) {
    const s = i / 100;
    const q = blendPoses(from, twist(170 + 20 * s), s, route).bones.leftHand!;
    if (previous) largest = Math.max(largest, (angleBetween(previous, q) * 180) / Math.PI);
    previous = q;
  }
  return largest;
}

describe("blendPoses with a moving target", () => {
  it("flips without a route and turns steadily with one", () => {
    expect(largestStep()).toBeGreaterThan(90);
    expect(largestStep({ from: twist(0), to: twist(170) })).toBeLessThan(3);
  });

  it("gives the same result as the shortest arc when nothing moves", () => {
    const [a, b] = [twist(-40), twist(100)];
    const free = blendPoses(a, b, 0.3).bones.leftHand!;
    const routed = blendPoses(a, b, 0.3, { from: a, to: b }).bones.leftHand!;
    expect(angleBetween(free, routed)).toBeLessThan(1e-6);
  });
});
