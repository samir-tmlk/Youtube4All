import type { SignClip } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import { type Side, fingerBone } from "@/core/engine/bones";
import { HANDSHAPES, RELAXED_HAND, handshapeToBones } from "@/core/engine/handshapes";
import { repairThumbs } from "@/core/engine/thumbRepair";
import { type Quat, angleBetween, mirrorX, multiply } from "@/core/math/quat";

/**
 * What the motion pipeline (`_solve_hand_fingers`, commit 961d21a) returns for hands
 * posed with known handshapes: thumb metacarpal, proximal and distal rotations.
 */
const PIPELINE: [shape: string, side: Side, thumb: Quat[]][] = [
  ["B", "right", [[0.3861, 0.3686, 0.1719, 0.828], [0.0, 0.1648, 0.0, 0.9863], [0.0, 0.1873, 0.0, 0.9823]]],
  ["S", "right", [[0.3861, 0.3686, 0.1719, 0.828], [0.0, 0.0827, 0.0, 0.9966], [0.0, 0.0941, 0.0, 0.9956]]],
  ["C", "right", [[0.2872, 0.2479, 0.0772, 0.922], [0.0, 0.0827, 0.0, 0.9966], [0.0, 0.0941, 0.0, 0.9956]]],
  ["relaxed", "right", [[0.2599, 0.2565, 0.0718, 0.9282], [0.0, 0.0414, 0.0, 0.9991], [0.0, 0.0471, 0.0, 0.9989]]],
  ["S", "left", [[0.3861, -0.3686, -0.1719, 0.828], [0.0, -0.0827, 0.0, 0.9966], [0.0, -0.0941, 0.0, 0.9956]]],
];

const bones = (side: Side) => ([0, 1, 2] as const).map((j) => fingerBone(side, "Thumb", j));

function clip(side: Side, thumb: readonly Quat[]): SignClip {
  return { sign_id: "X", bone_tracks: Object.fromEntries(bones(side).map((b, j) => [b, [{ t_ms: 0, q: thumb[j]! }]])) } as unknown as SignClip;
}

/** Orientation of the last thumb bone relative to the hand. */
const tip = (thumb: readonly Quat[]) => multiply(multiply(thumb[0]!, thumb[1]!), thumb[2]!);

describe("repairThumbs", () => {
  it("recovers known handshapes from the pipeline's inverted thumbs", () => {
    for (const [name, side, broken] of PIPELINE) {
      const right = handshapeToBones(name === "relaxed" ? RELAXED_HAND : HANDSHAPES[name]!);
      const truth = tip(bones("right").map((b) => right[b]!).map((q) => (side === "right" ? q : mirrorX(q))));
      const fixed = repairThumbs(clip(side, broken));
      const error = (q: Quat) => (angleBetween(q, truth) * 180) / Math.PI;
      expect(error(tip(broken)), `${name} ${side} before`).toBeGreaterThan(40);
      expect(error(tip(bones(side).map((b) => fixed.bone_tracks[b]![0]!.q as Quat))), `${name} ${side} after`).toBeLessThan(12);
    }
  });

  it("leaves sound thumbs and clips without thumbs untouched", () => {
    const right = handshapeToBones(HANDSHAPES.S!);
    const sound = clip("right", bones("right").map((b) => right[b]!));
    expect(repairThumbs(sound)).toBe(sound);
    const none = { sign_id: "X", bone_tracks: {} } as unknown as SignClip;
    expect(repairThumbs(none)).toBe(none);
  });
});
