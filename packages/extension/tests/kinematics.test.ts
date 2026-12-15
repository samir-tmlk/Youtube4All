import { describe, expect, it } from "vitest";
import { FINGERSPELL_ARM_RIGHT } from "@/core/engine/fingerspeller";
import { CANONICAL_TORSO, palmPosition, resolveTorsoCollision, torsoPenetration, worldTransform } from "@/core/engine/kinematics";
import { REST_POSE } from "@/core/engine/pose";
import { type Quat, fromEuler, rotateVec } from "@/core/math/quat";
import { FIXTURE_HELLO_CLIP } from "@/core/mock/fixtures";
import { vrm0ToVrm1 } from "@/core/mock/mockClips";

describe("canonical kinematics (VRM 1.0 normalized space, facing +Z)", () => {
  it("T-pose puts the right hand on -X and the left hand on +X", () => {
    expect(palmPosition("right", {})[0]).toBeLessThan(-0.6);
    expect(palmPosition("left", {})[0]).toBeGreaterThan(0.6);
  });

  it("rest pose hangs both arms beside (not inside) the torso", () => {
    for (const side of ["left", "right"] as const) {
      const p = palmPosition(side, REST_POSE.bones);
      expect(p[1]).toBeLessThan(1.0);
      expect(Math.abs(p[0])).toBeGreaterThan(CANONICAL_TORSO.halfWidth);
      expect(torsoPenetration(p)).toBe(0);
    }
  });

  it("fingerspelling pose holds the palm in front of the right shoulder at chin height, palm facing the viewer", () => {
    const p = palmPosition("right", FINGERSPELL_ARM_RIGHT);
    expect(p[0]).toBeCloseTo(-0.2, 1);
    expect(p[1]).toBeCloseTo(1.33, 1);
    expect(p[2]).toBeGreaterThan(0.2);
    const hand = worldTransform("rightHand", FINGERSPELL_ARM_RIGHT).rotation;
    // Palm normal is local -Y; it should face the viewer (+Z).
    expect(rotateVec(hand, [0, -1, 0])[2]).toBeGreaterThan(0.9);
    // Fingers (local -X) point up.
    expect(rotateVec(hand, [-1, 0, 0])[1]).toBeGreaterThan(0.9);
  });

  it("resolveTorsoCollision pushes a hand that is inside the chest back out", () => {
    // Fold the right arm across the chest so the palm lands inside the torso.
    const bones: Record<string, Quat> = {
      rightUpperArm: fromEuler(0, 0, 1.3),
      rightLowerArm: fromEuler(0, 0, 1.2),
    };
    const before = torsoPenetration(palmPosition("right", bones));
    expect(before).toBeGreaterThan(0);
    expect(resolveTorsoCollision("right", bones)).toBe(true);
    expect(torsoPenetration(palmPosition("right", bones))).toBeLessThan(before * 0.2);
  });

  // Tripwire for a known contract issue: the frozen HELLO fixture is authored
  // in VRM 0.x axes. When Track B fixes it, this test fails on purpose so that
  // HELLO_FIXTURE_NEEDS_VRM0_SHIM in src/core/mock/mockClips.ts gets removed.
  it("documents that the HELLO fixture uses legacy VRM 0.x axes (shim required)", () => {
    const track = FIXTURE_HELLO_CLIP.bone_tracks;
    const at = (i: number, conv: (q: readonly number[]) => Quat) => ({
      rightUpperArm: conv(track.rightUpperArm![i]!.q),
      rightLowerArm: conv(track.rightLowerArm![i]!.q),
      rightHand: conv(track.rightHand![i]!.q),
    });
    const literal = (q: readonly number[]) => [...q] as Quat;
    // Literal VRM 1.0 reading: the "rest" keyframe raises the hand above the head (~1.95 m).
    expect(palmPosition("right", at(0, literal))[1]).toBeGreaterThan(1.8);
    // Converted: rest keyframe hangs at the side, salute keyframe reaches the forehead in front.
    expect(palmPosition("right", at(0, vrm0ToVrm1))[1]).toBeLessThan(1.0);
    const salute = palmPosition("right", at(1, vrm0ToVrm1));
    expect(salute[1]).toBeGreaterThan(1.6);
    expect(salute[2]).toBeGreaterThan(0.2);
  });
});
