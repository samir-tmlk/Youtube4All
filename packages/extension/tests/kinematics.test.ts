import { describe, expect, it } from "vitest";
import { FINGERSPELL_ARM_RIGHT } from "@/core/engine/fingerspeller";
import { CANONICAL_TORSO, palmPosition, torsoPenetration, worldTransform } from "@/core/engine/kinematics";
import { resolveTorsoContact, torsoPush } from "@/core/engine/signingSpace";
import { REST_POSE } from "@/core/engine/pose";
import { type Quat, fromAxisAngle, fromEuler, rotateVec } from "@/core/math/quat";
import { FIXTURE_HELLO_CLIP } from "@/core/mock/fixtures";
import { CONVENTIONS } from "@/core/engine/conventions";

describe("canonical kinematics (VRM 1.0 normalized space, facing +Z)", () => {
  it("T-pose puts the right hand on -X and the left hand on +X", () => {
    expect(palmPosition("right", {})[0]).toBeLessThan(-0.6);
    expect(palmPosition("left", {})[0]).toBeGreaterThan(0.6);
  });

  it("rest pose hangs both arms beside (not inside) the torso", () => {
    for (const side of ["left", "right"] as const) {
      const p = palmPosition(side, REST_POSE.bones);
      expect(p[1]).toBeLessThan(0.9);
      expect(Math.abs(p[0])).toBeGreaterThan(CANONICAL_TORSO.halfWidth);
      const settled = { ...REST_POSE.bones } as Record<string, Quat>;
      expect(resolveTorsoContact(settled), "stays where it hangs").toBe(false);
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

  it("resolveTorsoContact pushes a hand that is inside the chest back out", () => {
    // Fold the right arm across the chest so the palm lands inside the torso.
    const bones: Record<string, Quat> = {
      rightUpperArm: fromEuler(0, 0, 1.3),
      rightLowerArm: fromEuler(0, 0, 1.2),
    };
    const before = torsoPenetration(palmPosition("right", bones));
    expect(before).toBeGreaterThan(0);
    expect(resolveTorsoContact(bones)).toBe(true);
    expect(torsoPenetration(palmPosition("right", bones))).toBeLessThan(before * 0.2);
  });

  it("resolveTorsoContact can apply only a share of the push", () => {
    const inside = { rightUpperArm: fromEuler(0, 0, 1.3), rightLowerArm: fromEuler(0, 0, 1.2) };
    const forward = (share: number): number => {
      const bones: Record<string, Quat> = { ...inside };
      resolveTorsoContact(bones, 0.04, share);
      return palmPosition("right", bones)[2];
    };
    expect(forward(0)).toBe(palmPosition("right", inside)[2]);
    expect(forward(0.3)).toBeGreaterThan(forward(0));
    expect(forward(1)).toBeGreaterThan(forward(0.3));
  });

  it("torso push is continuous across the box edges (no pop when a hand slides off the chest)", () => {
    const T = CANONICAL_TORSO;
    let prev = torsoPush([0, 1.2, 0]);
    expect(prev).toBeCloseTo(T.frontZ + 0.04 - 0, 6);
    for (let x = 0.001; x < T.halfWidth + 0.2; x += 0.001) {
      const cur = torsoPush([x, 1.2, 0]);
      expect(Math.abs(cur - prev), `x=${x}`).toBeLessThan(0.006);
      prev = cur;
    }
    expect(prev).toBe(0);
    prev = torsoPush([0, T.maxY - 0.05, 0]);
    for (let y = T.maxY - 0.05; y < T.maxY + 0.2; y += 0.001) {
      const cur = torsoPush([0, y, 0]);
      expect(Math.abs(cur - prev), `y=${y}`).toBeLessThan(0.006);
      prev = cur;
    }
  });

  it("frozen HELLO fixture (Sign DSL v1.1) is native VRM 1.0: rest at the side, salute at the forehead", () => {
    const track = FIXTURE_HELLO_CLIP.bone_tracks;
    const at = (i: number) => ({
      rightUpperArm: [...track.rightUpperArm![i]!.q] as Quat,
      rightLowerArm: [...track.rightLowerArm![i]!.q] as Quat,
      rightHand: [...track.rightHand![i]!.q] as Quat,
    });
    const qc = CONVENTIONS.qc_bounds;
    const rest = palmPosition("right", at(0));
    expect(rest[1]).toBeGreaterThan(qc.rest_palm_y_min);
    expect(rest[1]).toBeLessThan(qc.rest_palm_y_max);
    const salute = palmPosition("right", at(1));
    expect(salute[1]).toBeGreaterThan(1.5);
    expect(salute[2]).toBeGreaterThan(0.1);
  });
});

describe("shared conventions parity (vrm1_canonical.json, also used by Track B QC)", () => {
  it("golden rest_right pose lands on the expected palm position", () => {
    const g = CONVENTIONS.golden_poses.rest_right;
    const p = palmPosition("right", g.rotations);
    for (let i = 0; i < 3; i++) expect(Math.abs(p[i]! - g.expected_right_palm[i]!)).toBeLessThan(g.tolerance_m);
  });

  it("golden hello_salute_right pose is high and in front of the body", () => {
    const g = CONVENTIONS.golden_poses.hello_salute_right;
    const p = palmPosition("right", g.rotations);
    expect(p[1]).toBeGreaterThanOrEqual(g.expected_right_palm_y_range[0]);
    expect(p[1]).toBeLessThanOrEqual(g.expected_right_palm_y_range[1]);
    expect(p[2]).toBeGreaterThanOrEqual(g.expected_right_palm_min_z);
  });

  it("declared per-side axes agree with the engine's FK", () => {
    for (const side of ["left", "right"] as const) {
      const ax = CONVENTIONS.axes[side];
      const upper = side === "right" ? "rightUpperArm" : "leftUpperArm";
      // Lowering the arm by +angle about arm_lower_axis moves the palm down.
      const lowered = palmPosition(side, { [upper]: fromAxisAngle(ax.arm_lower_axis, 0.8) });
      expect(lowered[1]).toBeLessThan(palmPosition(side, {})[1] - 0.3);
      expect(Math.sign(palmPosition(side, {})[0])).toBe(Math.sign(ax.arm_tpose_dir[0]));
    }
  });
});
