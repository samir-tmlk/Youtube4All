import { describe, expect, it } from "vitest";
import type { SignClip, SignScore, SpatialLocus } from "@youtube4all/sign-dsl";
import { FINGERSPELL_ARM_RIGHT } from "@/core/engine/fingerspeller";
import { MAX_ELBOW_FLEXION, offsetArm, projectOutOfTorso, solveArmIk } from "@/core/engine/ik";
import { CANONICAL_TORSO, palmPosition, worldTransform } from "@/core/engine/kinematics";
import { constrainPalm } from "@/core/engine/signingSpace";
import { LOCUS_OFFSET, MotionScheduler } from "@/core/engine/motionScheduler";
import { type Quat, type Vec3, angleBetween, fromEuler, vAdd, vLength, vSub } from "@/core/math/quat";
import { FIXTURE_HELLO_CLIP } from "@/core/mock/fixtures";

const SIGNING: Record<string, Quat> = { ...FINGERSPELL_ARM_RIGHT };

function elbowInterior(side: "left" | "right", bones: Record<string, Readonly<Quat>>): number {
  const s = worldTransform(`${side}UpperArm`, bones).position;
  const e = worldTransform(`${side}LowerArm`, bones).position;
  const w = worldTransform(`${side}Hand`, bones).position;
  const u = vSub(s, e);
  const v = vSub(w, e);
  const cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (vLength(u) * vLength(v));
  return Math.acos(Math.max(-1, Math.min(1, cos)));
}

describe("analytical two-bone arm IK", () => {
  it("moves the wrist by a reachable offset exactly and keeps the hand's world orientation", () => {
    for (const off of [[0.12, 0, 0.02], [-0.2, 0.05, 0.05], [0, 0.15, 0.03], [0.05, -0.1, 0.08]] as Vec3[]) {
      const before = worldTransform("rightHand", SIGNING);
      const res = offsetArm("right", SIGNING, off);
      const after = worldTransform("rightHand", { ...SIGNING, ...res.bones });
      expect(res.error).toBeLessThan(1e-3);
      expect(vLength(vSub(after.position, vAdd(before.position, off)))).toBeLessThan(1e-3);
      expect(angleBetween(before.rotation, after.rotation)).toBeLessThan(1e-3);
    }
  });

  it("is a no-op for a zero offset", () => {
    const res = offsetArm("right", SIGNING, [0, 0, 0]);
    for (const [bone, q] of Object.entries(res.bones)) expect(angleBetween(q, SIGNING[bone]!)).toBeLessThan(1e-4);
  });

  it("clamps unreachable targets to the arm's reach along the requested direction", () => {
    const shoulder = worldTransform("rightUpperArm", SIGNING).position;
    const target: Vec3 = vAdd(shoulder, [-2, 0.5, 1]);
    const res = solveArmIk("right", SIGNING, target);
    const wrist = worldTransform("rightHand", { ...SIGNING, ...res.bones }).position;
    expect(vLength(vSub(wrist, shoulder))).toBeLessThan(0.27 + 0.24);
    expect(vLength(vSub(wrist, shoulder))).toBeGreaterThan(0.5);
    expect(res.error).toBeGreaterThan(1);
    for (const q of Object.values(res.bones)) for (const c of q) expect(Number.isFinite(c)).toBe(true);
  });

  it("respects the elbow flexion limit when the target is at the shoulder", () => {
    const shoulder = worldTransform("rightUpperArm", SIGNING).position;
    const res = solveArmIk("right", SIGNING, vAdd(shoulder, [0, 0, 0.01]), { torsoMargin: -1 });
    expect(elbowInterior("right", { ...SIGNING, ...res.bones })).toBeGreaterThan(Math.PI - MAX_ELBOW_FLEXION - 1e-3);
  });

  it("handles the straight-arm singularity (T-pose) by flexing the elbow forward", () => {
    for (const side of ["right", "left"] as const) {
      const shoulder = worldTransform(`${side}UpperArm`, {}).position;
      const dir = side === "right" ? -1 : 1;
      const res = solveArmIk(side, {}, vAdd(shoulder, [dir * 0.3, -0.1, 0.25]));
      const bones = { ...res.bones };
      expect(res.error).toBeLessThan(1e-3);
      const elbow = worldTransform(`${side}LowerArm`, bones).position;
      // The elbow must not be pushed in front of the wrist (no hyperextension backwards).
      expect(elbow[2]).toBeLessThan(worldTransform(`${side}Hand`, bones).position[2]);
    }
  });

  it("projects targets inside the torso out through the chest", () => {
    const p = projectOutOfTorso([0, 1.2, 0], 0.04);
    expect(p[2]).toBeCloseTo(CANONICAL_TORSO.frontZ + 0.04, 6);
    expect(projectOutOfTorso([0, 1.2, 0.4])).toEqual([0, 1.2, 0.4]);
  });

  it("works on the mirrored (left) arm", () => {
    const left: Record<string, Quat> = {
      leftUpperArm: fromEuler(0.452, -0.895, -0.776),
      leftLowerArm: fromEuler(-0.784, -1.841, 0),
    };
    const before = worldTransform("leftHand", left);
    const res = offsetArm("left", left, [0.1, 0.05, 0]);
    const after = worldTransform("leftHand", { ...left, ...res.bones });
    expect(res.error).toBeLessThan(1e-3);
    expect(angleBetween(before.rotation, after.rotation)).toBeLessThan(1e-3);
  });
});

function locusScore(locus: SpatialLocus): SignScore {
  return {
    version: "1.0",
    language: "ASL",
    cue_id: `c-${locus}`,
    cue_start_ms: 1000,
    cue_end_ms: 1600,
    source_text: "hello",
    clauses: [
      {
        non_manual: {
          sentence_type: "statement",
          eyebrows: "neutral",
          head_motion: "neutral",
          negation: false,
          intensity: 0.5,
          mouth_morpheme: "neutral",
        },
        tokens: [{ kind: "sign", sign_id: "HELLO", start_ms: 1000, end_ms: 1600, locus, dominant_hand: "right" }],
      },
    ],
  };
}

/** A held neutral-space sign (fingerspelling arm at chin height) for locus measurements. */
const NEUTRAL_CLIP: SignClip = {
  version: "1.0",
  sign_id: "NEUTRAL",
  language: "ASL",
  fps: 30,
  duration_ms: 600,
  license: "CC0-1.0",
  anchor_hand: "right",
  bone_tracks: Object.fromEntries(
    Object.entries(FINGERSPELL_ARM_RIGHT).map(([bone, q]) => [
      bone,
      [
        { t_ms: 0, q: [...q] },
        { t_ms: 600, q: [...q] },
      ],
    ]),
  ),
};

describe("spatial loci via IK in the scheduler", () => {
  const palmAt = (locus: SpatialLocus, t: number, clip: SignClip = NEUTRAL_CLIP) => {
    const s = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false, bodyLanguage: false });
    s.addScore(locusScore(locus));
    const bones = s.sample(t).bones;
    return { palm: palmPosition("right", bones), hand: worldTransform("rightHand", bones).rotation };
  };

  it("translates the palm by the locus offset while keeping the handshape orientation", () => {
    for (const locus of ["left_near", "right_near", "right_far", "high_center", "addressee"] as const) {
      const base = palmAt("center", 1300);
      const moved = palmAt(locus, 1300);
      // Far loci are drawn in softly, so wide signs stay inside the overlay.
      const target = constrainPalm(vAdd(base.palm, LOCUS_OFFSET[locus]));
      expect(vLength(vSub(moved.palm, target)), locus).toBeLessThan(0.02);
      expect(angleBetween(base.hand, moved.hand), locus).toBeLessThan(0.02);
    }
  });

  it("clamps a cross-body far locus to the arm's reach instead of overshooting", () => {
    const base = palmAt("center", 1300, FIXTURE_HELLO_CLIP);
    const moved = palmAt("left_far", 1300, FIXTURE_HELLO_CLIP);
    const dx = moved.palm[0] - base.palm[0];
    expect(dx).toBeGreaterThan(0.15);
    expect(dx).toBeLessThanOrEqual(LOCUS_OFFSET.left_far[0] + 1e-3);
    expect(angleBetween(base.hand, moved.hand)).toBeLessThan(0.02);
  });
});
