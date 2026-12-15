import { describe, expect, it } from "vitest";
import type { QuaternionKeyframe } from "@youtube4all/sign-dsl";
import { sampleClip, sampleQuatTrack, sampleScalarTrack } from "@/core/engine/clipSampler";
import { angleBetween, fromEuler, normalize } from "@/core/math/quat";
import { FIXTURE_HELLO_CLIP } from "@/core/mock/fixtures";

const track: QuaternionKeyframe[] = [
  { t_ms: 0, q: fromEuler(0, 0, 0) },
  { t_ms: 100, q: fromEuler(0, 0, 0.6) },
  { t_ms: 200, q: fromEuler(0, 0, 1.0) },
  { t_ms: 400, q: fromEuler(0, 0, 0.2) },
];

describe("clip sampler", () => {
  for (const mode of ["slerp", "hermite"] as const) {
    it(`${mode}: reproduces keyframes exactly and clamps outside the range`, () => {
      for (const k of track) expect(angleBetween(sampleQuatTrack(track, k.t_ms, mode), k.q)).toBeLessThan(1e-6);
      expect(angleBetween(sampleQuatTrack(track, -50, mode), track[0]!.q)).toBeLessThan(1e-6);
      expect(angleBetween(sampleQuatTrack(track, 999, mode), track[3]!.q)).toBeLessThan(1e-6);
    });

    it(`${mode}: is continuous (no jumps between 1 ms samples)`, () => {
      let prev = sampleQuatTrack(track, 0, mode);
      for (let t = 1; t <= 400; t++) {
        const q = sampleQuatTrack(track, t, mode);
        expect(Math.hypot(...q)).toBeCloseTo(1, 9);
        expect(angleBetween(prev, q)).toBeLessThan(0.02);
        prev = q;
      }
    });
  }

  it("hermite differs from slerp between keys (curved, C1 path)", () => {
    const a = sampleQuatTrack(track, 150, "slerp");
    const b = sampleQuatTrack(track, 150, "hermite");
    expect(angleBetween(a, b)).toBeGreaterThan(1e-3);
  });

  it("samples scalar tracks within [0, 1]", () => {
    const s = [
      { t_ms: 0, v: 0 },
      { t_ms: 100, v: 1 },
      { t_ms: 200, v: 0 },
    ];
    for (let t = 0; t <= 200; t += 5) {
      const v = sampleScalarTrack(s, t, "hermite");
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    expect(sampleScalarTrack(s, 50, "slerp")).toBeCloseTo(0.5);
  });

  it("samples the frozen HELLO fixture into bones + ARKit expressions", () => {
    const pose = sampleClip(FIXTURE_HELLO_CLIP, 250);
    expect(Object.keys(pose.bones).sort()).toEqual(["rightHand", "rightLowerArm", "rightUpperArm"]);
    expect(angleBetween(pose.bones.rightUpperArm!, normalize(FIXTURE_HELLO_CLIP.bone_tracks.rightUpperArm![1]!.q))).toBeLessThan(1e-6);
    expect(pose.expressions.browInnerUp).toBeCloseTo(0.45);
    expect(pose.expressions.mouthSmileLeft).toBeCloseTo(0.5);
  });
});
