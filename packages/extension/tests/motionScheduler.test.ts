import { describe, expect, it } from "vitest";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { palmPosition, torsoPenetration } from "@/core/engine/kinematics";
import { MotionScheduler, REST_WITH_HANDS } from "@/core/engine/motionScheduler";
import { angleBetween } from "@/core/math/quat";
import { FIXTURE_SCORE } from "@/core/mock/fixtures";
import { getMockClip } from "@/core/mock/mockClips";

const mockClips = { getClip: (id: string) => getMockClip(id) };
const noClips = { getClip: (): SignClip | undefined => undefined };

const FINGER = /(Thumb|Index|Middle|Ring|Little)/;

function maxJointJump(
  s: MotionScheduler,
  from: number,
  to: number,
  step = 1000 / 60,
  filter: (bone: string) => boolean = () => true,
): number {
  let prev = s.sample(from);
  let worst = 0;
  for (let t = from + step; t <= to; t += step) {
    const cur = s.sample(t);
    for (const [bone, q] of Object.entries(cur.bones)) {
      if (!filter(bone)) continue;
      const p = prev.bones[bone] ?? REST_WITH_HANDS.bones[bone];
      if (p) worst = Math.max(worst, angleBetween(p, q));
    }
    prev = cur;
  }
  return worst;
}

describe("MotionScheduler", () => {
  it("compiles the golden SignScore into clip + fingerspell segments", () => {
    const s = new MotionScheduler({ clips: mockClips });
    s.addScore(FIXTURE_SCORE);
    expect(s.getSegments().map((x) => [x.kind, x.label])).toEqual([
      ["clip", "HELLO"],
      ["clip", "YOU"],
      ["clip", "WANT"],
      ["fingerspell", "#YOUTUBE"],
    ]);
  });

  it("falls back to fingerspelling the gloss when a clip is unavailable", () => {
    const s = new MotionScheduler({ clips: noClips });
    s.addScore(FIXTURE_SCORE);
    const hello = s.getSegments()[0]!;
    expect(hello.kind).toBe("fingerspell");
    expect(hello.fallback).toBe(true);
    expect(hello.text).toBe("HELLO");
  });

  it("rests before the score, signs during it and returns to rest afterwards", () => {
    const s = new MotionScheduler({ clips: mockClips, breathing: false });
    s.addScore(FIXTURE_SCORE);
    const rest = REST_WITH_HANDS.bones.rightUpperArm!;
    expect(angleBetween(s.sample(0).bones.rightUpperArm!, rest)).toBeLessThan(1e-6);
    expect(angleBetween(s.sample(1400).bones.rightUpperArm!, rest)).toBeGreaterThan(0.3);
    expect(angleBetween(s.sample(9000).bones.rightUpperArm!, rest)).toBeLessThan(1e-6);
  });

  for (const mode of ["hermite", "slerp"] as const) {
    it(`${mode}: is continuous everywhere (no pops at segment boundaries)`, () => {
      const s = new MotionScheduler({ clips: mockClips, interpolation: mode });
      s.addScore(FIXTURE_SCORE);
      // Sampled every 1 ms: a discontinuity would show up as a large single-step jump.
      expect(maxJointJump(s, 500, 5200, 1)).toBeLessThan(0.05);
    });

    it(`${mode}: keeps joint speeds humanly plausible at 60 fps for the golden score`, () => {
      const s = new MotionScheduler({ clips: mockClips, interpolation: mode });
      s.addScore(FIXTURE_SCORE);
      // Arm/head joints: < 0.5 rad/frame (30 rad/s). Fingers flex faster during
      // fluent fingerspelling: < 0.6 rad/frame (36 rad/s).
      expect(maxJointJump(s, 500, 5200, 1000 / 60, (b) => !FINGER.test(b))).toBeLessThan(0.5);
      expect(maxJointJump(s, 500, 5200, 1000 / 60, (b) => FINGER.test(b))).toBeLessThan(0.6);
    });
  }

  it("bridges short gaps with one movement instead of holding the previous pose", () => {
    const s = new MotionScheduler({ clips: mockClips, breathing: false });
    s.addScore(FIXTURE_SCORE);
    // YOU ends at 2250 and WANT starts at 2300: mid-gap the arm is already moving.
    const atEnd = s.sample(2250).bones.rightUpperArm!;
    const midGap = s.sample(2275).bones.rightUpperArm!;
    expect(angleBetween(atEnd, midGap)).toBeGreaterThan(0.01);
  });

  it("never lets a hand penetrate the torso across the whole performance", () => {
    const s = new MotionScheduler({ clips: mockClips });
    s.addScore(FIXTURE_SCORE);
    for (let t = 0; t <= 5500; t += 10) {
      const pose = s.sample(t);
      for (const side of ["left", "right"] as const) {
        expect(torsoPenetration(palmPosition(side, pose.bones), 0.0), `${side}@${t}`).toBeLessThan(0.01);
      }
    }
  });

  it("bows transitions forward (torso-avoidance arc) compared to a plain SLERP", () => {
    const arc = new MotionScheduler({ clips: mockClips, breathing: false });
    const flat = new MotionScheduler({ clips: mockClips, breathing: false, arcStrength: 0 });
    arc.addScore(FIXTURE_SCORE);
    flat.addScore(FIXTURE_SCORE);
    // Middle of the blend-in into YOU (starts at 1800 ms).
    const zArc = palmPosition("right", arc.sample(1860).bones)[2];
    const zFlat = palmPosition("right", flat.sample(1860).bones)[2];
    expect(zArc).toBeGreaterThan(zFlat);
  });

  it("applies clause non-manual markers (raised brows + head motion) over the clause", () => {
    const s = new MotionScheduler({ clips: noClips, breathing: false });
    s.addScore(FIXTURE_SCORE);
    const during = s.sample(2600);
    expect(during.expressions.browInnerUp).toBeGreaterThan(0.4);
    expect(angleBetween(during.bones.head ?? [0, 0, 0, 1], [0, 0, 0, 1])).toBeGreaterThan(0.01);
    const after = s.sample(6000);
    expect(after.expressions.browInnerUp ?? 0).toBe(0);
  });

  it("mirrors clips for left-dominant tokens and doubles them for two-handed tokens", () => {
    const base: SignScore = {
      version: "1.0",
      language: "ASL",
      cue_id: "c1",
      cue_start_ms: 0,
      cue_end_ms: 3000,
      source_text: "hello",
      clauses: [
        {
          non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
          tokens: [{ kind: "sign", sign_id: "HELLO", start_ms: 0, end_ms: 1000, locus: "center", dominant_hand: "left" }],
        },
      ],
    };
    // Without body language, which lets the idle arm swing a little with the torso.
    const s = new MotionScheduler({ clips: mockClips, breathing: false, bodyLanguage: false });
    s.addScore(base);
    const pose = s.sample(400);
    const restL = REST_WITH_HANDS.bones.leftUpperArm!;
    const restR = REST_WITH_HANDS.bones.rightUpperArm!;
    expect(angleBetween(pose.bones.leftUpperArm!, restL)).toBeGreaterThan(0.3);
    expect(angleBetween(pose.bones.rightUpperArm!, restR)).toBeLessThan(1e-6);

    const both = structuredClone(base);
    both.cue_id = "c2";
    (both.clauses[0]!.tokens[0]! as { dominant_hand: string }).dominant_hand = "both";
    const s2 = new MotionScheduler({ clips: mockClips, breathing: false });
    s2.addScore(both);
    const p2 = s2.sample(400);
    expect(angleBetween(p2.bones.leftUpperArm!, restL)).toBeGreaterThan(0.3);
    expect(angleBetween(p2.bones.rightUpperArm!, restR)).toBeGreaterThan(0.3);
  });

  it("orients signing toward the requested spatial locus", () => {
    const mk = (locus: "left_far" | "right_far"): MotionScheduler => {
      const s = new MotionScheduler({ clips: noClips, breathing: false });
      s.addScore({
        version: "1.0",
        language: "ASL",
        cue_id: locus,
        cue_start_ms: 0,
        cue_end_ms: 2000,
        source_text: "x",
        clauses: [
          {
            non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
            tokens: [{ kind: "fingerspell", text: "B", start_ms: 0, end_ms: 1000, locus }],
          },
        ],
      });
      return s;
    };
    const xl = palmPosition("right", mk("left_far").sample(600).bones)[0];
    const xr = palmPosition("right", mk("right_far").sample(600).bones)[0];
    expect(xl).toBeGreaterThan(xr + 0.05);
  });

  it("supports time-shifting late scores, replacing by cue_id and describing the active gloss", () => {
    const s = new MotionScheduler({ clips: mockClips });
    s.addScore(FIXTURE_SCORE, 10_000);
    expect(s.getSegments()[0]!.start).toBe(11_000);
    s.addScore(FIXTURE_SCORE);
    expect(s.getSegments()).toHaveLength(4);
    expect(s.describe(1200)?.label).toBe("HELLO");
    expect(s.describe(3700)).toMatchObject({ label: "#YOUTUBE" });
    expect(s.describe(3700)?.letter).toMatch(/^[YOUTBE]$/);
    s.removeCue(FIXTURE_SCORE.cue_id);
    expect(s.getSegments()).toHaveLength(0);
  });
});
