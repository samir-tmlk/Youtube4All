import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip, SpatialLocus } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import {
  HAND_CLEARANCE_M,
  HAND_OVERLAP_M,
  applySeparation,
  armDistances,
  armOverlap,
  findSeparation,
  segmentDistance,
} from "@/core/engine/armContact";
import { solveArmIk } from "@/core/engine/ik";
import { REST_POSE } from "@/core/engine/pose";
import { palmPosition, worldTransform } from "@/core/engine/kinematics";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { resolveStroke } from "@/core/engine/stroke";
import { type Quat, type Vec3, vLength, vSub } from "@/core/math/quat";
import { AvatarBody } from "./helpers/avatarBody";

const PACK = resolve(__dirname, "../../../packs/asl-starter");
const manifest = JSON.parse(readFileSync(resolve(PACK, "manifest.json"), "utf8")) as {
  signs: { sign_id: string; clip_path: string }[];
};
const clips = new Map(
  manifest.signs.map((s) => [s.sign_id, JSON.parse(readFileSync(resolve(PACK, s.clip_path), "utf8")) as SignClip]),
);

function schedule(ids: string[], locus: SpatialLocus = "center"): { scheduler: MotionScheduler; end: number } {
  const scheduler = new MotionScheduler({ clips: { getClip: (id) => clips.get(id) }, breathing: false });
  let t = 1000;
  const tokens = ids.map((id) => {
    const clip = clips.get(id)!;
    const stroke = resolveStroke(clip);
    const token = {
      kind: "sign" as const,
      sign_id: id,
      start_ms: t,
      end_ms: t + Math.max(250, stroke.end - stroke.start),
      locus,
      dominant_hand: clip.anchor_hand ?? ("right" as const),
    };
    t = token.end_ms + 120;
    return token;
  });
  scheduler.addScore({
    version: "1.0",
    language: "ASL",
    cue_id: "c",
    cue_start_ms: 1000,
    cue_end_ms: t,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
        tokens,
      },
    ],
  });
  return { scheduler, end: t + 1000 };
}

describe("segmentDistance", () => {
  it("handles crossing, parallel, end-to-end and degenerate segments", () => {
    expect(segmentDistance([[-1, 0, 0], [1, 0, 0]], [[0, -1, 0.3], [0, 1, 0.3]])).toBeCloseTo(0.3);
    expect(segmentDistance([[0, 0, 0], [1, 0, 0]], [[0, 0.2, 0], [1, 0.2, 0]])).toBeCloseTo(0.2);
    expect(segmentDistance([[0, 0, 0], [1, 0, 0]], [[1.5, 0, 0], [2, 0, 0]])).toBeCloseTo(0.5);
    expect(segmentDistance([[0, 0, 0], [0, 0, 0]], [[0, 0.4, 0], [1, 0.4, 0]])).toBeCloseTo(0.4);
    expect(segmentDistance([[0, 0, 0], [1, 0, 0]], [[0.7, 0.1, 0], [0.7, 0.1, 0]])).toBeCloseTo(0.1);
  });
});

describe("arms never pass through each other", () => {
  it("leaves non-overlapping arms alone", () => {
    const { scheduler } = schedule(["HELLO"]);
    expect(findSeparation([scheduler.sample(1100).bones])).toBeNull();
  });

  it("every pack sign, from preparation to rest", { timeout: 60_000 }, () => {
    for (const id of clips.keys()) {
      const { scheduler, end } = schedule([id]);
      for (let t = 300; t < end; t += 20) {
        expect(armOverlap(scheduler.sample(t).bones), `${id}@${t}`).toBeGreaterThan(0);
      }
    }
  });

  it("LOVE at every locus and next to other signs, without jumps", { timeout: 30_000 }, () => {
    // Each sign is separated on its own, so the blend between two signs may still
    // brush for an instant (measured: 48 ms, LOVE -> ANSWER at right_far). That
    // blend runs into the first 35% of the sign that follows.
    const MAX_BRUSH_MS = 60;
    const BLEND_IN = 0.35;
    for (const locus of ["center", "left_far", "right_far", "high_center", "signer_self", "addressee"] as const) {
      const { scheduler, end } = schedule(["LOVE", "ANSWER", "LOVE", "YELLOW", "HELP", "LOVE"], locus);
      let prev = scheduler.sample(300).bones;
      let brushMs = 0;
      for (let t = 304; t < end; t += 4) {
        const { bones } = scheduler.sample(t);
        const overlap = armOverlap(bones);
        const signing = scheduler.getSegments().some((s) => t >= s.start + BLEND_IN * (s.end - s.start) && t < s.end);
        if (signing) expect(overlap, `${locus}@${t}`).toBeGreaterThan(0);
        else if (overlap < 0) brushMs += 4;
        for (const side of ["right", "left"] as const) {
          const step = vLength(vSub(palmPosition(side, bones), palmPosition(side, prev)));
          expect(step, `${locus}@${t} ${side}`).toBeLessThan(0.045); // 11 m/s; a pop is far above
        }
        prev = bones;
      }
      expect(brushMs, locus).toBeLessThanOrEqual(MAX_BRUSH_MS);
    }
  });

  it("lets hands touch in signs that are made with contact", () => {
    // Measured on the avatar these signs were solved on; the generic skeleton has longer hands.
    const body = new AvatarBody();
    for (const id of ["FRIEND", "MORE"]) {
      const { scheduler } = schedule([id]);
      const { end } = scheduler.getSegments()[0]!;
      let deepest = -Infinity;
      for (let t = 1000; t < end; t += 10) {
        body.pose(scheduler.sample(t));
        deepest = Math.max(deepest, body.handsOverlap(-Infinity).depth);
      }
      expect(deepest, id).toBeGreaterThan(-0.005);
      expect(deepest, id).toBeLessThan(0.008);
    }
  });
});

describe("a hand on the other forearm (FRINGE, COUNTRY, ITCH, POOR)", () => {
  /** Left forearm across the chest, right wrist placed `dx` to its right and `dy` above its middle. */
  function handOnForearm(dx: number, dy: number): Record<string, Quat> {
    const base = { ...REST_POSE.bones } as Record<string, Quat>;
    const left = { ...base, ...solveArmIk("left", base, [-0.12, 1.16, 0.3]).bones };
    const elbow = worldTransform("leftLowerArm", left).position;
    const wrist = worldTransform("leftHand", left).position;
    const middle = elbow.map((v, i) => (v + wrist[i]!) / 2) as Vec3;
    return { ...left, ...solveArmIk("right", left, [middle[0] + dx, middle[1] + dy, middle[2]]).bones };
  }

  it("is left alone when the palm rests on the arm", () => {
    const pose = handOnForearm(-0.06, 0.06);
    const { arms, hand } = armDistances(pose);
    expect(arms).toBeGreaterThan(0.075);
    expect(hand).toBeLessThan(0.055); // the old single 5.5 cm limit pushed this off
    expect(hand).toBeGreaterThan(HAND_OVERLAP_M);
    expect(findSeparation([pose])).toBeNull();
  });

  it("is moved out only until it touches when the hand goes into the arm", () => {
    const pose = handOnForearm(-0.035, 0.08);
    expect(armDistances(pose).hand).toBeLessThan(HAND_OVERLAP_M);
    const sep = findSeparation([pose]);
    expect(sep).not.toBeNull();
    applySeparation(pose, sep!);
    const { hand } = armDistances(pose);
    expect(hand).toBeGreaterThanOrEqual(HAND_CLEARANCE_M);
    expect(hand).toBeLessThan(HAND_CLEARANCE_M + 0.015);
  });
});

describe("preparing contacts ahead of time", () => {
  const signs = ["LOVE", "MORE", "HELLO", "WORK", "LOVE", "FRIEND"];

  it("works in short steps and never changes the performance", () => {
    const { scheduler: prepared, end } = schedule(signs);
    const { scheduler: direct } = schedule(signs);
    let steps = 0;
    for (let calls = 0; !prepared.prepare(0, () => steps++ % 2 === 0, end); calls++) expect(calls).toBeLessThan(5000);
    expect(steps).toBeGreaterThan(50);
    for (const s of prepared.getSegments()) {
      expect(s.separation, s.label).not.toBeUndefined();
      expect(s.arrival, s.label).toBeDefined();
    }
    for (let t = 0; t <= end; t += 20) expect(prepared.sample(t), `t=${t}`).toEqual(direct.sample(t));
  });

  it("starts over when the score changes half-way", () => {
    const { scheduler } = schedule(signs);
    let left = 5;
    expect(scheduler.prepare(0, () => left-- > 0)).toBe(false);
    scheduler.removeCue("c");
    expect(scheduler.prepare(0, () => true)).toBe(true);
    expect(scheduler.getSegments()).toHaveLength(0);
  });
});
