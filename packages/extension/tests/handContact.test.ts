import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import { findHandSpread, handOverlap, spreadHands } from "@/core/engine/handContact";
import { palmPosition } from "@/core/engine/kinematics";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { resolveStroke } from "@/core/engine/stroke";
import { type Quat, vLength, vScale, vSub } from "@/core/math/quat";

const PACK = resolve(__dirname, "../../../packs/asl-starter");
const manifest = JSON.parse(readFileSync(resolve(PACK, "manifest.json"), "utf8")) as {
  signs: { sign_id: string; clip_path: string }[];
};

/** The deepest pose of a two-handed contact sign, with the hands pushed `pushM` further into each other. */
function overlappingPose(id: string, pushM: number): Record<string, Quat> {
  const entry = manifest.signs.find((s) => s.sign_id === id)!;
  const clip = JSON.parse(readFileSync(resolve(PACK, entry.clip_path), "utf8")) as SignClip;
  const stroke = resolveStroke(clip);
  const end = 1000 + Math.max(250, stroke.end - stroke.start);
  const scheduler = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
  scheduler.addScore({
    version: "1.0",
    language: "ASL",
    cue_id: "c",
    cue_start_ms: 1000,
    cue_end_ms: end,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
        tokens: [{ kind: "sign", sign_id: id, start_ms: 1000, end_ms: end, locus: "center", dominant_hand: "right" }],
      },
    ],
  });
  let deepest = { depth: -Infinity, bones: {} as Record<string, Quat> };
  for (let t = 1000; t < end; t += 10) {
    const bones = scheduler.sample(t).bones as Record<string, Quat>;
    const depth = handOverlap(bones);
    if (depth > deepest.depth) deepest = { depth, bones };
  }
  const bones = { ...deepest.bones };
  const between = vSub(palmPosition("right", bones), palmPosition("left", bones));
  spreadHands(bones, vScale(between, -pushM / Math.max(vLength(between), 1e-6)));
  return bones;
}

const noSettle = () => undefined;

describe("hands that pass through each other", () => {
  const inside = overlappingPose("MORE", 0.03);

  it("starts from hands that are visibly inside each other", () => {
    expect(handOverlap(inside)).toBeGreaterThan(0.01);
  });

  it("spreads the hands of a movement where the offset is applied", () => {
    const offset = findHandSpread([inside], noSettle, [1]);
    expect(offset).not.toBeNull();
    const moved = { ...inside };
    spreadHands(moved, offset!);
    expect(handOverlap(moved)).toBeLessThanOrEqual(0.004);
  });

  it("leaves poses right next to a sign to that sign", () => {
    expect(findHandSpread([inside], noSettle, [0.1])).toBeNull();
  });
});
