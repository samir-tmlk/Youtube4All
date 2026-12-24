import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import { findHandSpread, handOverlap, spreadHands } from "@/core/engine/handContact";
import { palmPosition } from "@/core/engine/kinematics";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { resolveStroke } from "@/core/engine/stroke";
import { type Quat, fromEuler, vLength, vScale, vSub } from "@/core/math/quat";

const PACK = resolve(__dirname, "../../../packs/asl-starter");
const manifest = JSON.parse(readFileSync(resolve(PACK, "manifest.json"), "utf8")) as {
  signs: { sign_id: string; clip_path: string }[];
};

function readClip(id: string): SignClip {
  const entry = manifest.signs.find((s) => s.sign_id === id)!;
  return JSON.parse(readFileSync(resolve(PACK, entry.clip_path), "utf8")) as SignClip;
}

function scoreOf(clip: SignClip, start: number, end: number): SignScore {
  return {
    version: "1.0",
    language: "ASL",
    cue_id: "c",
    cue_start_ms: start,
    cue_end_ms: end,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
        tokens: [{ kind: "sign", sign_id: clip.sign_id, start_ms: start, end_ms: end, locus: "center", dominant_hand: "right" }],
      },
    ],
  };
}

/** The pose of a sign, as played, in which the hands are deepest inside each other. */
function deepestPose(clip: SignClip): { depth: number; bones: Record<string, Quat> } {
  const stroke = resolveStroke(clip);
  const end = 1000 + Math.max(250, stroke.end - stroke.start);
  const scheduler = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
  scheduler.addScore(scoreOf(clip, 1000, end));
  let deepest = { depth: -Infinity, bones: {} as Record<string, Quat> };
  for (let t = 1000; t < end; t += 10) {
    const bones = scheduler.sample(t).bones as Record<string, Quat>;
    const depth = handOverlap(bones);
    if (depth > deepest.depth) deepest = { depth, bones };
  }
  return deepest;
}

/** Every pose from 300 ms before a sign to 700 ms after its start, 10 ms apart. */
function played(clip: SignClip): Record<string, Quat>[] {
  const scheduler = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
  scheduler.addScore(scoreOf(clip, 1000, 1000 + clip.duration_ms));
  return Array.from({ length: 160 }, (_, i) => scheduler.sample(700 + i * 10).bones as Record<string, Quat>);
}

/** The deepest pose of a two-handed contact sign, with the hands pushed `pushM` further into each other. */
function overlappingPose(id: string, pushM: number): Record<string, Quat> {
  const bones = { ...deepestPose(readClip(id)).bones };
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

  it("does not move the hands of a sign whose contacts were fitted on the avatar", () => {
    const held = Object.fromEntries(Object.entries(inside).map(([bone, q]) => [bone, [0, 600].map((t_ms) => ({ t_ms, q }))]));
    const clip = { ...readClip("MORE"), duration_ms: 600, stroke: { start_ms: 0, end_ms: 600 }, bone_tracks: held } as unknown as SignClip;
    const spread = deepestPose({ ...clip, source: "mocap_mediapipe" }).depth;
    const fitted = deepestPose({ ...clip, source: "mocap_smplerx_wilor" }).depth;
    expect(spread).toBeLessThan(0.01);
    expect(fitted).toBeGreaterThan(spread + 0.005);
  });

  it("leaves a fitted sign on the chest, without a jump when the usual distance comes back", () => {
    const onChest = { rightUpperArm: fromEuler(0, 0, 1.3), rightLowerArm: fromEuler(0, 0, 1.2) };
    const held = Object.fromEntries(Object.entries(onChest).map(([bone, q]) => [bone, [0, 600].map((t_ms) => ({ t_ms, q }))]));
    const clip = { ...readClip("MORE"), duration_ms: 600, stroke: { start_ms: 0, end_ms: 600 }, bone_tracks: held } as unknown as SignClip;
    const palms = (source: string) => played({ ...clip, source } as SignClip).map((bones) => palmPosition("right", bones));
    const fitted = palms("mocap_smplerx_wilor");
    const generic = palms("mocap_mediapipe");
    const middle = 60;
    expect(generic[middle]![2] - fitted[middle]![2]).toBeGreaterThan(0.02);
    const fastest = Math.max(...fitted.slice(1).map((p, i) => vLength(vSub(p, fitted[i]!))));
    expect(fastest).toBeLessThan(0.05);
  });

  it("leaves poses right next to a sign to that sign", () => {
    expect(findHandSpread([inside], noSettle, [0.1])).toBeNull();
  });
});
