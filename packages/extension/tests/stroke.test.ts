import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { CONVENTIONS } from "@/core/engine/conventions";
import { palmPosition } from "@/core/engine/kinematics";
import { MotionScheduler, REST_WITH_HANDS } from "@/core/engine/motionScheduler";
import { detectStroke, resolveStroke } from "@/core/engine/stroke";
import { angleBetween } from "@/core/math/quat";
import { FIXTURE_HELLO_CLIP } from "@/core/mock/fixtures";

const PACK_CLIPS_DIR = join(import.meta.dirname, "../../../packs/asl-starter/clips");

function loadPackClips(): SignClip[] {
  return readdirSync(PACK_CLIPS_DIR)
    .filter((f) => f.endsWith(".signclip.json"))
    .map((f) => JSON.parse(readFileSync(join(PACK_CLIPS_DIR, f), "utf8")) as SignClip);
}

function withoutStroke(clip: SignClip): SignClip {
  const { stroke: _drop, ...rest } = clip;
  return rest as SignClip;
}

function singleSignScore(signId: string, start: number, end: number): SignScore {
  return {
    version: "1.0",
    language: "ASL",
    cue_id: "c1",
    cue_start_ms: start,
    cue_end_ms: end,
    source_text: signId,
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
        tokens: [{ kind: "sign", sign_id: signId, start_ms: start, end_ms: end, locus: "center", dominant_hand: "right" }],
      },
    ],
  } as SignScore;
}

/** Pack data bugs reported to Track B; remove an entry once its clip is fixed. */
const KNOWN_TRUNCATED_STROKES: ReadonlySet<string> = new Set(["WILL"]);

describe("stroke windows (Sign DSL v1.1)", () => {
  it("uses the contract `stroke` when present", () => {
    expect(resolveStroke(FIXTURE_HELLO_CLIP)).toEqual({ start: 250, end: 550, source: "contract" });
  });

  it("ignores an invalid contract stroke and falls back to detection", () => {
    const bad = { ...FIXTURE_HELLO_CLIP, stroke: { start_ms: 600, end_ms: 100 } } as SignClip;
    expect(resolveStroke(bad).source).toBe("detected");
  });

  it("detects rest-pose bookends from forward kinematics when `stroke` is absent", () => {
    expect(detectStroke(withoutStroke(FIXTURE_HELLO_CLIP))).toEqual({ start: 250, end: 550 });
  });

  it("plays clips without bookends in full", () => {
    const clip = withoutStroke(FIXTURE_HELLO_CLIP);
    const trimmed: SignClip = {
      ...clip,
      duration_ms: 300,
      bone_tracks: Object.fromEntries(
        Object.entries(clip.bone_tracks).map(([b, tr]) => [
          b,
          tr.filter((k) => k.t_ms >= 250 && k.t_ms <= 550).map((k) => ({ ...k, t_ms: k.t_ms - 250 })),
        ]),
      ),
    };
    expect(resolveStroke(trimmed)).toMatchObject({ start: 0, end: 300, source: "full" });
  });

  it("finds a stroke in every procedural starter-pack clip, starting outside the rest band", () => {
    const clips = loadPackClips().filter((c) => c.source === "procedural");
    // Captured clips replace authored ones over time, so only guard against an empty set.
    expect(clips.length).toBeGreaterThan(0);
    const q = CONVENTIONS.qc_bounds;
    for (const clip of clips) {
      const w = resolveStroke(clip);
      expect(w.source, clip.sign_id).not.toBe("full");
      expect(w.start, clip.sign_id).toBeGreaterThan(0);
      expect(w.end, clip.sign_id).toBeLessThan(clip.duration_ms);
      const scheduler = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
      scheduler.addScore(singleSignScore(clip.sign_id, 1000, 1000 + clip.duration_ms));
      const side = clip.anchor_hand === "left" ? "left" : "right";
      const atOnset = palmPosition(side, scheduler.sample(1000).bones);
      expect(atOnset[1] > q.rest_palm_y_max || Math.abs(atOnset[2]) > 0.1, clip.sign_id).toBe(true);
    }
  });

  it("plays the authored stroke of every mocap clip (no rest bookends to detect)", () => {
    const mocap = loadPackClips().filter((c) => c.source !== "procedural");
    for (const clip of mocap) {
      const w = resolveStroke(clip);
      // A clip without `stroke` (Track B data gap) must still play: whole clip.
      expect(w.source, clip.sign_id).toBe(clip.stroke ? "contract" : "full");
      expect(w.start, clip.sign_id).toBeGreaterThanOrEqual(0);
      expect(w.end, clip.sign_id).toBeLessThanOrEqual(clip.duration_ms);
      if (KNOWN_TRUNCATED_STROKES.has(clip.sign_id)) continue;
      expect(w.end - w.start, clip.sign_id).toBeGreaterThan(0.3 * clip.duration_ms);
    }
    expect(mocap.filter((c) => c.stroke).length).toBeGreaterThan(0.95 * mocap.length);
  });

  it("cross-track check: every authored procedural `stroke` agrees with the FK-detected bookends", () => {
    for (const clip of loadPackClips()) {
      // Mocap strokes come from wrist-speed segmentation, not rest bookends.
      if (!clip.stroke || clip.source !== "procedural") continue;
      expect(detectStroke(withoutStroke(clip)), clip.sign_id).toEqual({
        start: clip.stroke.start_ms,
        end: clip.stroke.end_ms,
      });
    }
  });
});

describe("MotionScheduler preparation / stroke timing", () => {
  const scheduler = new MotionScheduler({ clips: { getClip: () => FIXTURE_HELLO_CLIP }, breathing: false });
  scheduler.addScore(singleSignScore("HELLO", 2000, 2600));

  it("reaches the stroke's first frame exactly at the token start (prep happens before)", () => {
    const atStart = palmPosition("right", scheduler.sample(2000).bones);
    expect(atStart[1]).toBeGreaterThan(1.5); // the salute at the forehead, not the rest pose
    // Preparation is distance-scaled (rest -> forehead ~0.8 m) and capped at maxTransitMs (650).
    const early = palmPosition("right", scheduler.sample(2000 - 700).bones);
    expect(early[1]).toBeCloseTo(palmPosition("right", REST_WITH_HANDS.bones)[1], 5);
    const mid = palmPosition("right", scheduler.sample(2000 - 150).bones);
    expect(mid[1]).toBeGreaterThan(early[1] + 0.1);
    expect(mid[1]).toBeLessThan(atStart[1]);
  });

  it("stays continuous through prep, stroke and retraction at 1 ms resolution", () => {
    let prev = scheduler.sample(1500);
    let worst = 0;
    for (let t = 1501; t <= 3400; t++) {
      const cur = scheduler.sample(t);
      for (const bone of ["rightUpperArm", "rightLowerArm", "rightHand"]) {
        worst = Math.max(worst, angleBetween(prev.bones[bone]!, cur.bones[bone]!));
      }
      prev = cur;
    }
    expect(worst).toBeLessThan(0.05);
  });

  it("can be disabled to play whole clips (legacy behavior)", () => {
    const legacy = new MotionScheduler({ clips: { getClip: () => FIXTURE_HELLO_CLIP }, breathing: false, useStroke: false });
    legacy.addScore(singleSignScore("HELLO", 2000, 2600));
    expect(legacy.getSegments()[0]!.window).toMatchObject({ start: 0, end: 750, source: "full" });
  });
});
