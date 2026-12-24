import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { Box3, Vector3 } from "three";
import { describe, expect, it } from "vitest";
import { blinkAt, stance } from "@/core/engine/bodyLanguage";
import { palmPosition, worldTransform } from "@/core/engine/kinematics";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { nonManualFrame } from "@/core/engine/nonManual";
import { angleBetween, conjugate, IDENTITY, multiply, rotateVec, vLength, vSub, type Quat, type Vec3 } from "@/core/math/quat";
import { AvatarBody } from "./helpers/avatarBody";
import { AVATARS } from "./helpers/avatars";

const load = (id: string) =>
  JSON.parse(readFileSync(resolve(__dirname, `../../../packs/asl-starter/clips/${id}.signclip.json`), "utf8")) as SignClip;

function play(id: string, options: { breathing?: boolean; bodyLanguage?: boolean } = {}, head: "neutral" | "shake" = "neutral", locus: "center" | "left_far" = "center") {
  const clip = load(id);
  const s = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false, ...options });
  s.addScore({
    version: "1.0",
    language: "ASL",
    cue_id: "c",
    cue_start_ms: 1000,
    cue_end_ms: 2000,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: head, negation: false, intensity: 1 },
        tokens: [{ kind: "sign", sign_id: id, start_ms: 1000, end_ms: 2000, locus, dominant_hand: "right" }],
      },
    ],
  } as SignScore);
  return s;
}

/** A point as seen from the chest, where contacts with the body are decided. */
function fromChest(p: Vec3, bones: Record<string, Quat>): Vec3 {
  const chest = worldTransform("upperChest", bones);
  return rotateVec(conjugate(chest.rotation), vSub(p, chest.position));
}

const gazeYaw = (bones: Record<string, Quat>) => {
  const d = rotateVec(multiply(worldTransform("head", bones).rotation, bones.leftEye!), [0, 0, 1]);
  return Math.atan2(d[0], d[2]);
};

describe("body language", () => {
  it("turns the torso and lifts the shoulder of a raised arm, without moving the hands on the body", () => {
    const still = play("HELLO", { bodyLanguage: false }).sample(1500).bones;
    const alive = play("HELLO").sample(1500).bones;
    expect(angleBetween(worldTransform("upperChest", alive).rotation, IDENTITY)).toBeGreaterThan(0.03);
    expect(angleBetween(alive.rightShoulder!, IDENTITY)).toBeGreaterThan(0.05);
    const moved = vSub(fromChest(palmPosition("right", alive), alive), fromChest(palmPosition("right", still), still));
    expect(vLength(moved)).toBeLessThan(0.002);
    // The idle arm keeps hanging straight down.
    const arm = (b: Record<string, Quat>) => worldTransform("leftUpperArm", b).rotation;
    expect(angleBetween(arm(alive), arm(still))).toBeLessThan(0.25 * angleBetween(worldTransform("upperChest", alive).rotation, IDENTITY) + 1e-3);
  });

  it("keeps the head with the torso while a hand is at the face", () => {
    const still = play("MOM", { bodyLanguage: false }).sample(1500).bones;
    const alive = play("MOM", { breathing: true }).sample(1500).bones;
    const head = (b: Record<string, Quat>) => fromChest(worldTransform("head", b).position, b);
    expect(vLength(vSub(head(alive), head(still)))).toBeLessThan(0.003);
    expect(angleBetween(multiply(alive.neck ?? IDENTITY, alive.head ?? IDENTITY), multiply(still.neck ?? IDENTITY, still.head ?? IDENTITY))).toBeLessThan(0.03);
  });

  it("moves the torso smoothly", () => {
    const s = play("HELLO", { breathing: true });
    let before = worldTransform("upperChest", s.sample(400).bones).rotation;
    for (let t = 416; t < 3000; t += 16) {
      const now = worldTransform("upperChest", s.sample(t).bones).rotation;
      expect(angleBetween(before, now), `${t} ms`).toBeLessThan(0.012);
      before = now;
    }
  });

  it("keeps looking at the viewer while the head shakes, and looks at a place that is pointed out", () => {
    const s = play("NO", {}, "shake");
    let turned = 0;
    for (let t = 1000; t < 2000; t += 20) {
      const { bones } = s.sample(t);
      const face = rotateVec(worldTransform("head", bones).rotation, [0, 0, 1]);
      turned = Math.max(turned, Math.abs(Math.atan2(face[0], face[2])));
      expect(Math.abs(gazeYaw(bones)), `${t} ms`).toBeLessThan(0.05);
    }
    expect(turned).toBeGreaterThan(0.1);
    expect(gazeYaw(play("HELLO", {}, "neutral", "left_far").sample(1500).bones)).toBeGreaterThan(0.25);
  });

  it("blinks at the end of a clause and at irregular times in between", () => {
    expect(blinkAt(10_100, [10_000])).toBe(1);
    expect(blinkAt(10_900, [10_000])).toBe(0);
    expect(blinkAt(10_100, [10_000, 11_000])).toBe(0);
    expect(blinkAt(11_100, [10_000, 11_000])).toBe(1);
    const starts: number[] = [];
    let shut = 0;
    for (let t = 10; t < 60_000; t += 10) {
      if (blinkAt(t, []) > 0 && blinkAt(t - 10, []) === 0) starts.push(t);
      if (blinkAt(t, []) > 0.5) shut += 10;
    }
    expect(starts.length).toBeGreaterThan(12);
    expect(starts.length).toBeLessThan(20);
    expect(shut / 60_000).toBeLessThan(0.06);
    const gaps = starts.slice(1).map((t, i) => t - starts[i]!);
    expect(Math.max(...gaps) - Math.min(...gaps)).toBeGreaterThan(1500);
    expect(play("HELLO", { breathing: true }).sample(2100).expressions.eyeBlinkLeft).toBe(1);
  });

  it("gives the same pose for the same moment, in any order", () => {
    const a = play("HELLO", { breathing: true });
    const b = play("HELLO", { breathing: true });
    for (let t = 900; t < 2500; t += 50) a.sample(t);
    expect(b.sample(1700)).toEqual(a.sample(1700));
  });

  it.each(AVATARS)("waits calmly in long silences: only breathing and slow weight shifts, hands clear of the legs ($id)", ({ path }) => {
    const s = play("HELLO", { breathing: true }, "shake");
    const body = new AvatarBody(path);
    const at = (bone: string) => body.rig.getBone(bone)!.getWorldPosition(new Vector3());
    const parts = ["hips", "upperChest", "head", "rightHand", "leftHand"];
    const reach = Object.fromEntries(parts.map((b) => [b, new Box3()]));
    let before: Vector3[] | null = null;
    for (let t = 4000; t < 64_000; t += 100) {
      const pose = s.sample(t);
      body.pose(pose);
      expect(body.legOverlap().depth, `hand in the leg at ${t} ms`).toBeLessThan(0.002);
      expect(Math.abs(gazeYaw(pose.bones)), `gaze at ${t} ms`).toBeLessThan(0.002);
      const now = parts.map(at);
      now.forEach((p, i) => {
        reach[parts[i]!]!.expandByPoint(p);
        if (before) expect(p.distanceTo(before[i]!), `${parts[i]} at ${t} ms`).toBeLessThan(0.004); // 4 cm/s
      });
      before = now;
    }
    const width = (b: string) => reach[b]!.max.x - reach[b]!.min.x;
    expect(width("hips")).toBeGreaterThan(0.02);
    for (const b of parts) expect(width(b), b).toBeLessThan(0.045);
    // The hips lead and the head stays the calmer end.
    expect(width("head")).toBeLessThan(width("hips"));
  });

  it("changes the standing leg slowly and at irregular moments", () => {
    const changes: number[] = [];
    for (let t = 100; t < 120_000; t += 20) {
      expect(Math.abs(stance(t) - stance(t - 20))).toBeLessThan(0.03);
      if (Math.sign(stance(t)) !== Math.sign(stance(t - 20))) changes.push(t);
    }
    const gaps = changes.slice(1).map((t, i) => t - changes[i]!);
    expect(Math.min(...gaps)).toBeGreaterThan(2000);
    expect(Math.max(...gaps) - Math.min(...gaps)).toBeGreaterThan(2000);
  });

  it("holds the last sign in a short pause and goes down to rest in a long one", () => {
    const clip = load("HELLO");
    const lowest = (pause: number) => {
      const s = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
      const sign = (start_ms: number) => ({ kind: "sign", sign_id: "HELLO", start_ms, end_ms: start_ms + 800, locus: "center", dominant_hand: "right" });
      s.addScore({
        version: "1.0",
        language: "ASL",
        cue_id: "c",
        cue_start_ms: 1000,
        cue_end_ms: 8000,
        source_text: "",
        clauses: [
          {
            non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 1 },
            tokens: [sign(1000), sign(1800 + pause)],
          },
        ],
      } as SignScore);
      const heights: number[] = [];
      for (let t = 1800; t <= 1800 + pause; t += 20) heights.push(palmPosition("right", s.sample(t).bones)[1]);
      return Math.min(...heights) - Math.min(heights[0]!, heights.at(-1)!);
    };
    for (const pause of [500, 900]) expect(lowest(pause), `${pause} ms`).toBeGreaterThan(-0.03);
    expect(lowest(2000)).toBeLessThan(-0.2);
  });

  it("keeps the face and head neutral in a clause that is only a pause", () => {
    const s = play("HELLO");
    s.addScore({
      version: "1.0",
      language: "ASL",
      cue_id: "quiet",
      cue_start_ms: 8000,
      cue_end_ms: 11_000,
      source_text: "",
      clauses: [
        {
          non_manual: { sentence_type: "polar_question", eyebrows: "raised", head_motion: "nod", negation: false, intensity: 1 },
          tokens: [{ kind: "pause", start_ms: 8000, end_ms: 11_000, locus: "center" }],
        },
      ],
    } as unknown as SignScore);
    for (let t = 7800; t < 11_500; t += 100) expect(s.sample(t)).toEqual(s.sample(7000));
  });

  it("calms nods and shakes down after the first one", () => {
    const peak = (motion: "nod" | "shake", from: number) => {
      let max = 0;
      for (let t = from; t < from + 600; t += 10) {
        const nm = { sentence_type: "statement", eyebrows: "neutral", head_motion: motion, negation: false, intensity: 1 } as const;
        max = Math.max(max, angleBetween(nonManualFrame(nm, t, 1).head, IDENTITY));
      }
      return max;
    };
    for (const motion of ["nod", "shake"] as const) expect(peak(motion, 2500), motion).toBeLessThan(0.85 * peak(motion, 0));
  });
});
