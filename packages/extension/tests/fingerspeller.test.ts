import { describe, expect, it } from "vitest";
import { fingerspellFrame, normalizeFingerspellText } from "@/core/engine/fingerspeller";
import { HANDSHAPES, handshapeToBones } from "@/core/engine/handshapes";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { palmPosition, torsoPenetration } from "@/core/engine/kinematics";
import { angleBetween } from "@/core/math/quat";

const ALPHANUM = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"];

describe("ASL fingerspeller", () => {
  it("defines a handshape for every letter A–Z and digit 0–9", () => {
    for (const ch of ALPHANUM) expect(HANDSHAPES[ch], ch).toBeDefined();
  });

  it("produces 15 finger joints with unit quaternions for every handshape", () => {
    for (const ch of ALPHANUM) {
      const bones = handshapeToBones(HANDSHAPES[ch]!);
      expect(Object.keys(bones)).toHaveLength(15);
      for (const q of Object.values(bones)) expect(Math.hypot(...q)).toBeCloseTo(1, 9);
    }
  });

  it("gives visually distinct handshapes to minimal pairs", () => {
    const diff = (a: string, b: string) => {
      const A = handshapeToBones(HANDSHAPES[a]!);
      const B = handshapeToBones(HANDSHAPES[b]!);
      return Math.max(...Object.keys(A).map((k) => angleBetween(A[k]!, B[k]!)));
    };
    for (const [a, b] of [["A", "S"], ["U", "V"], ["V", "W"], ["M", "N"], ["D", "1"], ["I", "Y"], ["B", "4"], ["R", "U"]]) {
      expect(diff(a!, b!), `${a} vs ${b}`).toBeGreaterThan(0.1);
    }
  });

  it("normalizes text to uppercase alphanumerics", () => {
    expect(normalizeFingerspellText("You-Tube 4all!")).toEqual([..."YOUTUBE4ALL"]);
    expect(normalizeFingerspellText("¿?")).toEqual([]);
  });

  it("steps through letters in order across the token", () => {
    const letters = [0.05, 0.3, 0.55, 0.8].map((p) => fingerspellFrame("ABCD", p).letter);
    expect(letters).toEqual(["A", "B", "C", "D"]);
  });

  it("moves for J and Z while holding the handshape", () => {
    for (const ch of ["J", "Z"]) {
      const a = fingerspellFrame(ch, 0.45).pose.bones.rightUpperArm!;
      const b = fingerspellFrame(ch, 0.95).pose.bones.rightUpperArm!;
      expect(angleBetween(a, b), ch).toBeGreaterThan(0.05);
    }
  });

  it("keeps the spelling hand in front of the body for every character", () => {
    for (const ch of ALPHANUM) {
      for (const p of [0.2, 0.6, 0.95]) {
        const palm = palmPosition("right", fingerspellFrame(ch, p).pose.bones);
        expect(torsoPenetration(palm), `${ch}@${p}`).toBe(0);
        expect(palm[2], `${ch}@${p}`).toBeGreaterThan(0.1);
      }
    }
  });

  it("mirrors to the left hand for left-dominant signers", () => {
    const right = fingerspellFrame("L", 0.5, "right").pose;
    const left = fingerspellFrame("L", 0.5, "left").pose;
    expect(left.bones.rightUpperArm).toBeUndefined();
    const pr = palmPosition("right", right.bones);
    const pl = palmPosition("left", left.bones);
    expect(pl[0]).toBeCloseTo(-pr[0], 6);
    expect(pl[1]).toBeCloseTo(pr[1], 6);
    expect(pl[2]).toBeCloseTo(pr[2], 6);
  });

  it("returns an empty pose for text without spellable characters", () => {
    const f = fingerspellFrame("...", 0.5);
    expect(f.letter).toBeNull();
    expect(Object.keys(f.pose.bones)).toHaveLength(0);
  });

  it("holds each letter still for most of its slot when the duration is known (readable dwell)", () => {
    // 300 ms per letter (Track B's readable cadence): morph 120 ms, then a still hold.
    const word = "CAB";
    const durationMs = 900;
    const at = (ms: number) => fingerspellFrame(word, ms / durationMs, "right", { durationMs }).pose.bones;
    const settled = at(300 + 130);
    for (const ms of [300 + 180, 300 + 240, 300 + 295]) {
      for (const k of Object.keys(settled)) {
        if (!k.includes("Index") && !k.includes("Thumb") && !k.includes("Middle")) continue;
        expect(angleBetween(settled[k]!, at(ms)[k]!), `${k}@${ms}`).toBeLessThan(1e-6);
      }
    }
  });

  it("damps traced-letter motion when a cue forces very short letters (no jitter)", () => {
    const swingOf = (durationMs: number) => {
      // "AJ": the J's twist is traced during its hold.
      const a = fingerspellFrame("AJ", 0.6, "right", { durationMs }).pose.bones.rightHand!;
      const b = fingerspellFrame("AJ", 0.99, "right", { durationMs }).pose.bones.rightHand!;
      return angleBetween(a, b);
    };
    const relaxed = swingOf(800);
    const tight = swingOf(160);
    expect(tight).toBeLessThan(relaxed * 0.6);
    expect(tight).toBeGreaterThan(0); // still traced, just smaller
  });

  it("keeps the scheduler's fingerspelling continuous at tight timing (80 ms per letter)", () => {
    const s = new MotionScheduler({ clips: { getClip: () => undefined }, breathing: false });
    s.addScore({
      version: "1.0",
      language: "ASL",
      cue_id: "fs",
      cue_start_ms: 1000,
      cue_end_ms: 1800,
      source_text: "jazz",
      clauses: [
        {
          non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5, mouth_morpheme: "neutral" },
          tokens: [{ kind: "fingerspell", text: "JAZZQUIZ", start_ms: 1000, end_ms: 1640, locus: "center", dominant_hand: "right" }],
        },
      ],
    } as never);
    let prev = s.sample(995).bones;
    let worst = 0;
    for (let t = 1000; t <= 1640; t += 5) {
      const b = s.sample(t).bones;
      for (const k of ["rightUpperArm", "rightHand"]) worst = Math.max(worst, angleBetween(prev[k]!, b[k]!) * 200);
      prev = b;
    }
    expect(worst).toBeLessThan(18); // rad/s on wrist/arm: Track B's QC limit (fingers are light and may move faster)
  });
});
