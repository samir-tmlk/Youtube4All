import { describe, expect, it } from "vitest";
import { fingerspellFrame, letterBones, normalizeFingerspellText } from "@/core/engine/fingerspeller";
import { HAND } from "@/core/engine/handModel";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { palmPosition, torsoPenetration, worldTransform } from "@/core/engine/kinematics";
import { angleBetween, rotateVec } from "@/core/math/quat";

const ALPHANUM = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"];

describe("ASL fingerspeller", () => {
  it("produces 15 finger joints with unit quaternions for every handshape", () => {
    for (const ch of ALPHANUM) {
      const bones = letterBones(ch);
      expect(Object.keys(bones)).toHaveLength(15);
      for (const q of Object.values(bones)) expect(Math.hypot(...q)).toBeCloseTo(1, 9);
    }
  });

  it("gives visually distinct handshapes to minimal pairs", () => {
    const diff = (a: string, b: string) => {
      const A = letterBones(a);
      const B = letterBones(b);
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

  /** Where a fingertip is (m); +X is the signer's left. */
  const tipAt = (text: string, p: number, finger: "Index" | "Little") => {
    const { bones } = fingerspellFrame(text, p).pose;
    const hand = worldTransform("rightHand", bones);
    const reach = HAND[finger].base[0] - HAND[finger].lengths.reduce((a, b) => a + b, 0);
    const [x, y, z] = rotateVec(hand.rotation, [reach, HAND[finger].base[1], HAND[finger].base[2]]);
    return { x: hand.position[0] + x, y: hand.position[1] + y, z: hand.position[2] + z };
  };

  it("draws Z as the signer writes it: right, down to the left, right", () => {
    const at = (p: number) => tipAt("Z", p, "Index");
    const path = Array.from({ length: 101 }, (_, i) => at(i / 100));
    const turns = path.filter((q, i) => i > 0 && i < 100 && (q.x - path[i - 1]!.x) * (path[i + 1]!.x - q.x) < 0);
    expect(turns).toHaveLength(2);
    const [start, end] = [path[0]!, path[100]!];
    expect(start.x - turns[0]!.x).toBeGreaterThan(0.08);
    expect(turns[1]!.x - turns[0]!.x).toBeGreaterThan(0.08);
    expect(turns[0]!.y - turns[1]!.y).toBeGreaterThan(0.04);
    expect(turns[1]!.x - end.x).toBeGreaterThan(0.08);
  });

  it("draws J with the little finger: down, then a hook to the signer's left and up", () => {
    const path = Array.from({ length: 101 }, (_, i) => tipAt("J", i / 100, "Little"));
    const low = path.reduce((a, b) => (b.y < a.y ? b : a));
    expect(path[0]!.y - low.y).toBeGreaterThan(0.05);
    expect(path[100]!.x - path[0]!.x).toBeGreaterThan(0.05);
    expect(path[100]!.y - low.y).toBeGreaterThan(0.02);
  });

  it("holds each letter the way signers do", () => {
    const facing = (ch: string) => {
      const { rotation } = worldTransform("rightHand", fingerspellFrame(ch, 0.5).pose.bones);
      return { fingers: rotateVec(rotation, [-1, 0, 0]), palm: rotateVec(rotation, [0, -1, 0]) };
    };
    for (const ch of "ABDEFIKLMNRSTUVWXY6789") {
      expect(facing(ch).palm[2], `${ch}: palm to the viewer`).toBeGreaterThan(0.85);
      expect(facing(ch).fingers[1], `${ch}: fingers up`).toBeGreaterThan(0.85);
    }
    for (const ch of "GH") {
      expect(facing(ch).fingers[0], `${ch}: fingers to the side`).toBeGreaterThan(0.7);
      expect(facing(ch).palm[2], `${ch}: palm in`).toBeLessThan(-0.6);
    }
    expect(facing("P").palm[1], "P: palm down").toBeLessThan(-0.85);
    expect(facing("Q").fingers[1], "Q: fingers down").toBeLessThan(-0.6);
    for (const ch of "12345") expect(facing(ch).palm[2], `${ch}: palm to the signer`).toBeLessThan(-0.7);
  });

  it("does not strain the wrist", () => {
    for (const ch of ALPHANUM) {
      for (const p of [0, 0.3, 0.6, 1]) {
        const along = rotateVec(fingerspellFrame(ch, p).pose.bones.rightHand!, [-1, 0, 0]);
        expect((Math.acos(-along[0]) * 180) / Math.PI, `${ch}@${p}`).toBeLessThan(72);
      }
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

  it("shows each letter clearly for a moment, yet keeps moving in between", () => {
    const word = "YOUTUBE";
    const durationMs = word.length * 300;
    const away = (ms: number, ch: string) => {
      const bones = fingerspellFrame(word, ms / durationMs, "right", { durationMs }).pose.bones;
      return Math.max(...Object.entries(letterBones(ch)).map(([k, q]) => angleBetween(q, bones[k]!)));
    };
    for (const [i, ch] of [...word].entries()) {
      let clear = 0;
      for (let ms = 0; ms < durationMs; ms += 5) {
        if (fingerspellFrame(word, ms / durationMs, "right", { durationMs }).letterIndex === i && away(ms, ch) < 0.12) clear += 5;
      }
      expect(clear, ch).toBeGreaterThanOrEqual(80);
      if (i > 0 && i < word.length - 1) expect(clear, ch).toBeLessThanOrEqual(200);
    }
  });

  it("starts forming a letter before its turn", () => {
    const at = (ms: number) => fingerspellFrame("AB", ms / 600, "right", { durationMs: 600 });
    const turn = Array.from({ length: 600 }, (_, ms) => ms).find((ms) => at(ms).letter === "B")!;
    expect(angleBetween(at(turn - 1).pose.bones.rightIndexProximal!, letterBones("A").rightIndexProximal!)).toBeGreaterThan(0.1);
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
