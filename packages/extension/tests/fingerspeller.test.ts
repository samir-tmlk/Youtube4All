import { describe, expect, it } from "vitest";
import { fingerspellFrame, normalizeFingerspellText } from "@/core/engine/fingerspeller";
import { HANDSHAPES, handshapeToBones } from "@/core/engine/handshapes";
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
});
