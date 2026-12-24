import { describe, expect, it } from "vitest";
import { Vector3 } from "three";
import { ALPHABET } from "@/core/engine/alphabet";
import { betweenLetters, letterBones } from "@/core/engine/fingerspeller";
import { HAND, handOverlap, handSegments } from "@/core/engine/handModel";
import { LETTERS } from "../scripts/alphabet/letters";
import { goalErrors } from "../scripts/alphabet/solve";
import { AvatarBody } from "./helpers/avatarBody";
import { AVATARS } from "./helpers/avatars";

const ALL = Object.keys(LETTERS);

describe("hand model and manual alphabet", () => {
  it.each(AVATARS)("has the joints of the shipped avatar $id", ({ path }) => {
    const body = new AvatarBody(path);
    for (const ch of ["B", "S", "Y"]) {
      const bones = letterBones(ch);
      body.pose({ bones, expressions: {} });
      const tips = body.fingertips("right").map((p) => body.rig.getBone("rightHand")!.worldToLocal(p));
      const ends = handSegments(bones).filter((s) => s.joint === 2).map((s) => new Vector3(...s.line[1]));
      ends.forEach((p, i) => expect(p.distanceTo(tips[i]!), `${ch} finger ${i}`).toBeLessThan(0.0005));
    }
    expect(Object.keys(HAND)).toHaveLength(5);
  });

  it("covers A to Z and 0 to 9", () => {
    expect(Object.keys(ALPHABET).sort()).toEqual([..."0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"]);
  });

  it("makes the contacts each letter is recognised by", () => {
    for (const ch of ALL) {
      const segments = handSegments(letterBones(ch));
      for (const goal of LETTERS[ch]!.goals) {
        if (!("touch" in goal || "pinch" in goal)) continue;
        // The first value is the distance between the two skins (mm). Neighbouring fingertips may just be close.
        const thumb = JSON.stringify(goal).includes("Thumb");
        expect(Math.abs(goalErrors(goal, segments)[0]!), `${ch} ${JSON.stringify(goal)}`).toBeLessThan(thumb ? 2.5 : 5);
      }
    }
  });

  it("never puts a finger inside another", () => {
    for (const ch of ALL) expect(handOverlap(letterBones(ch)).depth, ch).toBeLessThan(0.002);
  });

  it("keeps fingers apart on the way from any letter to any other", () => {
    const bad: string[] = [];
    for (const a of ALL) {
      for (const b of ALL) {
        for (let t = 0.05; t < 1; t += 0.05) {
          const { depth, parts } = handOverlap(betweenLetters(a, b, t));
          if (depth > 0.007) bad.push(`${a}${b} ${t.toFixed(2)} ${(depth * 1000).toFixed(1)} mm ${parts}`);
        }
      }
    }
    expect(bad).toEqual([]);
  });
});
