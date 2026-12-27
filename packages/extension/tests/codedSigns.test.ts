import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip } from "@youtube4all/sign-dsl";
import { Vector3 } from "three";
import { describe, expect, it } from "vitest";
import { capture, soloScore } from "@/capture/performance";
import { AvatarBody } from "./helpers/avatarBody";

const PACK = resolve(__dirname, "../../../packs/asl-starter");
/** Hands below this are resting or on their way there. */
const RAISED_M = 1.05;
/**
 * An elbow this close to the body's middle and not in front of the chest is behind the body: the hand looks cut off.
 * Arms that cross the chest (LOVE) have the elbow in front, in full view.
 */
const TUCKED_M = 0.165;
const IN_FRONT_M = 0.1;

describe("signs written in code", () => {
  it("keep the elbow of a raised arm out to the side, where the viewer sees the arm", () => {
    const body = new AvatarBody();
    const manifest = JSON.parse(readFileSync(resolve(PACK, "manifest.json"), "utf8")) as { signs: { clip_path: string }[] };
    const clips = manifest.signs.map((s) => JSON.parse(readFileSync(resolve(PACK, s.clip_path), "utf8")) as SignClip).filter((c) => c.source === "procedural");
    expect(clips.length).toBeGreaterThan(30);
    const tucked = new Set<string>();
    for (const clip of clips) {
      const c = capture([soloScore(clip)], () => clip, 15);
      const { start_ms, end_ms } = c.tokens[0]!;
      for (let i = Math.ceil((start_ms * 15) / 1000); i <= (end_ms * 15) / 1000; i++) {
        body.pose(c.sample(i));
        for (const side of ["right", "left"] as const) {
          const at = (bone: string) => body.rig.getBone(`${side}${bone}`)!.getWorldPosition(new Vector3());
          const elbow = at("LowerArm");
          if (at("Hand").y > RAISED_M && Math.abs(elbow.x) < TUCKED_M && elbow.z < IN_FRONT_M) tucked.add(`${clip.sign_id} ${side}`);
        }
      }
    }
    expect([...tucked]).toEqual([]);
  }, 60_000);
});
