/**
 * Plays every sign of the pack on the realistic avatar and checks that the skin under the
 * shirt stays under it. Skin is kept only near the hems, where it can be seen through the
 * opening; if shirt and skin follow the arm joints differently, it shows through there.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { resolveStroke } from "@/core/engine/stroke";
import { AVATARS } from "./helpers/avatars";
import { SkinnedMeshes } from "./helpers/skinnedMeshes";

const PACK = resolve(__dirname, "../../../packs/asl-starter");
const STEP_MS = 100;
/** Skin closer than this to the shirt at rest counts as covered by it. */
const COVER_M = 0.04;
/** Above the waist: the trousers are not checked here. */
const ABOVE_M = 1.0;
/** How far skin may come out before it shows. */
const VISIBLE_M = 0.002;

const signs = (JSON.parse(readFileSync(resolve(PACK, "manifest.json"), "utf8")) as { signs: { sign_id: string; clip_path: string }[] }).signs;

/** Skin vertex -> the shirt vertex covering it at rest, or -1. */
function coveredSkin(body: SkinnedMeshes): Int32Array {
  const skin = body.skin("skin").position;
  const { position: cloth, normal } = body.skin("outfit");
  const cover = new Int32Array(skin.length / 3).fill(-1);
  for (let s = 0; s < cover.length; s++) {
    if (skin[3 * s + 1]! < ABOVE_M) continue;
    let best = COVER_M * COVER_M;
    for (let c = 0; c < cloth.length / 3; c++) {
      const d = (cloth[3 * c]! - skin[3 * s]!) ** 2 + (cloth[3 * c + 1]! - skin[3 * s + 1]!) ** 2 + (cloth[3 * c + 2]! - skin[3 * s + 2]!) ** 2;
      if (d < best) [best, cover[s]] = [d, c];
    }
    if (cover[s]! >= 0 && outside(skin, s, cloth, normal, cover[s]!) >= 0) cover[s] = -1;
  }
  return cover;
}

/** How far skin vertex `s` is on the outer side of shirt vertex `c` (negative: under it). */
function outside(skin: Float32Array, s: number, cloth: Float32Array, normal: Float32Array, c: number): number {
  let d = 0;
  for (let k = 0; k < 3; k++) d += (skin[3 * s + k]! - cloth[3 * c + k]!) * normal[3 * c + k]!;
  return d;
}

describe.each(AVATARS)("sleeves on the realistic avatar $id", ({ path }) => {
  it("keep the skin under them in every sign", { timeout: 120_000 }, () => {
    const body = new SkinnedMeshes(path);
    const cover = coveredSkin(body);
    expect(cover.filter((c) => c >= 0).length, "skin near the hems").toBeGreaterThan(100);
    const worst = { depth: 0, at: "" };
    for (const { sign_id: id, clip_path } of signs) {
      const clip = JSON.parse(readFileSync(resolve(PACK, clip_path), "utf8")) as SignClip;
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
            tokens: [{ kind: "sign", sign_id: id, start_ms: 1000, end_ms: end, locus: "center", dominant_hand: clip.anchor_hand ?? "right" }],
          },
        ],
      });
      for (let t = 700; t <= end + 300; t += STEP_MS) {
        body.pose(scheduler.sample(t));
        const skin = body.skin("skin").position;
        const { position: cloth, normal } = body.skin("outfit");
        cover.forEach((c, s) => {
          if (c < 0) return;
          const depth = outside(skin, s, cloth, normal, c);
          if (depth > worst.depth) Object.assign(worst, { depth, at: `${id} at ${t} ms` });
        });
      }
    }
    expect(worst.depth, `skin out of a sleeve in ${worst.at}`).toBeLessThan(VISIBLE_M);
  });
});
