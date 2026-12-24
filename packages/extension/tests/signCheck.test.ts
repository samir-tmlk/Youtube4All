/**
 * Automatic sign check: plays every sign of the pack on the realistic avatar, with
 * the way there and back, and looks for hands that pass through each other or through the body.
 *
 * The limits are a ratchet, not a target: they hold the pack at its current
 * quality and should go down as signs and contact handling improve.
 * `npm run check:signs` prints the worst signs.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { resolveStroke } from "@/core/engine/stroke";
import { AvatarBody, type Overlap } from "./helpers/avatarBody";
import { AVATARS } from "./helpers/avatars";

const PACK = resolve(__dirname, "../../../packs/asl-starter");
const STEP_MS = 30;
/** Also covers the way from and to the waiting pose, at the sides of the body. */
const AROUND_MS = 900;
/** Skin gives way a little on contact; deeper than this looks like a collision. */
const VISIBLE_M = 0.01;
/** Signs with a visible collision in the 291-sign pack of 2026-12-18. */
const MAX_SIGNS = { hands: 1, body: 0, legs: 0 } as const;

interface Finding extends Overlap {
  id: string;
  ms: number;
}

type Findings = Record<"hands" | "body" | "legs", Finding[]>;

const signs = (JSON.parse(readFileSync(resolve(PACK, "manifest.json"), "utf8")) as { signs: { sign_id: string; clip_path: string }[] }).signs;

function check(avatar: string): Findings {
  const body = new AvatarBody(avatar);
  const found: Findings = { hands: [], body: [], legs: [] };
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
    const worst = { hands: { id, ms: 0, depth: 0, parts: "" }, body: { id, ms: 0, depth: 0, parts: "" }, legs: { id, ms: 0, depth: 0, parts: "" } };
    for (let t = 1000 - AROUND_MS; t <= end + AROUND_MS; t += STEP_MS) {
      body.pose(scheduler.sample(t));
      for (const [kind, overlap] of [["hands", body.handsOverlap()], ["body", body.bodyOverlap()], ["legs", body.legOverlap()]] as const) {
        if (overlap.depth > VISIBLE_M) worst[kind].ms += STEP_MS;
        if (overlap.depth > worst[kind].depth) Object.assign(worst[kind], overlap);
      }
    }
    if (worst.hands.ms) found.hands.push(worst.hands);
    if (worst.body.ms) found.body.push(worst.body);
    if (worst.legs.ms) found.legs.push(worst.legs);
  }
  for (const list of Object.values(found)) list.sort((a, b) => b.depth - a.depth);
  return found;
}

describe.each(AVATARS)("sign check on the realistic avatar $id", ({ id, path }) => {
  it("keeps hands out of each other and out of the body", { timeout: 120_000 }, () => {
    const found = check(path);
    if (process.env.SIGN_REPORT) {
      for (const [kind, list] of Object.entries(found)) {
        console.log(`\n${id}, ${kind}: ${list.length} of ${signs.length} signs`);
        for (const f of list) console.log(`  ${f.id.padEnd(14)} ${(f.depth * 100).toFixed(1)} cm, ${f.ms} ms, ${f.parts}`);
      }
    }
    expect(found.hands.length, "hands through each other").toBeLessThanOrEqual(MAX_SIGNS.hands);
    expect(found.body.length, "hands through the body").toBeLessThanOrEqual(MAX_SIGNS.body);
    expect(found.legs.length, "hands through the legs").toBeLessThanOrEqual(MAX_SIGNS.legs);
  });
});
