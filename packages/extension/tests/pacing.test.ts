import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import { naturalPace } from "@/core/engine/pacing";
import { resolveStroke } from "@/core/engine/stroke";

const clip = JSON.parse(readFileSync(resolve(__dirname, "../../../packs/asl-starter/clips/HELLO.signclip.json"), "utf8")) as SignClip;
const stroke = resolveStroke(clip);
const natural = Math.max(420, stroke.end - stroke.start);

function score(signMs: number): SignScore {
  const token = (start_ms: number) => ({ kind: "sign", sign_id: "HELLO", start_ms, end_ms: start_ms + signMs, locus: "center" });
  return {
    version: "1.0",
    language: "ASL",
    cue_id: "c",
    cue_start_ms: 7000,
    cue_end_ms: 7100 + 2 * signMs,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 1 },
        tokens: [token(7000), token(7100 + signMs)],
      },
    ],
  } as SignScore;
}

describe("natural pace", () => {
  it("plays stretched signs at nearly natural speed and leaves the rest of the caption silent", () => {
    const tokens = naturalPace(score(4 * natural), () => clip).clauses[0]!.tokens;
    expect(tokens[0]!.start_ms).toBe(7000);
    for (const t of tokens) {
      expect(t.end_ms - t.start_ms).toBeGreaterThan(natural);
      expect(t.end_ms - t.start_ms).toBeLessThan(1.2 * natural);
    }
    expect(tokens[1]!.start_ms).toBeGreaterThan(tokens[0]!.end_ms);
  });

  it("leaves scores alone that are tight on time", () => {
    const tight = score(0.8 * natural);
    expect(naturalPace(tight, () => clip)).toBe(tight);
  });
});
