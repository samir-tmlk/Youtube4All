import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { capture, soloScore } from "@/capture/performance";
import { palmPosition } from "@/core/engine/kinematics";
import { paceTrack } from "@/core/engine/pacing";
import { vLength, vSub } from "@/core/math/quat";

const PACK = join(import.meta.dirname, "../../../packs/asl-starter");
const clip = (id: string) => JSON.parse(readFileSync(join(PACK, `clips/${id}.signclip.json`), "utf8")) as SignClip;
const clips = new Map(["HELLO", "WATER"].map((id) => [id, clip(id)]));
const getClip = (id: string) => clips.get(id);
const FPS = 30;

function score(cueId: string, start: number, end: number, tokens: SignScore["clauses"][number]["tokens"]): SignScore {
  const { non_manual } = soloScore(clips.get("HELLO")!).clauses[0]!;
  return {
    version: "1.0",
    language: "ASL",
    cue_id: cueId,
    cue_start_ms: start,
    cue_end_ms: end,
    source_text: "",
    clauses: [{ non_manual, tokens }],
  };
}
const sign = (sign_id: string, start_ms: number, end_ms: number) =>
  ({ kind: "sign", sign_id, start_ms, end_ms, locus: "center", dominant_hand: "right" }) as const;

describe("avatar capture", () => {
  it("records one sign at the overlay pace, from rest to rest", () => {
    for (const c of clips.values()) {
      const paced = paceTrack([soloScore(c)], getClip)[0]!.clauses[0]!.tokens[0]!;
      const v = capture([soloScore(c)], getClip, FPS);
      const [token] = v.tokens;
      expect(v.tokens).toHaveLength(1);
      expect(token).toMatchObject({ kind: "sign", sign_id: c.sign_id });
      expect(token!.end_ms - token!.start_ms).toBe(paced.end_ms - paced.start_ms);
      expect(v.durationMs).toBe(Math.round((v.frames * 1000) / FPS));

      const palm = (frame: number) => palmPosition("right", v.sample(frame).bones);
      const middle = Math.round(((token!.start_ms + token!.end_ms) / 2 / 1000) * FPS);
      expect(vLength(vSub(palm(0), palm(v.frames - 1)))).toBeLessThan(0.03);
      expect(vLength(vSub(palm(0), palm(middle)))).toBeGreaterThan(0.2);
    }
  });

  it("gives the times of a performance from the first video frame, across cues", () => {
    const v = capture(
      [
        score("b", 62_000, 63_000, [sign("WATER", 62_000, 62_500)]),
        score("a", 60_000, 61_500, [sign("HELLO", 60_000, 60_700), { kind: "fingerspell", text: "SAM", start_ms: 60_800, end_ms: 61_500, locus: "center" }]),
      ],
      getClip,
      FPS,
    );
    expect(v.tokens.map((t) => [t.cue_id, t.sign_id ?? t.text, t.start_ms, t.end_ms])).toEqual([
      ["a", "HELLO", 700, 1352],
      ["a", "SAM", 1417, 2299],
      ["b", "WATER", 2700, 3365],
    ]);
    expect(v.durationMs).toBeGreaterThanOrEqual(3365 + 900);
  });

  it("reports what the video shows: the overlay's pace, and spelling for a sign without a clip", () => {
    const long = capture([score("a", 0, 9000, [sign("HELLO", 0, 9000)])], getClip, FPS);
    expect(long.tokens[0]!.end_ms - long.tokens[0]!.start_ms).toBeLessThan(2500);
    const missing = capture([score("a", 0, 1200, [sign("NOPE", 0, 1200)])], getClip, FPS);
    expect(missing.tokens[0]).toMatchObject({ kind: "fingerspell", text: "NOPE" });
    expect(missing.tokens[0]).not.toHaveProperty("sign_id");
    expect(() => capture([score("a", 0, 500, [{ kind: "pause", start_ms: 0, end_ms: 500, locus: "center" }])], getClip, FPS)).toThrow(/Nothing/);
  });
});
