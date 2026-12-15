import { describe, expect, it } from "vitest";
import type { CaptionCue, SignScore } from "@youtube4all/sign-dsl";
import { FIXTURE_MANIFEST, FIXTURE_REQUEST, FIXTURE_SCORE, FIXTURE_HELLO_CLIP } from "@/core/mock/fixtures";
import { mockClipLibrary } from "@/core/mock/mockClips";
import { glossifyCue, mockStreamTranslate, mockTranslateCue } from "@/core/mock/mockTranslator";
import { schemaErrors } from "./helpers/contracts";

/** Contract "Timing & Fallback Invariants" (docs/API_CONTRACT.md). */
function assertInvariants(score: SignScore): void {
  expect(schemaErrors("score", score)).toEqual([]);
  const ids = new Set(FIXTURE_MANIFEST.signs.map((s) => s.sign_id));
  let lastEnd = -Infinity;
  for (const clause of score.clauses) {
    for (const tok of clause.tokens) {
      expect(tok.start_ms).toBeGreaterThanOrEqual(score.cue_start_ms);
      expect(tok.end_ms).toBeGreaterThan(tok.start_ms);
      expect(tok.end_ms).toBeLessThanOrEqual(score.cue_end_ms);
      expect(tok.start_ms).toBeGreaterThanOrEqual(lastEnd);
      lastEnd = tok.end_ms;
      if (tok.kind === "sign") expect(ids.has(tok.sign_id)).toBe(true);
    }
  }
}

const cue = (text: string, start = 0, end = 4000): CaptionCue => ({ cue_id: `c-${start}`, start_ms: start, end_ms: end, text });

describe("frozen fixtures", () => {
  it("validate against the frozen JSON Schemas", () => {
    expect(schemaErrors("score", FIXTURE_SCORE)).toEqual([]);
    expect(schemaErrors("clip", FIXTURE_HELLO_CLIP)).toEqual([]);
    expect(schemaErrors("manifest", FIXTURE_MANIFEST)).toEqual([]);
  });

  it("every mock clip (fixture + procedural placeholders) is schema-valid and unit-normalized", () => {
    for (const [id, clip] of mockClipLibrary()) {
      expect(schemaErrors("clip", clip), id).toEqual([]);
      for (const track of Object.values(clip.bone_tracks)) {
        for (const k of track) expect(Math.abs(Math.hypot(...k.q) - 1)).toBeLessThan(0.02);
      }
    }
    // Every lexical sign of the fixture manifest is playable in mock mode.
    for (const s of FIXTURE_MANIFEST.signs) expect(mockClipLibrary().has(s.sign_id), s.sign_id).toBe(true);
  });
});

describe("mock translator", () => {
  it("returns the golden SignScore verbatim for the golden request", () => {
    expect(mockTranslateCue(FIXTURE_REQUEST.cues[0]!, FIXTURE_REQUEST)).toEqual(FIXTURE_SCORE);
  });

  it("glossifies arbitrary captions into contract-valid scores", () => {
    for (const text of [
      "Hello! Do you want to build this project?",
      "I don't want 42 cookies.",
      "Where is the library?",
      "Hi",
      "[Music]",
      "Supercalifragilisticexpialidocious is a very long word indeed, said the narrator quickly.",
    ]) {
      assertInvariants(glossifyCue(cue(text, 1000, 3800)));
    }
  });

  it("maps aliases to signs, drops articles and fingerspells unknown words", () => {
    const score = glossifyCue(cue("Hey, do you want the cake?"));
    const glosses = score.clauses.flatMap((c) => c.tokens.map((t) => (t.kind === "sign" ? t.sign_id : t.kind === "fingerspell" ? `#${t.text}` : "-")));
    expect(glosses).toEqual(["HELLO", "YOU", "WANT", "#CAKE"]);
    const you = score.clauses[0]!.tokens[1]!;
    expect(you.locus).toBe("addressee");
  });

  it("derives non-manual markers from punctuation and negation", () => {
    const [q] = glossifyCue(cue("Do you want cake?")).clauses;
    expect(q!.non_manual).toMatchObject({ sentence_type: "polar_question", eyebrows: "raised" });
    const [wh] = glossifyCue(cue("Where is the library?")).clauses;
    expect(wh!.non_manual).toMatchObject({ sentence_type: "wh_question", eyebrows: "furrowed" });
    const [neg] = glossifyCue(cue("I don't want cake.")).clauses;
    expect(neg!.non_manual).toMatchObject({ negation: true, head_motion: "shake" });
    const [ex] = glossifyCue(cue("Hello!")).clauses;
    expect(ex!.non_manual.sentence_type).toBe("exclamation");
  });

  it("drops trailing words rather than exceeding 2x signing speed in short cues", () => {
    const score = glossifyCue(cue("Extraordinary unbelievable phenomenal adventures await everybody", 0, 1500));
    assertInvariants(score);
    for (const t of score.clauses.flatMap((c) => c.tokens)) expect(t.speed_scale ?? 1).toBeLessThanOrEqual(2);
  });

  it("emits a schema-valid pause score when nothing is signable", () => {
    const score = glossifyCue(cue("[Applause]", 0, 1200));
    expect(score.clauses[0]!.tokens[0]!.kind).toBe("pause");
    assertInvariants(score);
  });

  it("streams scores in chronological order followed by done, and honors aborts", async () => {
    const seen: string[] = [];
    const done = await mockStreamTranslate(
      { ...FIXTURE_REQUEST, cues: [cue("second", 5000, 6000), cue("first", 1000, 2000)] },
      { onScore: (s) => seen.push(s.source_text), onDone: () => seen.push("done") },
      { latencyMs: 0 },
    );
    expect(seen).toEqual(["first", "second", "done"]);
    expect(done.translated_count).toBe(2);

    const ctrl = new AbortController();
    ctrl.abort();
    await expect(mockStreamTranslate(FIXTURE_REQUEST, { onScore: () => undefined }, { signal: ctrl.signal })).rejects.toThrow(/Abort/);
  });

  it("reports an UNKNOWN_PACK error event for packs mock mode does not serve", async () => {
    const codes: string[] = [];
    await mockStreamTranslate({ ...FIXTURE_REQUEST, pack_id: "lsf-starter" }, { onScore: () => undefined, onError: (e) => codes.push(e.code) }, { latencyMs: 0 });
    expect(codes).toEqual(["UNKNOWN_PACK"]);
  });
});
