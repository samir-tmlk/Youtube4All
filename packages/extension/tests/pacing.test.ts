import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip, SignScore, SignToken } from "@youtube4all/sign-dsl";
import { describe, expect, it } from "vitest";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { LAG_MS, MAX_LAG_MS, MAX_SPEED, SENTENCE_REST_MS, TrackPacer, naturalMs, paceScore, paceTrack } from "@/core/engine/pacing";

const load = (id: string) =>
  JSON.parse(readFileSync(resolve(__dirname, `../../../packs/asl-starter/clips/${id}.signclip.json`), "utf8")) as SignClip;
const clips = new Map(["HELLO", "FOR", "MOM"].map((id) => [id, load(id)]));
const getClip = (id: string) => clips.get(id);

const sign = (sign_id: string, start_ms: number, end_ms: number): SignToken =>
  ({ kind: "sign", sign_id, start_ms, end_ms, locus: "center", dominant_hand: "right" }) as SignToken;

/** A caption spoken from `start` to `end`, its signs spread evenly over it as the translator does. */
function cue(id: string, start: number, end: number, signs: string[]): SignScore {
  const step = (end - start) / signs.length;
  return {
    version: "1.0",
    language: "ASL",
    cue_id: id,
    cue_start_ms: start,
    cue_end_ms: end,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
        tokens: signs.map((s, i) => sign(s, Math.round(start + i * step), Math.round(start + (i + 1) * step - 65))),
      },
    ],
  } as SignScore;
}

const tokens = (s: SignScore) => s.clauses.flatMap((c) => c.tokens);
const speed = (t: SignToken) => naturalMs(t, getClip) / (t.end_ms - t.start_ms);
const hello = naturalMs(sign("HELLO", 0, 1), getClip);

describe("pacing", () => {
  const gap = (left: SignScore, right: SignScore) => tokens(right)[0]!.start_ms - tokens(left).at(-1)!.end_ms;

  it("holds at sentence ends and across silence, but not at mid-sentence caption cuts", () => {
    const first = cue("a", 0, 400, ["HELLO"]);
    for (const [text, start, expected] of [
      ["Hello.", 400, 365], ["Hello?", 400, 365], ["“Hello!” ", 400, 365],
      ["to wash your hands with", 400, 65], ["hello", 699, 65], ["hello", 700, 365],
    ] as const) {
      const [a, b] = paceTrack([{ ...first, source_text: text }, cue("b", start, 3000, ["MOM"])], getClip);
      expect(gap(a!, b!)).toBe(expected);
    }
    const [, later] = paceTrack([first, cue("b", 2000, 3000, ["MOM"])], getClip);
    expect(tokens(later!)[0]!.start_ms).toBe(2000);
  });

  it("inserts internal rests only when the text and clause split agree", () => {
    const s = cue("a", 0, 4000, ["HELLO", "MOM"]);
    const clauses = tokens(s).map((token) => ({ ...s.clauses[0]!, tokens: [token] }));
    for (const [source_text, expected] of [["Hello! Mom?", 365], ["Hello, Mom!", 65]] as const) {
      const [a, b] = tokens(paceScore({ ...s, source_text, clauses }, null, getClip).score);
      expect(b!.start_ms - a!.end_ms).toBe(expected);
    }
  });

  it("drops optional words before the rest and the rest before content", () => {
    const prev = { ...cue("a", 0, 500, ["MOM"]), source_text: "Mom!" };
    const next = cue("b", 500, 1000, ["FOR", "HELLO"]);
    const moderate = paceScore(next, 2200, getClip, prev);
    expect(tokens(moderate.score)).toMatchObject([{ sign_id: "HELLO", start_ms: 2565 }]);
    const heavy = paceScore(next, 6300, getClip, prev);
    expect(tokens(heavy.score)).toMatchObject([{ sign_id: "HELLO", start_ms: 6365 }]);
    expect(heavy.end).toBeLessThanOrEqual(next.cue_end_ms + MAX_LAG_MS);
  });

  it("reconstructs rests after a seek and when punctuation arrives late", () => {
    const a = { ...cue("a", 0, 600, ["HELLO"]), source_text: "Hello." };
    const b = cue("b", 600, 1600, ["MOM"]);
    const c = cue("c", 2000, 3100, ["HELLO"]);
    const pacer = new TrackPacer(getClip);
    const expected = paceTrack([a, b, c], getClip);
    for (const order of [[c, b, a], [b, a, c]]) {
      pacer.clear();
      for (const score of order) pacer.add(score);
      expect(pacer.scores()).toEqual(expected);
    }
  });

  it("holds the actual arms still before starting the next transition", () => {
    const scheduler = new MotionScheduler({ clips: { getClip }, breathing: false, bodyLanguage: false });
    const track = paceTrack([
      { ...cue("a", 0, 600, ["HELLO"]), source_text: "Hello!" },
      cue("b", 600, 3000, ["MOM"]),
    ], getClip);
    for (const s of track) scheduler.addScore(s);
    const end = tokens(track[0]!)[0]!.end_ms;
    const arm = (t: number) => scheduler.sample(t).bones.rightLowerArm;
    expect(arm(end + SENTENCE_REST_MS - 1)).toEqual(arm(end));
    expect(arm(end + SENTENCE_REST_MS + 120)).not.toEqual(arm(end));
  });

  it("plays signs at their natural speed and then rests, when a caption leaves time", () => {
    const { score } = paceScore(cue("c", 7000, 7000 + 6 * hello, ["HELLO", "HELLO"]), null, getClip);
    const [a, b] = tokens(score);
    expect(a!.start_ms).toBe(7000);
    for (const t of [a!, b!]) expect(speed(t)).toBeCloseTo(1, 2);
    expect(b!.end_ms).toBeLessThan(7000 + 3 * hello);
  });

  it("never signs before the words are said, nor over the previous caption's signs", () => {
    const paced = paceTrack([cue("b", 1000, 1400, ["MOM"]), cue("a", 0, 900, ["HELLO", "HELLO"])], getClip);
    expect(paced.map((s) => s.cue_id)).toEqual(["a", "b"]);
    const [a, b] = paced.map(tokens);
    expect(b![0]!.start_ms).toBeGreaterThan(a!.at(-1)!.end_ms);
    expect(b![0]!.start_ms).toBeGreaterThanOrEqual(1000);
  });

  it("keeps a steady speed through short, dense captions, running a little behind", () => {
    // Back-to-back captions that need the signs about 1.11x faster than natural (with the gaps).
    const scores = Array.from({ length: 16 }, (_, i) => cue(`c${i}`, i * 2 * hello, (i + 1) * 2 * hello, ["HELLO", "HELLO"]));
    const paced = paceTrack(scores, getClip);
    const speeds = paced.flatMap(tokens).map(speed);
    expect(speeds).toHaveLength(32);
    for (const v of speeds) expect(v).toBeLessThanOrEqual(MAX_SPEED + 0.01);
    // It eases into the faster pace instead of jumping between captions.
    for (let i = 1; i < speeds.length; i++) expect(Math.abs(speeds[i]! - speeds[i - 1]!)).toBeLessThan(0.2);
    paced.forEach((s, i) => expect(tokens(s).at(-1)!.end_ms - scores[i]!.cue_end_ms).toBeLessThanOrEqual(LAG_MS + 1));
  });

  it("leaves out function signs before content signs, and never rushes past the readable limit", () => {
    // The previous caption's signs end at 2.4 s: this one starts 2.5 s behind its words.
    const tight = cue("c", 0, 500, ["MOM", "FOR", "MOM", "HELLO"]);
    const kept = tokens(paceScore(tight, 2400, getClip).score);
    expect(kept.map((t) => (t as { sign_id: string }).sign_id)).not.toContain("FOR");
    expect(kept.map((t) => (t as { sign_id: string }).sign_id)).toContain("HELLO");
    for (const t of kept) expect(speed(t)).toBeLessThanOrEqual(MAX_SPEED + 0.01);
  });

  it("leaves out short spelled words first and keeps names, numbers and content below the ceiling", () => {
    const spell = (text: string): SignToken =>
      ({ kind: "fingerspell", text, start_ms: 0, end_ms: 400, locus: "right_near", dominant_hand: "right" }) as SignToken;
    const base = cue("c", 0, 400, ["HELLO"]);
    const words = ["ALEXANDRA", "LET", "RECIPE", "7", "WHEN"];
    const dense: SignScore = {
      ...base,
      source_text: "Hello Alexandra let recipe 7 when",
      clauses: [{ ...base.clauses[0]!, tokens: [...tokens(base), ...words.map(spell)] }],
    };
    const kept = (s: SignScore) => tokens(paceScore(s, 2400, getClip).score).map((t) => (t.kind === "fingerspell" ? t.text : t.kind === "sign" ? t.sign_id : "pause"));
    const out = kept(dense);
    expect(out).toEqual(expect.arrayContaining(["HELLO", "ALEXANDRA", "7"]));
    expect(out).not.toContain("LET");
    expect(out).not.toContain("WHEN");
    if (!out.includes("RECIPE")) expect(out).not.toContain("LET");
    // Survivors keep the caption's order.
    expect(out).toEqual(["HELLO", ...words].filter((w) => out.includes(w)));
    // In an all-caps caption capitals say nothing: the long word can go too.
    expect(kept({ ...dense, source_text: "HELLO ALEXANDRA LET RECIPE 7 WHEN" })).not.toContain("ALEXANDRA");
  });

  it("never leaves out flagged names and plays them at natural speed, even in lowercase captions", () => {
    const spell = (text: string, is_name = false): SignToken =>
      ({ kind: "fingerspell", text, start_ms: 0, end_ms: 400, locus: "right_near", dominant_hand: "right", ...(is_name ? { is_name } : {}) }) as SignToken;
    const base = cue("c", 0, 1200, ["HELLO", "MOM", "HELLO"]);
    const flagged: SignScore = {
      ...base,
      source_text: "hello alexandra mom let recipe when hello",
      clauses: [{ ...base.clauses[0]!, tokens: [...tokens(base).slice(0, 1), spell("ALEXANDRA", true), ...tokens(base).slice(1, 2), spell("LET"), spell("RECIPE"), spell("WHEN"), ...tokens(base).slice(2)] }],
    };
    const out = tokens(paceScore(flagged, 2400, getClip).score);
    const name = out.find((t) => t.kind === "fingerspell" && t.text === "ALEXANDRA");
    expect(name).toBeDefined();
    expect(name!.end_ms - name!.start_ms).toBeCloseTo(naturalMs(name!, getClip), -1);
    // The others caught up instead: something was left out or sped up.
    const others = out.filter((t) => t !== name);
    expect(others.length < 6 || others.some((t) => speed(t) > 1.05)).toBe(true);
    // Without the flag, the same lowercase name is just a long spelled word and can go.
    const unflagged = { ...flagged, clauses: [{ ...flagged.clauses[0]!, tokens: tokens(flagged).map((t) => ({ ...t, is_name: undefined })) }] };
    const heavy = { ...unflagged, clauses: [{ ...unflagged.clauses[0]!, tokens: [...tokens(unflagged), ...tokens(unflagged)] }] };
    expect(tokens(paceScore(heavy, 2400, getClip).score).filter((t) => t.kind === "fingerspell" && t.text === "ALEXANDRA").length).toBeLessThan(2);
    // Flagged twice in a much denser caption: both survive.
    const heavyFlagged = { ...flagged, clauses: [{ ...flagged.clauses[0]!, tokens: [...tokens(flagged), ...tokens(flagged)] }] };
    expect(tokens(paceScore(heavyFlagged, 2400, getClip).score).filter((t) => t.kind === "fingerspell" && t.text === "ALEXANDRA")).toHaveLength(2);
  });

  it("keeps short strokes readable under sustained lag and protects repeated negations", () => {
    const ids = ["HELLO", "MOM", "NO", "NO", "NEVER", "NOT", "7", "7"];
    const dense = cue("dense", 0, 500, ids);
    const kept = tokens(paceScore(dense, 5000, () => getClip("HELLO")).score);
    expect(kept.map((t) => t.kind === "sign" && t.sign_id)).toEqual(ids.slice(2));
    for (const t of kept) expect(t.end_ms - t.start_ms).toBeGreaterThanOrEqual(600);
  });

  it("bounds dense speech and rebuilds the same schedule after a seek or late arrival", () => {
    const raw = Array.from({ length: 60 }, (_, i) =>
      cue(String(i), i * 850, (i + 1) * 850, ["HELLO", "MOM", "HELLO"]),
    );
    const paced = paceTrack(raw, getClip);
    for (const [i, s] of paced.entries()) {
      for (const t of tokens(s)) {
        expect(t.end_ms).toBeLessThanOrEqual(raw[i]!.cue_end_ms + MAX_LAG_MS);
        expect(t.end_ms - t.start_ms).toBeGreaterThanOrEqual(600);
      }
    }
    expect(paced.flatMap(tokens).length).toBeLessThan(3 * raw.length);
    const pacer = new TrackPacer(getClip);
    for (const s of [...raw].reverse()) pacer.add(s);
    expect(pacer.scores()).toEqual(paced);
    pacer.clear();
    for (const s of [...raw.slice(30), ...raw.slice(0, 30)]) pacer.add(s);
    expect(pacer.scores()).toEqual(paced);
  });

  it("skips the oldest signs first and charges no gap for a completely skipped cue", () => {
    const s = cue("c", 0, 500, ["MOM", "HELLO", "MOM"]);
    const clip = () => getClip("HELLO");
    const result = paceScore(s, 5150, clip);
    expect(tokens(result.score).map((t) => t.kind === "sign" && t.sign_id)).toEqual(["HELLO", "MOM"]);
    const skipped = paceScore(s, 6400, clip);
    expect(tokens(skipped.score)).toEqual([]);
    expect(skipped.end).toBe(6400);
    const fresh = cue("next", 8000, 10000, ["HELLO", "MOM"]);
    expect(tokens(paceScore(fresh, skipped.end, clip).score).map((t) => [t.start_ms, t.end_ms]))
      .toEqual([[8000, 8665], [8730, 9395]]);
  });

  it("allows protected tokens alone to exceed the ceiling", () => {
    const s = cue("c", 0, 500, ["HELLO", "MOM", "NOT", "NO", "NEVER", "7", "HELLO"]);
    tokens(s)[1]!.is_name = true;
    const result = paceScore(s, 6500, () => getClip("HELLO"));
    const kept = tokens(result.score);
    expect(kept.map((t) => t.kind === "sign" && t.sign_id)).toEqual(["MOM", "NOT", "NO", "NEVER", "7"]);
    expect(kept[0]!.end_ms - kept[0]!.start_ms).toBe(665);
    expect(result.end).toBeGreaterThan(s.cue_end_ms + MAX_LAG_MS);
  });

  it("gives the same timing whatever order translations arrive in, and reports what moved", () => {
    const scores = [cue("a", 0, 600, ["HELLO", "MOM"]), cue("b", 700, 1300, ["HELLO"]), cue("c", 9000, 9800, ["MOM"])];
    const pacer = new TrackPacer(getClip);
    expect(pacer.add(scores[2]!).map((s) => s.cue_id)).toEqual(["c"]);
    // Learning about the silence adds a hold to "c" without moving its start.
    const changed = pacer.add(scores[1]!);
    expect(changed.map((s) => s.cue_id)).toEqual(["b", "c"]);
    expect(tokens(changed[1]!)[0]!.start_ms).toBe(9000);
    // "a" runs over into "b", which moves; "c" is far enough to stay put.
    expect(pacer.add(scores[0]!).map((s) => s.cue_id)).toEqual(["a", "b"]);
    expect(pacer.scores()).toEqual(paceTrack(scores, getClip));
  });
});
