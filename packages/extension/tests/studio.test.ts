import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { PackManifest, SignClip } from "@youtube4all/sign-dsl";
import { palmSpeeds, performFingerspelling, performSign, spellable } from "@/studio/performance";
import { Playhead } from "@/studio/playhead";
import { analyzeClip } from "@/studio/quality";
import { buildSignIndex, searchSigns } from "@/studio/signIndex";
import { niceMax } from "@/studio/speedChart";

const PACK = join(import.meta.dirname, "../../../packs/asl-starter");
const manifest = JSON.parse(readFileSync(join(PACK, "manifest.json"), "utf8")) as PackManifest;
const clips = new Map<string, SignClip>(
  manifest.signs.map((s) => [s.sign_id, JSON.parse(readFileSync(join(PACK, s.clip_path), "utf8")) as SignClip]),
);
const index = buildSignIndex(manifest, clips);

/** A mocap clip of `duration` ms whose right hand is tracked at `handTimes`. */
function mocap(duration: number, handTimes: number[], stepRad = 0): SignClip {
  return {
    version: "1.0",
    sign_id: "T",
    language: "ASL",
    fps: 30,
    duration_ms: duration,
    license: "CC-BY-4.0",
    source: "mocap_mediapipe",
    anchor_hand: "right",
    stroke: { start_ms: 0, end_ms: duration },
    bone_tracks: {
      rightHand: handTimes.map((t_ms, i) => ({ t_ms, q: [0, 0, Math.sin((i * stepRad) / 2), Math.cos((i * stepRad) / 2)] })),
    },
  };
}
const frames = (from: number, to: number) => {
  const out: number[] = [];
  for (let i = 0; (i * 1000) / 30 <= to; i++) if ((i * 1000) / 30 >= from) out.push(Math.round((i * 1000) / 30));
  return out;
};
const codes = (c: SignClip) => analyzeClip(c).issues.map((i) => `${i.level}:${i.code}`);

describe("recording checks", () => {
  it("passes a fully tracked clip of normal length", () => {
    const q = analyzeClip(mocap(1000, frames(0, 1000)));
    expect(q.tracking).toBe(1);
    expect(q.untracked).toEqual([]);
    expect(q.issues).toEqual([]);
  });

  it("locates the stretch where the hand was lost", () => {
    const q = analyzeClip(mocap(1000, [...frames(0, 300), ...frames(700, 1000)]));
    expect(q.untracked).toHaveLength(1);
    expect(q.untracked[0]!.start).toBeGreaterThanOrEqual(300);
    expect(q.untracked[0]!.start).toBeLessThan(400);
    expect(q.untracked[0]!.end).toBeGreaterThan(600);
    expect(q.untracked[0]!.end).toBeLessThanOrEqual(700);
    expect(q.issues.map((i) => i.code)).toEqual(["tracking"]);
  });

  it("grades tracking, trimming and jitter", () => {
    expect(codes(mocap(1000, []))).toEqual(["problem:tracking"]);
    expect(codes(mocap(100, frames(0, 100)))).toEqual(["problem:short"]);
    expect(codes(mocap(4000, frames(0, 4000)))).toEqual(["problem:long"]);
    expect(codes(mocap(1000, frames(0, 1000), 1))).toEqual(["check:speed"]); // ~30 rad/s
  });

  it("does not report tracking for signs authored in code", () => {
    const q = analyzeClip({ ...mocap(1000, []), source: "procedural" });
    expect(q.tracking).toBeNull();
    expect(q.issues).toEqual([]);
    expect(codes({ ...mocap(200, []), source: "procedural" })).toEqual(["check:short"]);
  });
});

describe("sign index", () => {
  it("covers the whole committed pack", () => {
    expect(index.signs).toHaveLength(manifest.signs.length);
    for (const s of index.signs) {
      for (const r of s.quality.untracked) {
        expect(r.start, s.id).toBeGreaterThanOrEqual(0);
        expect(r.end, s.id).toBeLessThanOrEqual(clips.get(s.id)!.duration_ms);
      }
    }
  });

  it("never lists clips with a non-redistributable or missing licence, or without a clip", () => {
    const [a, b, c] = manifest.signs.map((s) => s.sign_id) as [string, string, string];
    const some = new Map(clips);
    some.set(a, { ...clips.get(a)!, license: "MSR-LA" });
    some.set(b, { ...clips.get(b)!, license: undefined as unknown as string });
    some.delete(c);
    const ids = new Set(buildSignIndex(manifest, some).signs.map((s) => s.id));
    expect([a, b, c].filter((id) => ids.has(id))).toEqual([]);
    expect(ids.size).toBe(manifest.signs.length - 3);
  });

  it("finds signs by gloss, readable label and English alias, best match first", () => {
    expect(searchSigns(index.signs, "hello")[0]!.id).toBe("HELLO");
    expect(searchSigns(index.signs, "ice cream")[0]!.id).toBe("ICECREAM");
    expect(searchSigns(index.signs, " Mother ")[0]!.id).toBe("MOM");
    expect(searchSigns(index.signs, "zzzz")).toEqual([]);
    expect(searchSigns(index.signs, "")).toHaveLength(index.signs.length);
  });

  it("combines search with the filters", () => {
    const flagged = searchSigns(index.signs, "", "flagged");
    expect(flagged.length).toBeGreaterThan(0);
    expect(flagged.every((s) => s.quality.issues.length > 0)).toBe(true);
    const n = (f: "mocap" | "authored") => searchSigns(index.signs, "", f).length;
    expect(n("mocap") + n("authored")).toBe(index.signs.length);
  });
});

describe("performances", () => {
  it("starts and ends at rest for every sign, with the stroke at its natural length", () => {
    for (const [id, clip] of clips) {
      const p = performSign(clip);
      expect(p.sign.end - p.sign.start, id).toBe(index.signs.find((s) => s.id === id)!.quality.strokeMs);
      const rest = p.sample(0).bones.rightUpperArm!;
      const end = p.sample(p.durationMs).bones.rightUpperArm!;
      for (let i = 0; i < 4; i++) expect(end[i], id).toBeCloseTo(rest[i]!, 5);
    }
  });

  it("maps performance time onto clip time", () => {
    const clip = clips.get("HELLO")!;
    const p = performSign(clip);
    expect(p.sign.start + p.clipOffsetMs!).toBe(clip.stroke!.start_ms);
  });

  it("fingerspells free text and reports the current letter", () => {
    expect(spellable("Côte d'Azur 42!")).toBe("CTEDAZUR42");
    expect(spellable("  !? ")).toBe("");
    expect(() => performFingerspelling("!")).toThrow();
    const p = performFingerspelling("cat");
    const at = (i: number) => p.letterAt(p.sign.start + ((i + 0.6) * (p.sign.end - p.sign.start)) / 3);
    expect([at(0), at(1), at(2)]).toEqual(["C", "A", "T"]);
    expect(p.letterAt(0)).toBeNull();
  });

  it("measures finite palm speeds that start and end at zero", () => {
    const speeds = palmSpeeds(performSign(clips.get("HELLO")!));
    expect(speeds.every((s) => Number.isFinite(s.right) && Number.isFinite(s.left))).toBe(true);
    expect(speeds[0]!.right).toBeCloseTo(0, 3);
    expect(speeds[speeds.length - 1]!.right).toBeCloseTo(0, 3);
    expect(Math.max(...speeds.map((s) => s.right))).toBeGreaterThan(0.5);
  });

  it("picks round axis maxima", () => {
    expect([0.2, 0.5, 1.2, 4.9, 6.1].map(niceMax)).toEqual([0.5, 0.5, 2, 5, 7]);
  });
});

describe("Playhead", () => {
  it("advances with the rate, loops, and stops at the end when not looping", () => {
    const p = new Playhead();
    p.load(1000);
    p.play();
    expect(p.tick(5000)).toBe(0);
    expect(p.tick(5100)).toBe(100);
    p.rate = 0.5;
    expect(p.tick(5300)).toBe(200);
    p.rate = 1;
    expect(p.tick(6200)).toBe(100);
    p.loop = false;
    expect(p.tick(9000)).toBe(1000);
    expect(p.playing).toBe(false);
    p.play();
    expect(p.ms).toBe(0);
  });

  it("does not jump after a pause and clamps seeks", () => {
    const p = new Playhead();
    p.load(1000);
    p.play();
    p.tick(0);
    p.tick(100);
    p.pause();
    p.tick(900);
    p.play();
    expect(p.tick(5000)).toBe(100);
    p.seek(-5);
    expect(p.ms).toBe(0);
    p.seek(5000);
    expect(p.ms).toBe(1000);
  });
});
