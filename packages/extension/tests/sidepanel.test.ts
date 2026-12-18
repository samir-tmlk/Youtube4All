// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";
import type { HealthResponse, SignScore } from "@youtube4all/sign-dsl";
import { buildDebugSnapshot } from "@/core/debug";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { isDebugSnapshotRequest, isRuntimeRequest } from "@/core/messaging";
import { FIXTURE_SCORE } from "@/core/mock/fixtures";
import { getMockClip } from "@/core/mock/mockClips";
import { clipLabel, formatMs, layoutTimeline, nonManualChips, renderDebugger } from "@/core/ui/glossDebugger";
import { describeHealth } from "@/core/ui/health";

function scheduler(score: SignScore = FIXTURE_SCORE): MotionScheduler {
  const s = new MotionScheduler({ clips: { getClip: getMockClip }, breathing: false });
  s.addScore(score);
  return s;
}

function snapshotAt(nowMs: number, score?: SignScore) {
  return buildDebugSnapshot({
    scheduler: scheduler(score),
    videoId: "abc",
    nowMs,
    playing: true,
    playbackRate: 1,
    mode: "mock",
    status: "mock · 1 signed",
  });
}

function mountUi() {
  document.body.innerHTML = `
    <p id="empty"></p>
    <div id="c"><span id="clock"></span><span id="status"></span><b id="gloss"></b><i id="letter"></i>
    <p id="source"></p><div id="nm"></div><div id="tl"></div><table><tbody id="rows"></tbody></table></div>`;
  const $ = (id: string) => document.getElementById(id)!;
  return {
    container: $("c"),
    empty: $("empty"),
    clock: $("clock"),
    status: $("status"),
    gloss: $("gloss"),
    letter: $("letter"),
    source: $("source"),
    nm: $("nm"),
    timeline: $("tl"),
    rows: $("rows"),
  };
}

describe("gloss debugger snapshot", () => {
  it("describes the active sign, its stroke window and the clause's non-manuals", () => {
    const snap = snapshotAt(1300);
    expect(snap.active?.label).toBe("HELLO");
    const hello = snap.segments.find((s) => s.label === "HELLO")!;
    expect(hello).toMatchObject({ kind: "clip", stroke: "contract", clipWindow: [250, 550], fallback: false });
    expect(snap.clauses.length).toBeGreaterThan(0);
    expect(snap.scheduledUntilMs).toBeGreaterThan(1300);
  });

  it("only includes segments inside the visible window", () => {
    const far = snapshotAt(60_000);
    expect(far.segments).toHaveLength(0);
    expect(far.active).toBeNull();
  });

  it("is structured-clone safe (crosses tabs.sendMessage)", () => {
    const snap = snapshotAt(1300);
    expect(JSON.parse(JSON.stringify(snap))).toEqual(snap);
  });
});

describe("gloss debugger rendering", () => {
  it("formats times and lays out the timeline around the playhead", () => {
    expect(formatMs(83_450)).toBe("1:23.45");
    expect(formatMs(-500)).toBe("-0:00.50");
    const layout = layoutTimeline(snapshotAt(1300));
    expect(layout.playhead).toBeCloseTo(25, 5);
    const active = layout.items.filter((i) => i.active);
    expect(active.map((i) => i.segment.label)).toEqual(["HELLO"]);
    for (const it of layout.items) {
      expect(it.left).toBeGreaterThanOrEqual(0);
      expect(it.left + it.width).toBeLessThanOrEqual(100.5);
    }
  });

  it("summarizes non-manual markers and clip windows", () => {
    expect(
      nonManualChips({
        sentence_type: "wh_question",
        eyebrows: "furrowed",
        head_motion: "tilt_forward",
        negation: true,
        intensity: 0.7,
        mouth_morpheme: "mm",
      } as never),
    ).toEqual(["wh question", "brows furrowed", "head tilt forward", "negation", "mouth mm", "intensity 0.70"]);
    const seg = snapshotAt(1300).segments.find((s) => s.label === "HELLO")!;
    expect(clipLabel(seg)).toBe("250–550/750 contract");
  });

  it("renders untrusted caption text as text, never as HTML", () => {
    const ui = mountUi();
    const evil: SignScore = { ...FIXTURE_SCORE, source_text: '<img src=x onerror="alert(1)">' };
    renderDebugger(ui, snapshotAt(1300, evil));
    expect(ui.source.textContent).toBe('<img src=x onerror="alert(1)">');
    expect(document.querySelector("img")).toBeNull();
    expect(ui.gloss.textContent).toBe("HELLO");
    expect(ui.rows.querySelectorAll("tr").length).toBeGreaterThan(1);
    expect(ui.rows.querySelector("tr[data-active=true] td:nth-child(2)")?.textContent).toBe("HELLO");
    expect(ui.timeline.querySelector(".playhead")).not.toBeNull();
  });

  it("shows the empty state without a snapshot", () => {
    const ui = mountUi();
    renderDebugger(ui, null, "Open a YouTube video");
    expect(ui.container.hidden).toBe(true);
    expect(ui.empty.hidden).toBe(false);
    expect(ui.empty.textContent).toBe("Open a YouTube video");
  });
});

describe("health view (llm_reachable, Sign DSL v1.1)", () => {
  const health: HealthResponse = {
    status: "ok",
    version: "0.2.0",
    llm_mode: "local",
    active_model: "qwen3:8b",
    default_pack_id: "asl-starter",
    available_packs: ["asl-starter"],
  };

  it("flags an unreachable LLM as a warning", () => {
    const v = describeHealth({ ok: true, mode: "live", health: { ...health, llm_reachable: false } });
    expect(v.tone).toBe("warn");
    expect(v.llmReachable).toBe(false);
    expect(v.text).toMatch(/lexicon fallback/);
  });

  it("treats a missing llm_reachable as not reported (older backends)", () => {
    const v = describeHealth({ ok: true, mode: "live", health: { ...health } });
    expect(v.tone).toBe("ok");
    expect(v.llmReachable).toBeNull();
    expect(v.details).toContainEqual(["LLM reachable", "not reported"]);
  });

  it("reports offline backends", () => {
    expect(describeHealth({ ok: false, mode: "live", error: "fetch failed" }).tone).toBe("error");
  });
});

describe("runtime message validation", () => {
  it("accepts the CP2 messages and rejects malformed ones", () => {
    expect(isRuntimeRequest({ type: "youtube4all.cacheStats" })).toBe(true);
    expect(isRuntimeRequest({ type: "youtube4all.clearCache" })).toBe(true);
    expect(isRuntimeRequest({ type: "youtube4all.prefetchPack", packId: "asl-starter" })).toBe(true);
    expect(isRuntimeRequest({ type: "youtube4all.prefetchPack" })).toBe(false);
    expect(isRuntimeRequest({ type: "youtube4all.getClip", packId: "a" })).toBe(false);
    expect(isRuntimeRequest({ type: "other" })).toBe(false);
    expect(isDebugSnapshotRequest({ type: "youtube4all.debugSnapshot" })).toBe(true);
    expect(isDebugSnapshotRequest(null)).toBe(false);
  });
});
