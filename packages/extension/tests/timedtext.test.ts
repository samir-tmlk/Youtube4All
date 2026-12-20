import { describe, expect, it } from "vitest";
import { decodeEntities, isSoundOnly, isTimedtextUrl, parseTimedtextBody, parseTimedtextUrl } from "@/core/captions/timedtext";

describe("timedtext parsing", () => {
  it("recognizes and parses timedtext URLs", () => {
    const url = "https://www.youtube.com/api/timedtext?v=abc123&lang=en&kind=asr&fmt=json3&tlang=fr";
    expect(isTimedtextUrl(url)).toBe(true);
    expect(isTimedtextUrl("https://www.youtube.com/api/stats/watchtime")).toBe(false);
    expect(parseTimedtextUrl(url)).toEqual({ videoId: "abc123", lang: "en", tlang: "fr", kind: "asr", fmt: "json3" });
  });

  it("parses json3, skipping append/newline events and clamping overlaps", () => {
    const body = JSON.stringify({
      events: [
        { tStartMs: 0, dDurationMs: 500 },
        { tStartMs: 1000, dDurationMs: 3000, segs: [{ utf8: "Hello " }, { utf8: "world" }] },
        { tStartMs: 2500, dDurationMs: 10, aAppend: 1, segs: [{ utf8: "\n" }] },
        { tStartMs: 2600, dDurationMs: 2000, segs: [{ utf8: "[Music]" }] },
        { tStartMs: 3000, dDurationMs: 1500, segs: [{ utf8: "second &amp; line" }] },
      ],
    });
    expect(parseTimedtextBody(body)).toEqual([
      { cue_id: "yt-1000-0", start_ms: 1000, end_ms: 3000, text: "Hello world" },
      { cue_id: "yt-3000-1", start_ms: 3000, end_ms: 4500, text: "second & line" },
    ]);
  });

  it("parses srv3 XML (<p t d>) with nested <s> tags and entities", () => {
    const body = '<?xml version="1.0"?><timedtext format="3"><body><p t="1200" d="800"><s>It&#39;s</s><s t="300"> fine</s></p></body></timedtext>';
    expect(parseTimedtextBody(body)).toEqual([{ cue_id: "yt-1200-0", start_ms: 1200, end_ms: 2000, text: "It's fine" }]);
  });

  it("parses srv1 XML (<text start dur>) in seconds", () => {
    const body = '<transcript><text start="1.5" dur="2.25">Hi &quot;there&quot;</text></transcript>';
    expect(parseTimedtextBody(body)).toEqual([{ cue_id: "yt-1500-0", start_ms: 1500, end_ms: 3750, text: 'Hi "there"' }]);
  });

  it("parses WebVTT", () => {
    const body = "WEBVTT\n\n00:00:01.000 --> 00:00:03.500 align:start\nHello <c>there</c>\n\n00:01:02.000 --> 00:01:03.000\nBye";
    expect(parseTimedtextBody(body).map((c) => [c.start_ms, c.end_ms, c.text])).toEqual([
      [1000, 3500, "Hello there"],
      [62000, 63000, "Bye"],
    ]);
  });

  it("merges rolling duplicates and tolerates garbage", () => {
    const body = JSON.stringify({ events: [{ tStartMs: 0, dDurationMs: 1000, segs: [{ utf8: "same" }] }, { tStartMs: 1000, dDurationMs: 1000, segs: [{ utf8: "same" }] }] });
    expect(parseTimedtextBody(body)).toEqual([{ cue_id: "yt-0-0", start_ms: 0, end_ms: 2000, text: "same" }]);
    expect(parseTimedtextBody("{not json")).toEqual([]);
    expect(parseTimedtextBody("")).toEqual([]);
  });

  it("decodes entities and detects sound-only captions", () => {
    expect(decodeEntities("&lt;a&gt; &#x41;&#66; &bogus;")).toBe("<a> AB &bogus;");
    expect(isSoundOnly("[Music] ♪♪")).toBe(true);
    expect(isSoundOnly("(laughs) okay")).toBe(false);
    for (const text of [">> [Music]", "*sighs*", "Um, uh...", "hmm", "【Music】", "..."]) expect(isSoundOnly(text), text).toBe(true);
    for (const text of ["umbrella", "her", "5", "um yes", "été"]) expect(isSoundOnly(text), text).toBe(false);
  });

  it("does not stretch a caption over the silence after its words", () => {
    const body = JSON.stringify({
      events: [
        { tStartMs: 1000, dDurationMs: 9000, segs: [{ utf8: "thank you" }] },
        { tStartMs: 20_000, dDurationMs: 2000, segs: [{ utf8: "thank you so much for coming" }] },
      ],
    });
    expect(parseTimedtextBody(body).map((c) => [c.start_ms, c.end_ms])).toEqual([
      [1000, 4500],
      [20_000, 22_000],
    ]);
  });
});
