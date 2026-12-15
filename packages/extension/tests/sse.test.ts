import { describe, expect, it } from "vitest";
import { SseParser } from "@/core/api/sse";

const feedAll = (chunks: string[]) => {
  const p = new SseParser();
  const out = chunks.flatMap((c) => p.feed(c));
  return [...out, ...p.end()];
};

describe("SseParser", () => {
  it("parses event + data framing from the API contract", () => {
    const msgs = feedAll(['event: score\ndata: {"a":1}\n\nevent: done\ndata: {"translated_count":1}\n\n']);
    expect(msgs).toEqual([
      { event: "score", data: '{"a":1}', id: undefined },
      { event: "done", data: '{"translated_count":1}', id: undefined },
    ]);
  });

  it("handles messages split at arbitrary byte boundaries", () => {
    const text = 'event: score\ndata: {"cue_id":"cue-0001"}\n\nevent: error\ndata: {"code":"LLM_TIMEOUT"}\n\n';
    for (let i = 1; i < text.length; i++) {
      const msgs = feedAll([text.slice(0, i), text.slice(i)]);
      expect(msgs.map((m) => m.event)).toEqual(["score", "error"]);
    }
  });

  it("supports CRLF and lone CR line endings, including CRLF split across chunks", () => {
    expect(feedAll(["event: a\r\ndata: 1\r\n\r\n"])).toHaveLength(1);
    expect(feedAll(["event: a\rdata: 1\r\r"])).toHaveLength(1);
    expect(feedAll(["event: a\r", "\ndata: 1\r", "\n\r", "\n"])).toEqual([{ event: "a", data: "1", id: undefined }]);
  });

  it("joins multi-line data, ignores comments and defaults the event name", () => {
    const msgs = feedAll([": keep-alive\ndata: line1\ndata: line2\nid: 7\n\n"]);
    expect(msgs).toEqual([{ event: "message", data: "line1\nline2", id: "7" }]);
  });

  it("flushes an unterminated final event on end()", () => {
    expect(feedAll(["event: done\ndata: {}"])).toEqual([{ event: "done", data: "{}", id: undefined }]);
  });
});
