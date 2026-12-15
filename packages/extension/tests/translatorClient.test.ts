import { describe, expect, it, vi } from "vitest";
import type { SignScore } from "@youtube4all/sign-dsl";
import {
  TranslatorHttpError,
  buildLlmHeaders,
  getSignClip,
  isSignScore,
  streamTranslate,
} from "@/core/api/translatorClient";
import { FIXTURE_REQUEST, FIXTURE_SCORE } from "@/core/mock/fixtures";

function sseResponse(chunks: string[], init: ResponseInit = {}): Response {
  const enc = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(ch));
      c.close();
    },
  });
  return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" }, ...init });
}

describe("buildLlmHeaders (BYOK / mode overrides)", () => {
  it("omits everything for the server default", () => {
    expect(buildLlmHeaders({ mode: "server" })).toEqual({});
    expect(buildLlmHeaders(undefined)).toEqual({});
  });

  it("sends X-LLM-* headers only for non-empty values", () => {
    expect(buildLlmHeaders({ mode: "online", baseUrl: " https://api.openai.com/v1 ", model: "gpt-4.1-mini", apiKey: "sk-test" })).toEqual({
      "X-LLM-Mode": "online",
      "X-LLM-Base-Url": "https://api.openai.com/v1",
      "X-LLM-Model": "gpt-4.1-mini",
      "X-LLM-Api-Key": "sk-test",
    });
    expect(buildLlmHeaders({ mode: "local", apiKey: "  " })).toEqual({ "X-LLM-Mode": "local" });
  });
});

describe("streamTranslate", () => {
  it("POSTs the contract request with SSE + BYOK headers and dispatches score/error/done", async () => {
    const scoreLine = JSON.stringify(FIXTURE_SCORE);
    const fetchMock = vi.fn(async () =>
      sseResponse([
        `event: score\ndata: ${scoreLine.slice(0, 40)}`,
        `${scoreLine.slice(40)}\n\n`,
        'event: error\ndata: {"cue_id":"cue-0002","code":"LLM_TIMEOUT","message":"Upstream model timed out"}\n\n',
        'event: done\ndata: {"translated_count":1,"error_count":1,"elapsed_ms":412}\n\n',
      ]),
    );
    const scores: SignScore[] = [];
    const errors: string[] = [];
    const done = await streamTranslate(
      FIXTURE_REQUEST,
      { baseUrl: "http://127.0.0.1:8787/", llm: { mode: "local", apiKey: "sk-x" }, fetch: fetchMock as unknown as typeof fetch },
      { onScore: (s) => scores.push(s), onError: (e) => errors.push(e.code) },
    );
    const [url, init] = fetchMock.mock.calls[0]! as unknown as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8787/v1/translate/stream");
    expect(init.method).toBe("POST");
    expect(init.headers).toMatchObject({ Accept: "text/event-stream", "Content-Type": "application/json", "X-LLM-Mode": "local", "X-LLM-Api-Key": "sk-x" });
    expect(JSON.parse(init.body as string)).toEqual(FIXTURE_REQUEST);
    expect(scores).toEqual([FIXTURE_SCORE]);
    expect(errors).toEqual(["LLM_TIMEOUT"]);
    expect(done).toEqual({ translated_count: 1, error_count: 1, elapsed_ms: 412 });
  });

  it("rejects structurally invalid scores and unparseable payloads as recoverable errors", async () => {
    const fetchMock = async () => sseResponse(['event: score\ndata: {"version":"0.9"}\n\n', "event: score\ndata: {nope\n\n"]);
    const errors: string[] = [];
    const scores: unknown[] = [];
    const done = await streamTranslate(FIXTURE_REQUEST, { baseUrl: "http://x", fetch: fetchMock as unknown as typeof fetch }, {
      onScore: (s) => scores.push(s),
      onError: (e) => errors.push(e.code),
    });
    expect(scores).toHaveLength(0);
    expect(errors).toEqual(["INVALID_SCORE", "INVALID_JSON"]);
    expect(done).toBeNull();
  });

  it("throws TranslatorHttpError on non-2xx responses", async () => {
    const fetchMock = async () => new Response("nope", { status: 503 });
    await expect(streamTranslate(FIXTURE_REQUEST, { baseUrl: "http://x", fetch: fetchMock as unknown as typeof fetch }, { onScore: () => undefined })).rejects.toBeInstanceOf(TranslatorHttpError);
  });

  it("getSignClip URL-encodes path segments", async () => {
    const fetchMock = vi.fn(async (_url: string) => new Response("{}", { status: 200 }));
    await getSignClip({ baseUrl: "http://x", fetch: fetchMock as unknown as typeof fetch }, "asl-starter", "THANK YOU");
    expect(fetchMock.mock.calls[0]![0]).toBe("http://x/v1/packs/asl-starter/clips/THANK%20YOU");
  });

  it("isSignScore accepts the golden fixture", () => {
    expect(isSignScore(FIXTURE_SCORE)).toBe(true);
    expect(isSignScore({ ...FIXTURE_SCORE, clauses: "x" })).toBe(false);
  });
});
