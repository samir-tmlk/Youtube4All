// @vitest-environment happy-dom
import { describe, expect, it, vi } from "vitest";
import { getHealth } from "@/core/api/translatorClient";
import { TranslationService } from "@/core/background/translationService";
import { LLM_PRESETS, applyPreset, llmConfigWarnings, matchPreset } from "@/core/llmPresets";
import { isRuntimeRequest } from "@/core/messaging";
import { DEFAULT_SETTINGS, type ExtensionSettings, SETTINGS_KEY, type StorageAreaLike } from "@/core/settings";
import { describeLlmTest } from "@/core/ui/health";
import { mountSettingsForm } from "@/core/ui/settingsForm";

const gemini = LLM_PRESETS.find((p) => p.id === "gemini")!;

describe("BYOK provider presets", () => {
  it("recognizes a preset by mode + base URL (trailing slash / case insensitive) and keeps the key", () => {
    const llm = applyPreset({ mode: "server", baseUrl: "", model: "", apiKey: "k-123" }, gemini);
    expect(llm).toEqual({ mode: "online", baseUrl: gemini.baseUrl, model: gemini.model, apiKey: "k-123" });
    expect(matchPreset({ ...llm, baseUrl: `${gemini.baseUrl.toUpperCase()}/` })?.id).toBe("gemini");
    expect(matchPreset({ ...llm, baseUrl: "https://example.com/v1" })).toBeNull();
  });

  it("warns about retired model ids and missing keys", () => {
    const w = llmConfigWarnings({ mode: "online", baseUrl: gemini.baseUrl, model: "gemini-2.5-flash-lite", apiKey: "" });
    expect(w.join(" ")).toContain("gemini-3.5-flash-lite");
    expect(w.join(" ")).toContain("needs an API key");
    expect(llmConfigWarnings(applyPreset({ mode: "server", apiKey: "k" }, gemini))).toEqual([]);
    const ollama = LLM_PRESETS.find((p) => p.id === "ollama")!;
    expect(llmConfigWarnings(applyPreset({ mode: "server" }, ollama))).toEqual([]);
  });
});

describe("health uses the user's LLM overrides", () => {
  it("sends X-LLM mode/base/model on /health but never the API key", async () => {
    const seen: Record<string, string>[] = [];
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      seen.push({ ...(init?.headers as Record<string, string>) });
      return new Response(JSON.stringify({ status: "ok", version: "x", llm_mode: "online", active_model: "m", llm_reachable: false, default_pack_id: "p", available_packs: [] }));
    });
    await getHealth({ baseUrl: "http://h", llm: { mode: "online", baseUrl: "https://b/v1", model: "m", apiKey: "secret" }, fetch: fetchImpl as unknown as typeof fetch });
    expect(seen[0]).toMatchObject({ "X-LLM-Mode": "online", "X-LLM-Base-Url": "https://b/v1", "X-LLM-Model": "m" });
    expect(Object.keys(seen[0]!)).not.toContain("X-LLM-Api-Key");
  });
});

function sseBody(events: Array<[string, unknown]>): string {
  return events.map(([e, d]) => `event: ${e}\ndata: ${JSON.stringify(d)}\n\n`).join("");
}

const SCORE = (cueId: string) => ({
  version: "1.0",
  language: "ASL",
  cue_id: cueId,
  cue_start_ms: 0,
  cue_end_ms: 2500,
  source_text: "x",
  clauses: [
    {
      non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5, mouth_morpheme: "neutral" },
      tokens: [{ kind: "sign", sign_id: "HELLO", start_ms: 0, end_ms: 600, locus: "center", dominant_hand: "right" }],
    },
  ],
});

function probeBackend(opts: { reachable: boolean; errors?: Array<{ code: string; message: string }> }) {
  const calls: Array<{ url: string; headers: Record<string, string> }> = [];
  const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, headers: { ...(init?.headers as Record<string, string>) } });
    if (url.endsWith("/health")) {
      return new Response(JSON.stringify({ status: "ok", version: "x", llm_mode: "online", active_model: "gemini-x", llm_reachable: opts.reachable, default_pack_id: "asl-starter", available_packs: ["asl-starter"] }));
    }
    const events: Array<[string, unknown]> = opts.errors?.length
      ? opts.errors.map((e, i) => ["error", { cue_id: `llm-probe-${i}`, ...e }])
      : [["score", SCORE("llm-probe-0")], ["score", SCORE("llm-probe-1")]];
    events.push(["done", { translated_count: 2, error_count: opts.errors?.length ?? 0, elapsed_ms: 5 }]);
    return new Response(sseBody(events), { headers: { "content-type": "text/event-stream" } });
  });
  return { fetchImpl: fetchImpl as unknown as typeof fetch, calls };
}

const live = (): ExtensionSettings => ({
  ...DEFAULT_SETTINGS,
  mode: "live",
  backendUrl: "http://127.0.0.1:8787",
  llm: { mode: "online", baseUrl: gemini.baseUrl, model: "gemini-x", apiKey: "secret" },
});

describe("Test LLM probe", () => {
  it("passes when the LLM translated the probe", async () => {
    const { fetchImpl, calls } = probeBackend({ reachable: true });
    const report = await new TranslationService(async () => live(), fetchImpl).testLlm();
    expect(report).toMatchObject({ ok: true, scores: 2, reachable: true, model: "gemini-x" });
    // Two cues so a failing model trips the backend's per-model breaker (threshold 2).
    const post = calls.find((c) => c.url.endsWith("/v1/translate/stream"))!;
    expect(post.headers["X-LLM-Api-Key"]).toBe("secret");
    expect(describeLlmTest({ ok: true, report }).tone).toBe("ok");
  });

  it("detects a silent lexicon fallback (scores arrive, but the model is unreachable)", async () => {
    const { fetchImpl } = probeBackend({ reachable: false });
    const report = await new TranslationService(async () => live(), fetchImpl).testLlm();
    expect(report.ok).toBe(false);
    expect(report.summary).toContain("fell back to the lexicon");
    expect(describeLlmTest({ ok: true, report })).toMatchObject({ tone: "error" });
  });

  it("surfaces explicit stream errors (e.g. MISSING_API_KEY)", async () => {
    const { fetchImpl } = probeBackend({ reachable: true, errors: [{ code: "MISSING_API_KEY", message: "No API key configured" }] });
    const report = await new TranslationService(async () => live(), fetchImpl).testLlm();
    expect(report.ok).toBe(false);
    expect(report.summary).toBe("MISSING_API_KEY: No API key configured");
  });

  it("explains that mock mode has no LLM", async () => {
    const report = await new TranslationService(async () => DEFAULT_SETTINGS, vi.fn() as unknown as typeof fetch).testLlm();
    expect(report.ok).toBe(false);
    expect(report.summary).toContain("Mock mode");
  });

  it("is a valid runtime request", () => {
    expect(isRuntimeRequest({ type: "youtube4all.testLlm" })).toBe(true);
  });
});

function memoryStore(initial: Partial<ExtensionSettings> = {}): StorageAreaLike & { data: Record<string, unknown> } {
  const data: Record<string, unknown> = { [SETTINGS_KEY]: { ...DEFAULT_SETTINGS, ...initial } };
  return {
    data,
    async get(key: string) {
      return { [key]: data[key] };
    },
    async set(items: Record<string, unknown>) {
      Object.assign(data, items);
    },
  } as StorageAreaLike & { data: Record<string, unknown> };
}

describe("settings form presets", () => {
  it("fills mode, base URL and model from a preset, keeps the key, and shows warnings", async () => {
    const store = memoryStore({ mode: "live", llm: { mode: "online", baseUrl: gemini.baseUrl, model: "gemini-2.5-flash-lite", apiKey: "k" } });
    const host = document.createElement("div");
    const handle = mountSettingsForm(host, store);
    await vi.waitFor(() => expect(handle.current()).not.toBeNull());
    const form = handle.form;
    const preset = form.elements.namedItem("llm.preset") as HTMLSelectElement;
    expect(preset.value).toBe("gemini");
    expect(form.querySelector("[data-role=llm-warnings]")!.textContent).toContain("gemini-3.5-flash-lite");

    preset.value = "groq";
    preset.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() => expect((store.data[SETTINGS_KEY] as ExtensionSettings).llm.baseUrl).toBe("https://api.groq.com/openai/v1"));
    const saved = (store.data[SETTINGS_KEY] as ExtensionSettings).llm;
    expect(saved).toMatchObject({ mode: "online", model: "llama-3.3-70b-versatile", apiKey: "k" });
    await vi.waitFor(() => expect((form.querySelector("[data-role=llm-warnings]") as HTMLElement).hidden).toBe(true));
  });

  it("saves which overlay parts are shown", async () => {
    const store = memoryStore({ overlayParts: { ...DEFAULT_SETTINGS.overlayParts, status: false } });
    const handle = mountSettingsForm(document.createElement("div"), store);
    await vi.waitFor(() => expect(handle.current()).not.toBeNull());
    const box = (name: string) => handle.form.elements.namedItem(`parts.${name}`) as HTMLInputElement;
    expect([box("status").checked, box("titleBar").checked]).toEqual([false, true]);
    box("titleBar").checked = false;
    box("titleBar").dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect((store.data[SETTINGS_KEY] as ExtensionSettings).overlayParts).toMatchObject({ titleBar: false, status: false, signName: true }),
    );
  });
});
