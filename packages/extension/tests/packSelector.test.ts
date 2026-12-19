// @vitest-environment happy-dom
import type { PackSummary, SignClip, SignScore, TranslateStreamRequest } from "@youtube4all/sign-dsl";
import { describe, expect, it, vi } from "vitest";
import { TranslationService } from "@/core/background/translationService";
import { ClipStore } from "@/core/content/clipStore";
import { TranslationQueue } from "@/core/content/translationQueue";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { isRuntimeRequest } from "@/core/messaging";
import { DEFAULT_SETTINGS, type ExtensionSettings, SETTINGS_KEY, type StorageAreaLike, sanitizeSettings } from "@/core/settings";
import { mountSettingsForm } from "@/core/ui/settingsForm";

const pack = (pack_id: string, display_name: string, sign_count: number): PackSummary => ({
  pack_id,
  language: "ASL",
  display_name,
  version: "1.0",
  sign_count,
  has_fingerspelling: true,
});
const STARTER = pack("asl-starter", "Starter Pack", 291);
const FULL = pack("asl-full", "Full Pack (2349 signs)", 2349);

function setup(settings: Partial<ExtensionSettings>, loadPacks: () => Promise<PackSummary[]>) {
  const data: Record<string, unknown> = { [SETTINGS_KEY]: sanitizeSettings({ ...DEFAULT_SETTINGS, ...settings }) };
  const store: StorageAreaLike = { get: async (k) => ({ [k]: data[k] }), set: async (items) => void Object.assign(data, items) };
  const { form } = mountSettingsForm(document.createElement("div"), store, undefined, loadPacks);
  const select = form.elements.namedItem("packId") as HTMLSelectElement;
  const change = (name: string, value: string) => {
    const el = form.elements.namedItem(name) as HTMLInputElement | HTMLSelectElement;
    el.value = value;
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };
  return {
    select,
    change,
    labels: () => [...select.options].map((o) => o.textContent),
    hint: form.querySelector<HTMLElement>("[data-role=pack-hint]")!,
    saved: () => data[SETTINGS_KEY] as ExtensionSettings,
  };
}

describe("language pack selector", () => {
  it("lists the translator's packs and saves the choice", async () => {
    const ui = setup({ mode: "live" }, async () => [FULL, STARTER]);
    await vi.waitFor(() => expect(ui.labels()).toEqual(["Full Pack (2349 signs)", "Starter Pack — 291 signs"]));
    expect(ui.select.value).toBe("asl-starter");
    expect(ui.hint.hidden).toBe(true);
    ui.change("packId", "asl-full");
    await vi.waitFor(() => expect(ui.saved().packId).toBe("asl-full"));
  });

  it("keeps the saved pack while the translator is offline, and retries on focus", async () => {
    const load = vi.fn<() => Promise<PackSummary[]>>().mockRejectedValueOnce(new Error("offline")).mockResolvedValue([FULL, STARTER]);
    const ui = setup({ mode: "live", packId: "asl-full" }, load);
    await vi.waitFor(() => expect(ui.hint.hidden).toBe(false));
    expect(ui.labels()).toEqual(["asl-starter", "asl-full"]);
    expect(ui.select.value).toBe("asl-full");
    ui.select.dispatchEvent(new Event("focus"));
    await vi.waitFor(() => expect(ui.labels()).toContain("Starter Pack — 291 signs"));
    expect(ui.select.value).toBe("asl-full");
    expect(ui.hint.hidden).toBe(true);
  });

  it("marks a saved pack the translator does not have, without dropping it", async () => {
    const ui = setup({ mode: "live", packId: "asl-gone" }, async () => [STARTER]);
    await vi.waitFor(() => expect(ui.labels()).toContain("asl-gone (not on this translator)"));
    ui.change("captionLang", "fr");
    await vi.waitFor(() => expect(ui.saved().captionLang).toBe("fr"));
    expect(ui.saved().packId).toBe("asl-gone");
  });

  it("asks once per backend, and not at all in mock mode", async () => {
    const load = vi.fn(async () => [STARTER]);
    const ui = setup({ mode: "mock" }, load);
    await vi.waitFor(() => expect(ui.select.value).toBe("asl-starter"));
    expect(load).not.toHaveBeenCalled();
    ui.change("mode", "live");
    await vi.waitFor(() => expect(load).toHaveBeenCalledTimes(1));
    ui.change("captionLang", "fr");
    await vi.waitFor(() => expect(ui.saved().captionLang).toBe("fr"));
    expect(load).toHaveBeenCalledTimes(1);
    ui.change("backendUrl", "http://127.0.0.1:9999");
    await vi.waitFor(() => expect(load).toHaveBeenCalledTimes(2));
  });

  it("reads the list from GET /v1/packs of the configured backend", async () => {
    expect(isRuntimeRequest({ type: "youtube4all.listPacks" })).toBe(true);
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL) => new Response(JSON.stringify({ packs: [STARTER, { ...FULL, pack_id: "../x" }] })));
    const service = new TranslationService(async () => ({ ...DEFAULT_SETTINGS, mode: "live", backendUrl: "http://h" }), fetchImpl as unknown as typeof fetch);
    expect(await service.listPacks()).toEqual([STARTER]);
    expect(fetchImpl.mock.calls[0]![0]).toBe("http://h/v1/packs");
  });
});

describe("switching packs on an open video", () => {
  const clip = (sign_id: string) => ({ sign_id, bone_tracks: { head: {} } }) as unknown as SignClip;

  it("translates the next cues with the new pack", () => {
    const requests: TranslateStreamRequest[] = [];
    const transport = {
      translate: (r: TranslateStreamRequest) => (requests.push(r), { cancel: () => undefined, done: new Promise<void>(() => undefined) }),
      getClip: async (_p: string, s: string) => clip(s),
    };
    const clips = new ClipStore(transport.getClip, "asl-starter");
    const queue = new TranslationQueue({ transport, clips, scheduler: new MotionScheduler({ clips }), packId: "asl-starter", targetLanguage: "ASL" });
    const cues = [{ cue_id: "c0", start_ms: 0, end_ms: 2000, text: "Hello" }];
    for (const packId of ["asl-starter", "asl-full"]) {
      queue.setPack(packId);
      queue.reset("v");
      queue.setTrack(cues, "en");
      queue.tick(0);
    }
    expect(requests.map((r) => r.pack_id)).toEqual(["asl-starter", "asl-full"]);
  });

  it("drops clips and misses of the old pack that arrive late", async () => {
    const late: Record<string, { resolve(c: SignClip): void; reject(e: Error): void }> = {};
    const clips = new ClipStore((p, s) => new Promise((resolve, reject) => (late[`${p}/${s}`] = { resolve, reject })), "old");
    const score = { clauses: [{ tokens: ["HELLO", "DOG"].map((sign_id) => ({ kind: "sign", sign_id })) }] } as unknown as SignScore;
    const before = clips.ensureForScore(score);
    clips.setPack("new");
    const after = clips.ensureForScore(score);
    late["old/HELLO"]!.resolve(clip("OLD_HELLO"));
    late["old/DOG"]!.reject(new Error("404"));
    await before;
    expect(clips.getClip("HELLO")).toBeUndefined();
    expect(clips.isMissing("DOG")).toBe(false);
    late["new/HELLO"]!.resolve(clip("HELLO"));
    late["new/DOG"]!.resolve(clip("DOG"));
    await after;
    expect([clips.getClip("HELLO")?.sign_id, clips.getClip("DOG")?.sign_id]).toEqual(["HELLO", "DOG"]);
  });
});
