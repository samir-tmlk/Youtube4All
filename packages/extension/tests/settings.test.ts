import { describe, expect, it } from "vitest";
import skinsManifest from "@avatars/skins.json";
import { DEFAULT_SETTINGS, SETTINGS_KEY, type StorageAreaLike, loadSettings, sanitizeSettings, saveSettings } from "@/core/settings";

function memoryArea(): StorageAreaLike & { data: Record<string, unknown> } {
  const data: Record<string, unknown> = {};
  return {
    data,
    get: async (k) => (k in data ? { [k]: data[k] } : {}),
    set: async (items) => void Object.assign(data, items),
  };
}

describe("settings", () => {
  it("defaults to mock mode against the contract's local backend URL", () => {
    expect(sanitizeSettings(undefined)).toEqual(DEFAULT_SETTINGS);
    expect(DEFAULT_SETTINGS.mode).toBe("mock");
    expect(DEFAULT_SETTINGS.backendUrl).toBe("http://127.0.0.1:8787");
  });

  it("shows the realistic avatar by default and keeps a stored choice", () => {
    expect(DEFAULT_SETTINGS.skinId).toBe("woman-a");
    expect(skinsManifest.skins.some((s) => s.skin_id === DEFAULT_SETTINGS.skinId)).toBe(true);
    expect(sanitizeSettings({ skinId: "mannequin" }).skinId).toBe("mannequin");
  });

  it("drops invalid or hostile stored values", () => {
    const s = sanitizeSettings({
      mode: "evil",
      backendUrl: "javascript:alert(1)",
      packId: "../etc",
      llm: { mode: "cloud", apiKey: 42 },
      skinId: "Bad Skin",
      customVrmUrl: "file:///etc/passwd",
      interpolation: "cubic",
      overlayRect: { x: 5, y: 0, w: 1, h: 1 },
      captionLang: "english",
    });
    expect(s).toEqual(DEFAULT_SETTINGS);
  });

  it("keeps valid overlay parts and shows every part by default", () => {
    const { overlayParts } = sanitizeSettings({ overlayParts: { status: false, signName: "no", unknown: false } });
    expect(overlayParts).toEqual({ ...DEFAULT_SETTINGS.overlayParts, status: false });
    expect(Object.values(DEFAULT_SETTINGS.overlayParts).every(Boolean)).toBe(true);
  });

  it("round-trips through storage and merges partial LLM patches", async () => {
    const area = memoryArea();
    await saveSettings(area, { mode: "live", llm: { mode: "online", apiKey: "sk-1" } });
    await saveSettings(area, { llm: { mode: "online", model: "gpt-4.1-mini" } });
    const s = await loadSettings(area);
    expect(s.mode).toBe("live");
    expect(s.llm).toEqual({ mode: "online", baseUrl: "", model: "gpt-4.1-mini", apiKey: "sk-1" });
    expect(Object.keys(area.data)).toEqual([SETTINGS_KEY]);
  });
});
