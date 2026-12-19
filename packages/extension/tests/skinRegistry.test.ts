import { describe, expect, it } from "vitest";
import skins from "@avatars/skins.json";
import type { AvatarRig } from "@/core/engine/avatarRig";
import { type SkinManifestEntry, type SkinsManifest, SkinRegistry, validateSkinEntry } from "@/core/engine/skinRegistry";

const fakeRig = (skinId: string): AvatarRig => ({
  skinId,
  root: {} as AvatarRig["root"],
  expressionNames: [],
  eyeHeight: 1.6,
  getBone: () => null,
  setExpression: () => undefined,
  update: () => undefined,
  dispose: () => undefined,
});

const entry = (id: string, kind: SkinManifestEntry["kind"] = "procedural", extra: Partial<SkinManifestEntry> = {}): SkinManifestEntry => ({
  skin_id: id,
  display_name: id,
  kind,
  license: "CC0-1.0",
  author: "test",
  ...extra,
});

describe("SkinRegistry", () => {
  it("the bundled avatars/skins.json is valid and its default skin exists", () => {
    const manifest = skins as SkinsManifest;
    for (const s of manifest.skins) expect(validateSkinEntry(s)).toBeNull();
    expect(manifest.skins.some((s) => s.skin_id === manifest.default_skin_id)).toBe(true);
  });

  it("rejects invalid entries (license required, vrm needs a file or url)", () => {
    expect(validateSkinEntry(entry("ok"))).toBeNull();
    expect(validateSkinEntry({ ...entry("x"), license: "" })).toMatch(/license/);
    expect(validateSkinEntry(entry("v", "vrm"))).toMatch(/file or url/);
    expect(validateSkinEntry(entry("Bad Id"))).toMatch(/skin_id/);
  });

  it("loads skins through the loader registered for their kind", async () => {
    const r = new SkinRegistry({ resolveFile: (f) => `ext://avatars/${f}` });
    const seen: string[] = [];
    r.registerLoader("procedural", async (e) => fakeRig(e.skin_id));
    r.registerLoader("vrm", async (e, ctx) => {
      seen.push(ctx.resolveFile(e.file!));
      return fakeRig(e.skin_id);
    });
    r.registerSkin(entry("base"), true).registerSkin(entry("girl", "vrm", { file: "girl.vrm" }));
    expect((await r.load("girl")).skinId).toBe("girl");
    expect(seen).toEqual(["ext://avatars/girl.vrm"]);
  });

  it("hands a preloaded skin to the next load of the same skin, once", async () => {
    const loaded: string[] = [];
    const registry = new SkinRegistry({ resolveFile: (f) => f }).registerLoader("procedural", async (e) => {
      loaded.push(e.skin_id);
      return fakeRig(e.skin_id);
    });
    registry.registerSkin(entry("a")).registerSkin(entry("b"));
    registry.preload("a");
    expect((await registry.load("a")).skinId).toBe("a");
    expect(loaded).toEqual(["a"]);
    await registry.load("a");
    registry.preload("a");
    expect((await registry.load("b")).skinId).toBe("b");
    expect(loaded).toEqual(["a", "a", "a", "b"]);
  });

  it("falls back to the default skin when a skin is unknown or fails to load", async () => {
    const r = new SkinRegistry({ resolveFile: (f) => f });
    r.registerLoader("procedural", async (e) => fakeRig(e.skin_id));
    r.registerLoader("vrm", async () => {
      throw new Error("404");
    });
    r.registerSkin(entry("base"), true).registerSkin(entry("broken", "vrm", { url: "https://x/y.vrm" }));
    const broken = await r.load("broken");
    expect(broken.skinId).toBe("base");
    expect(broken.fallbackReason).toMatch(/404/);
    const unknown = await r.load("nope");
    expect(unknown.skinId).toBe("base");
    expect(unknown.fallbackReason).toMatch(/unknown/);
  });
});
