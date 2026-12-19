/**
 * SkinRegistry — swappable avatar skins.
 *
 * Skins are declared in a manifest (`packs/<pack>/avatars/skins.json`) and
 * loaded through pluggable loaders keyed by `kind` ("vrm" for VRM 1.0 / 0.x
 * files, "mhr" for realistic avatars on the Momentum Human Rig, "procedural"
 * for the built-in mannequin). Any open-licensed VRM can
 * be dropped in without code changes; a failing skin gracefully falls back
 * to the default skin.
 */

import type { AvatarRig } from "./avatarRig";

/** Reserved skin id for the user-provided VRM URL from the popup. */
export const CUSTOM_SKIN_ID = "custom";

export type SkinKind = "vrm" | "mhr" | "procedural";

export interface SkinManifestEntry {
  skin_id: string;
  display_name: string;
  kind: SkinKind;
  /** Path relative to the avatars directory (bundled skins). */
  file?: string;
  /** Absolute URL (user-provided skins). */
  url?: string;
  license: string;
  author: string;
  source_url?: string;
}

export interface SkinsManifest {
  version: "1.0";
  default_skin_id: string;
  skins: SkinManifestEntry[];
}

export interface SkinLoadContext {
  /** Resolves a bundled `file` to a fetchable URL. */
  resolveFile(file: string): string;
}

export type SkinLoader = (entry: SkinManifestEntry, ctx: SkinLoadContext) => Promise<AvatarRig>;

export interface SkinLoadResult {
  rig: AvatarRig;
  /** The skin actually loaded (differs from the request after a fallback). */
  skinId: string;
  /** Set when the requested skin failed and the default was used instead. */
  fallbackReason?: string;
}

const SKIN_ID_RE = /^[a-z0-9][a-z0-9-_]*$/;

export function validateSkinEntry(entry: unknown): string | null {
  if (!entry || typeof entry !== "object") return "skin entry must be an object";
  const e = entry as Partial<SkinManifestEntry>;
  if (typeof e.skin_id !== "string" || !SKIN_ID_RE.test(e.skin_id)) return "invalid skin_id";
  if (typeof e.display_name !== "string" || !e.display_name) return `skin ${e.skin_id}: missing display_name`;
  if (e.kind !== "vrm" && e.kind !== "mhr" && e.kind !== "procedural") return `skin ${e.skin_id}: unknown kind`;
  if (e.kind !== "procedural" && !e.file && !e.url) return `skin ${e.skin_id}: ${e.kind} skins need a file or url`;
  if (typeof e.license !== "string" || e.license.length < 2) return `skin ${e.skin_id}: missing license`;
  if (typeof e.author !== "string" || !e.author) return `skin ${e.skin_id}: missing author`;
  return null;
}

export class SkinRegistry {
  private readonly loaders = new Map<SkinKind, SkinLoader>();
  private readonly skins = new Map<string, SkinManifestEntry>();
  private defaultSkinId: string | null = null;
  private early: { skinId: string | null | undefined; result: Promise<SkinLoadResult> } | null = null;

  constructor(private readonly ctx: SkinLoadContext) {}

  registerLoader(kind: SkinKind, loader: SkinLoader): this {
    this.loaders.set(kind, loader);
    return this;
  }

  /** Registers (or replaces) a skin. Throws on invalid entries. */
  registerSkin(entry: SkinManifestEntry, makeDefault = false): this {
    const err = validateSkinEntry(entry);
    if (err) throw new Error(`Invalid skin: ${err}`);
    this.skins.set(entry.skin_id, { ...entry });
    if (makeDefault || !this.defaultSkinId) this.defaultSkinId = entry.skin_id;
    return this;
  }

  unregisterSkin(skinId: string): void {
    this.skins.delete(skinId);
    if (this.defaultSkinId === skinId) this.defaultSkinId = this.skins.keys().next().value ?? null;
  }

  /** Loads every valid skin of a manifest; returns the errors of rejected entries. */
  loadManifest(manifest: SkinsManifest): string[] {
    const errors: string[] = [];
    for (const entry of manifest.skins ?? []) {
      const err = validateSkinEntry(entry);
      if (err) errors.push(err);
      else this.registerSkin(entry);
    }
    if (this.skins.has(manifest.default_skin_id)) this.defaultSkinId = manifest.default_skin_id;
    return errors;
  }

  list(): SkinManifestEntry[] {
    return [...this.skins.values()];
  }

  has(skinId: string): boolean {
    return this.skins.has(skinId);
  }

  get defaultSkin(): string | null {
    return this.defaultSkinId;
  }

  /** Starts loading `skinId`; the next `load` of the same skin picks up the result. */
  preload(skinId?: string | null): void {
    const result = this.load(skinId);
    // A failure is reported by `load`, or not at all when the skin is never shown.
    result.catch(() => undefined);
    this.early = { skinId, result };
  }

  /**
   * Loads `skinId` (or the default). If it is unknown or its loader fails,
   * the default skin is loaded instead and `fallbackReason` explains why.
   */
  async load(skinId?: string | null): Promise<SkinLoadResult> {
    const early = this.early;
    this.early = null;
    if (early && early.skinId === skinId) return early.result;
    const requested = skinId && this.skins.has(skinId) ? skinId : this.defaultSkinId;
    let fallbackReason = skinId && !this.skins.has(skinId) ? `unknown skin '${skinId}'` : undefined;
    if (!requested) throw new Error("SkinRegistry has no skins registered");
    try {
      const rig = await this.loadEntry(this.skins.get(requested)!);
      return { rig, skinId: requested, fallbackReason };
    } catch (err) {
      const reason = `failed to load skin '${requested}': ${err instanceof Error ? err.message : String(err)}`;
      if (!this.defaultSkinId || requested === this.defaultSkinId) throw new Error(reason);
      fallbackReason = reason;
      const rig = await this.loadEntry(this.skins.get(this.defaultSkinId)!);
      return { rig, skinId: this.defaultSkinId, fallbackReason };
    }
  }

  private loadEntry(entry: SkinManifestEntry): Promise<AvatarRig> {
    const loader = this.loaders.get(entry.kind);
    if (!loader) return Promise.reject(new Error(`no loader registered for kind '${entry.kind}'`));
    return loader(entry, this.ctx);
  }
}
