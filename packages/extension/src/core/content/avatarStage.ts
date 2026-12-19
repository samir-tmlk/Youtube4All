/**
 * AvatarStage — glues the overlay canvas, AvatarRenderer, SkinRegistry,
 * MotionScheduler and a time source into a requestAnimationFrame loop.
 *
 * Rendering is skipped while the video is paused and nothing changed, so an
 * idle overlay costs (almost) nothing.
 */

import skinsManifest from "@avatars/skins.json";
import { AvatarRenderer } from "../engine/avatarRenderer";
import { MannequinAvatar } from "../engine/mannequinAvatar";
import { mhrSkinLoader } from "../engine/mhrAvatar";
import type { MotionScheduler } from "../engine/motionScheduler";
import { CUSTOM_SKIN_ID, type SkinLoader, type SkinsManifest, SkinRegistry } from "../engine/skinRegistry";

export { CUSTOM_SKIN_ID };
import { vrmSkinLoader } from "../engine/vrmAvatar";

const PROCEDURAL_PALETTES: Record<string, { skin: string; shirt: string; feature: string }> = {
  mannequin: { skin: "#d9c2a7", shirt: "#2f6fde", feature: "#2a2a35" },
  "mannequin-contrast": { skin: "#f1e3d3", shirt: "#15171c", feature: "#0b0b0f" },
};

export const proceduralSkinLoader: SkinLoader = async (entry) =>
  new MannequinAvatar(entry.skin_id, PROCEDURAL_PALETTES[entry.skin_id] ?? PROCEDURAL_PALETTES.mannequin);

export function createSkinRegistry(resolveFile: (file: string) => string, customVrmUrl?: string): {
  registry: SkinRegistry;
  errors: string[];
} {
  const registry = new SkinRegistry({ resolveFile })
    .registerLoader("procedural", proceduralSkinLoader)
    .registerLoader("vrm", vrmSkinLoader)
    .registerLoader("mhr", mhrSkinLoader);
  const errors = registry.loadManifest(skinsManifest as SkinsManifest);
  if (customVrmUrl) {
    registry.registerSkin({
      skin_id: CUSTOM_SKIN_ID,
      display_name: "Custom VRM (URL)",
      kind: "vrm",
      url: customVrmUrl,
      license: "user-provided",
      author: "user",
    });
  }
  return { registry, errors };
}

/** Time per frame spent on getting upcoming signs ready. */
const PREPARE_BUDGET_MS = 3;

export interface StageOptions {
  canvas: HTMLCanvasElement;
  scheduler: MotionScheduler;
  /** Current timeline position in ms. */
  now(): number;
  isPlaying(): boolean;
  registry: SkinRegistry;
  onActive?(info: ReturnType<MotionScheduler["describe"]>): void;
}

export class AvatarStage {
  private readonly renderer: AvatarRenderer;
  private raf = 0;
  private lastWall = 0;
  private lastTimeline = Number.NaN;
  private dirty = true;
  private lastLabel = "";
  private loadToken = 0;
  private registryRef: SkinRegistry;
  currentSkinId: string | null = null;

  constructor(private readonly opts: StageOptions) {
    this.renderer = new AvatarRenderer(opts.canvas);
    this.registryRef = opts.registry;
  }

  get registry(): SkinRegistry {
    return this.registryRef;
  }

  /** Replaces the skin registry (e.g. after the custom VRM URL changed). */
  setRegistry(registry: SkinRegistry): void {
    this.registryRef = registry;
  }

  resize(width: number, height: number): void {
    this.renderer.resize(width, height);
    this.dirty = true;
  }

  /** Toggles the face close-up inset. */
  setFaceCloseUp(on: boolean): void {
    if (this.renderer.faceInset === on) return;
    this.renderer.faceInset = on;
    this.dirty = true;
  }

  /** Loads a skin (falling back to the default) and swaps it in. */
  async setSkin(skinId: string | null): Promise<{ skinId: string; fallbackReason?: string }> {
    const token = ++this.loadToken;
    const result = await this.registryRef.load(skinId);
    if (token !== this.loadToken) {
      result.rig.dispose();
      return { skinId: result.skinId, fallbackReason: "superseded" };
    }
    await this.renderer.warmUp(result.rig);
    if (token !== this.loadToken) {
      result.rig.dispose();
      return { skinId: result.skinId, fallbackReason: "superseded" };
    }
    this.renderer.setAvatar(result.rig);
    this.currentSkinId = result.skinId;
    this.dirty = true;
    return { skinId: result.skinId, fallbackReason: result.fallbackReason };
  }

  invalidate(): void {
    this.dirty = true;
  }

  start(): void {
    if (this.raf) return;
    this.lastWall = performance.now();
    const loop = (wall: number) => {
      this.raf = requestAnimationFrame(loop);
      const dt = Math.min(0.1, Math.max(0, (wall - this.lastWall) / 1000));
      this.lastWall = wall;
      const t = this.opts.now();
      const changed = t !== this.lastTimeline;
      if (!changed && !this.dirty && !this.opts.isPlaying()) return;
      this.lastTimeline = t;
      this.dirty = false;
      this.renderer.applyPose(this.opts.scheduler.sample(t));
      this.renderer.render(dt);
      const frameStart = performance.now();
      this.opts.scheduler.prepare(t, () => performance.now() - frameStart < PREPARE_BUDGET_MS);
      const info = this.opts.scheduler.describe(t);
      const label = info ? `${info.cueId}|${info.label}|${info.letter}` : "";
      if (label !== this.lastLabel) {
        this.lastLabel = label;
        this.opts.onActive?.(info);
      }
    };
    this.raf = requestAnimationFrame(loop);
  }

  stop(): void {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
  }

  dispose(): void {
    this.stop();
    this.loadToken++; // drop an avatar that is still loading
    this.renderer.dispose();
  }
}
