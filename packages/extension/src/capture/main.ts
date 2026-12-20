/**
 * Page behind `npm run capture` (scripts/capture-avatar.mjs). It draws the
 * avatar frame by frame on a plain background; the script turns the frames into
 * a video. Time never comes from a clock, so a slow computer drops no frames.
 */

import { Color } from "three";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { createSkinRegistry } from "@/core/content/avatarStage";
import { AvatarRenderer } from "@/core/engine/avatarRenderer";
import { type Capture, type CapturedToken, capture, soloScore } from "./performance";

interface Setup {
  skin: string;
  width: number;
  height: number;
  fps: number;
  background: string;
}

const canvas = document.getElementById("stage") as HTMLCanvasElement;
const renderer = new AvatarRenderer(canvas, { maxPixelRatio: 1 });
renderer.faceInset = false;
const clips = new Map<string, SignClip>();
let fps = 30;
let current: Capture;

async function loadClip(id: string): Promise<void> {
  if (clips.has(id)) return;
  const res = await fetch(`./clips/${encodeURIComponent(id)}.json`);
  // 404: the pack has no such sign and the engine fingerspells it.
  if (res.ok) clips.set(id, (await res.json()) as SignClip);
  else if (res.status !== 404) throw new Error(`Clip ${id}: HTTP ${res.status}`);
}

function start(scores: SignScore[]): { frames: number; durationMs: number; tokens: CapturedToken[] } {
  current = capture(scores, (id) => clips.get(id), fps);
  const { frames, durationMs, tokens } = current;
  return { frames, durationMs, tokens };
}

const api = {
  async setUp(o: Setup): Promise<void> {
    fps = o.fps;
    const { registry, errors } = createSkinRegistry((file) => `./avatars/${file}`);
    if (errors.length > 0) throw new Error(errors.join("; "));
    const { rig, skinId, fallbackReason } = await registry.load(o.skin);
    if (skinId !== o.skin) throw new Error(`Avatar ${o.skin}: ${fallbackReason ?? "not found"}`);
    renderer.setAvatar(rig);
    renderer.scene.background = new Color(o.background);
    renderer.resize(o.width, o.height);
  },
  async sign(id: string) {
    clips.clear();
    await loadClip(id);
    const clip = clips.get(id);
    if (!clip) throw new Error(`No clip for ${id}`);
    return start([soloScore(clip)]);
  },
  async scores(scores: SignScore[]) {
    const ids = scores.flatMap((s) => s.clauses.flatMap((c) => c.tokens.flatMap((t) => (t.kind === "sign" ? [t.sign_id] : []))));
    await Promise.all([...new Set(ids)].map(loadClip));
    return start(scores);
  },
  /** JPEG frames `from` up to (not including) `to`, base64. */
  frames(from: number, to: number): string[] {
    const out: string[] = [];
    for (let i = from; i < to; i++) {
      renderer.applyPose(current.sample(i));
      renderer.render(1 / fps);
      out.push(canvas.toDataURL("image/jpeg", 0.95).slice("data:image/jpeg;base64,".length));
    }
    return out;
  },
};

declare global {
  interface Window {
    avatarCapture: typeof api;
  }
}
window.avatarCapture = api;
