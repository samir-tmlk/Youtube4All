/**
 * Page behind `npm run stills` (scripts/avatar-stills.mjs): draws labelled pictures of the avatars side by
 * side, with the renderer, light and small-size sharpening of the extension.
 */

import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { Mesh, type MeshStandardMaterial, Vector3 } from "three";
import { createSkinRegistry } from "@/core/content/avatarStage";
import { AvatarRenderer } from "@/core/engine/avatarRenderer";
import { ARKIT_BLENDSHAPES } from "@/core/engine/expressionMapper";
import type { Pose } from "@/core/engine/pose";
import { capture, soloScore } from "./performance";

/** `overlay` is what the extension shows; the others are close-ups for checking details. */
type View = "overlay" | "face" | "profile" | "mouth" | "body" | "rightHand" | "leftHand" | "sleeves" | "head";

export interface Still {
  avatar: string;
  label: string;
  view: View;
  /** A sign of the pack or a fingerspelled letter, `at` this share of its stroke; neither: the waiting pose. */
  sign?: string;
  spell?: string;
  at?: number;
  /** For a close-up of your own: a bone to look at, the direction to look from and the height it shows (m). */
  close?: { at: string | [number, number, number]; from: [number, number, number]; fits: number };
  /** Draws the triangles instead of the surface. */
  wire?: boolean;
  /** Face shapes on top of the pose. */
  shapes?: Record<string, number>;
}

export interface Sheet {
  columns: number;
  width: number;
  height: number;
  background: string;
  stills: Still[];
}

const FPS = 100;
const LABEL_PX = 22;

/** What a close-up looks at, from where, and how much of it fits the height (m). */
const CLOSE_UPS: Record<Exclude<View, "overlay">, { at: string | [number, number, number]; from: [number, number, number]; fits: number }> = {
  face: { at: [0, 1.605, 0.08], from: [0, 0.02, 1], fits: 0.27 },
  profile: { at: [0, 1.62, 0.04], from: [1, 0.05, 0.75], fits: 0.32 },
  head: { at: [0, 1.64, 0.02], from: [-0.8, 0.25, 0.8], fits: 0.4 },
  mouth: { at: [0, 1.565, 0.1], from: [0, 0.05, 1], fits: 0.1 },
  body: { at: [0, 0.9, 0], from: [0, 0.05, 1], fits: 1.95 },
  sleeves: { at: [0, 1.36, 0], from: [0.35, 0.1, 1], fits: 0.62 },
  rightHand: { at: "rightMiddleProximal", from: [-0.15, 0.1, 1], fits: 0.24 },
  leftHand: { at: "leftMiddleProximal", from: [0.15, 0.1, 1], fits: 0.24 },
};

const canvas = document.createElement("canvas");
const renderer = new AvatarRenderer(canvas);

function spelling(text: string): SignScore {
  return {
    version: "1.0",
    language: "ASL",
    cue_id: text,
    cue_start_ms: 0,
    cue_end_ms: 800,
    source_text: "",
    clauses: [
      {
        non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5 },
        tokens: [{ kind: "fingerspell", text, start_ms: 0, end_ms: 800, locus: "center", dominant_hand: "right" }],
      },
    ],
  };
}

async function poseOf({ sign, spell, at = 0.5 }: Still): Promise<Pose> {
  let score: SignScore;
  const clips = new Map<string, SignClip>();
  if (sign) {
    const res = await fetch(`./clips/${encodeURIComponent(sign)}.json`);
    if (!res.ok) throw new Error(`No clip for ${sign}`);
    const clip = (await res.json()) as SignClip;
    clips.set(sign, clip);
    score = soloScore(clip);
  } else score = spelling(spell ?? "A");
  const performance = capture([score], (id) => clips.get(id), FPS);
  if (!sign && !spell) return performance.sample(0);
  const { start_ms, end_ms } = performance.tokens[0]!;
  return performance.sample(Math.round(((start_ms + at * (end_ms - start_ms)) * FPS) / 1000));
}

function aim({ view, close }: Still): void {
  if (view === "overlay") return; // framed by resize(), as in the extension
  const { at, from, fits } = close ?? CLOSE_UPS[view];
  const target = new Vector3();
  if (typeof at === "string") renderer.avatar!.getBone(at)!.getWorldPosition(target);
  else target.set(...at);
  const { camera } = renderer;
  const distance = fits / 2 / Math.tan((camera.fov * Math.PI) / 360);
  camera.position.copy(new Vector3(...from).normalize().multiplyScalar(distance).add(target));
  camera.lookAt(target);
  camera.updateMatrixWorld();
}

const api = {
  shapeNames: () => ARKIT_BLENDSHAPES,
  /** The whole sheet as a base64 PNG. */
  async draw({ columns, width, height, background, stills }: Sheet): Promise<string> {
    const { registry, errors } = createSkinRegistry((file) => `./avatars/${file}`);
    if (errors.length > 0) throw new Error(errors.join("; "));
    const sheet = document.createElement("canvas");
    sheet.width = columns * width;
    sheet.height = Math.ceil(stills.length / columns) * (height + LABEL_PX);
    const g = sheet.getContext("2d")!;
    g.fillStyle = "#1d2026";
    g.fillRect(0, 0, sheet.width, sheet.height);
    g.font = "14px sans-serif";
    g.imageSmoothingQuality = "high";
    for (const avatar of new Set(stills.map((s) => s.avatar))) {
      const { rig, skinId, fallbackReason } = await registry.load(avatar);
      if (skinId !== avatar) throw new Error(`Avatar ${avatar}: ${fallbackReason ?? "not found"}`);
      await renderer.warmUp(rig);
      renderer.setAvatar(rig);
      for (const [i, still] of stills.entries()) {
        if (still.avatar !== avatar) continue;
        const pose = await poseOf(still);
        const unknown = Object.keys(still.shapes ?? {}).filter((s) => !rig.expressionNames.includes(s));
        renderer.applyPose({ bones: pose.bones, expressions: { ...(still.shapes ? {} : pose.expressions), ...still.shapes } });
        renderer.faceInset = still.view === "overlay";
        renderer.resize(width, height);
        rig.update(0);
        aim(still);
        rig.root.traverse((o) => {
          if (o instanceof Mesh) for (const m of [o.material].flat()) (m as MeshStandardMaterial).wireframe = still.wire ?? false;
        });
        renderer.render(0);
        const [x, y] = [(i % columns) * width, Math.floor(i / columns) * (height + LABEL_PX)];
        g.fillStyle = background;
        g.fillRect(x, y, width, height);
        g.drawImage(canvas, x, y, width, height);
        g.fillStyle = unknown.length > 0 ? "#ff8a80" : "#e8eaed";
        g.fillText(still.label + (unknown.length > 0 ? " (missing)" : ""), x + 6, y + height + 15, width - 12);
      }
    }
    return sheet.toDataURL("image/png").slice("data:image/png;base64,".length);
  },
};

declare global {
  interface Window {
    avatarStills: typeof api;
  }
}
window.avatarStills = api;
