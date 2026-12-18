import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { PerspectiveCamera, Vector3 } from "three";
import { describe, expect, it } from "vitest";
import type { SignClip, SignScore } from "@youtube4all/sign-dsl";
import { palmPosition } from "@/core/engine/kinematics";
import { MannequinAvatar } from "@/core/engine/mannequinAvatar";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { faceCameraFrame, faceInsetRect, fitSigningSpace } from "@/core/engine/signingSpace";
import { DEFAULT_SETTINGS, sanitizeSettings } from "@/core/settings";

describe("face close-up inset", () => {
  it("sits in the top-right corner, scales with the canvas and disappears when too small", () => {
    expect(faceInsetRect(300, 320)).toEqual({ x: 300 - 72 - 6, y: 6, size: 72 });
    expect(faceInsetRect(1000, 900)!.size).toBe(150);
    expect(faceInsetRect(170, 400)).toBeNull();
  });

  it("aims the face camera at the mannequin's face", () => {
    const rig = new MannequinAvatar();
    rig.root.updateMatrixWorld(true);
    const head = rig.getBone("head")!.getWorldPosition(new Vector3());
    const f = faceCameraFrame([head.x, head.y, head.z], rig.eyeHeight);
    const cam = new PerspectiveCamera(22, 1, 0.05, 10);
    cam.position.set(...f.position);
    cam.lookAt(...f.target);
    cam.updateMatrixWorld();
    // Eyes (head joint + ~0.115 m) near the middle, chin/neck low, skull top in frame.
    const eyes = new Vector3(head.x, head.y + 0.115, head.z + 0.09).project(cam);
    expect(Math.abs(eyes.x)).toBeLessThan(0.05);
    expect(Math.abs(eyes.y)).toBeLessThan(0.3);
    expect(new Vector3(head.x, head.y + 0.21, head.z).project(cam).y).toBeLessThan(1);
    rig.dispose();
  });

  it("rarely has a hand behind it (< 0.5% of stroke frames over the whole pack)", { timeout: 60_000 }, () => {
    const dir = join(import.meta.dirname, "../../../packs/asl-starter/clips");
    const [w, h] = [345, 360];
    const cam = new PerspectiveCamera(30, w / h, 0.05, 30);
    const f = fitSigningSpace(30, w / h, 1.65);
    cam.position.set(...f.position);
    cam.lookAt(...f.target);
    cam.updateMatrixWorld();
    cam.updateProjectionMatrix();
    const r = faceInsetRect(w, h)!;
    let total = 0;
    let hidden = 0;
    for (const file of readdirSync(dir)) {
      const clip = JSON.parse(readFileSync(join(dir, file), "utf8")) as SignClip;
      for (const locus of ["center", "high_center"] as const) {
        const s = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
        s.addScore({
          version: "1.0",
          language: "ASL",
          cue_id: "c",
          cue_start_ms: 1000,
          cue_end_ms: 1000 + clip.duration_ms,
          source_text: "",
          clauses: [
            {
              non_manual: { sentence_type: "statement", eyebrows: "neutral", head_motion: "neutral", negation: false, intensity: 0.5, mouth_morpheme: "neutral" },
              tokens: [{ kind: "sign", sign_id: clip.sign_id, start_ms: 1000, end_ms: 1000 + clip.duration_ms, locus, dominant_hand: clip.anchor_hand ?? "right" }],
            },
          ],
        } as SignScore);
        for (let t = 1000; t < 1000 + clip.duration_ms; t += 60) {
          const bones = s.sample(t).bones;
          total++;
          const covered = (["right", "left"] as const).some((side) => {
            const n = new Vector3(...palmPosition(side, bones)).project(cam);
            return (n.x + 1) * 0.5 * w > r.x - 8 && (1 - n.y) * 0.5 * h < r.y + r.size + 8;
          });
          if (covered) hidden++;
        }
      }
    }
    expect(hidden / total).toBeLessThan(0.005);
  });
});

describe("expressive mannequin face", () => {
  it("raises / furrows the brows visibly and opens the mouth cavity only when the jaw opens", () => {
    const rig = new MannequinAvatar();
    const brow = () => rig.root.getObjectByName("head")!.children.filter((c) => (c as { geometry?: { type: string } }).geometry?.type === "BoxGeometry");
    const browY = () => brow()[0]!.position.y;
    rig.update(0);
    const neutral = browY();
    rig.setExpression("browInnerUp", 1);
    rig.setExpression("browOuterUpLeft", 1);
    rig.update(0);
    expect(browY() - neutral).toBeGreaterThan(0.015); // ~2 cm: readable at overlay size
    rig.setExpression("browInnerUp", 0);
    rig.setExpression("browOuterUpLeft", 0);
    rig.setExpression("browDownLeft", 1);
    rig.update(0);
    expect(browY()).toBeLessThan(neutral);

    const cavity = () => rig.root.getObjectByName("head")!.children.find((c) => (c as { geometry?: { type: string } }).geometry?.type === "CircleGeometry")!;
    expect(cavity().visible).toBe(false);
    rig.setExpression("jawOpen", 0.6);
    rig.update(0);
    expect(cavity().visible).toBe(true);
    rig.dispose();
  });
});

describe("faceCloseUp setting", () => {
  it("defaults on and survives sanitization", () => {
    expect(DEFAULT_SETTINGS.faceCloseUp).toBe(true);
    expect(sanitizeSettings({ faceCloseUp: false }).faceCloseUp).toBe(false);
    expect(sanitizeSettings({ faceCloseUp: "no" }).faceCloseUp).toBe(true);
  });
});
