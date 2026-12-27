import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { Box3, type Mesh, PerspectiveCamera, Vector3 } from "three";
import { describe, expect, it } from "vitest";
import type { SignClip, SignScore, SpatialLocus } from "@youtube4all/sign-dsl";
import { palmPosition, worldTransform } from "@/core/engine/kinematics";
import { MannequinAvatar } from "@/core/engine/mannequinAvatar";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import { chestCurve, FRAMING_BOX, PALM_LIMITS, constrainPalm, fitSigningSpace, softLimit } from "@/core/engine/signingSpace";
import { angleBetween } from "@/core/math/quat";
import type { Vec3 } from "@/core/math/quat";

const PACK_CLIPS_DIR = join(import.meta.dirname, "../../../packs/asl-starter/clips");
const clips: SignClip[] = readdirSync(PACK_CLIPS_DIR)
  .filter((f) => f.endsWith(".signclip.json"))
  .map((f) => JSON.parse(readFileSync(join(PACK_CLIPS_DIR, f), "utf8")) as SignClip);

function score(clip: SignClip, locus: SpatialLocus): SignScore {
  return {
    version: "1.0",
    language: "ASL",
    cue_id: "c",
    cue_start_ms: 1000,
    cue_end_ms: 1000 + clip.duration_ms,
    source_text: clip.sign_id,
    clauses: [
      {
        non_manual: {
          sentence_type: "statement",
          eyebrows: "neutral",
          head_motion: "neutral",
          negation: false,
          intensity: 0.5,
          mouth_morpheme: "neutral",
        },
        tokens: [
          {
            kind: "sign",
            sign_id: clip.sign_id,
            start_ms: 1000,
            end_ms: 1000 + clip.duration_ms,
            locus,
            dominant_hand: clip.anchor_hand ?? "right",
          },
        ],
      },
    ],
  };
}

describe("soft signing-space limits", () => {
  it("is the identity below the knee, monotonic, C1-continuous and bounded", () => {
    expect(softLimit(0.3, 0.46, 0.58)).toBe(0.3);
    let prev = softLimit(0.4, 0.46, 0.58);
    let prevSlope = 1;
    for (let v = 0.401; v < 1.5; v += 0.001) {
      const cur = softLimit(v, 0.46, 0.58);
      const slope = (cur - prev) / 0.001;
      expect(cur).toBeGreaterThanOrEqual(prev);
      expect(cur).toBeLessThan(0.58);
      expect(Math.abs(slope - prevSlope)).toBeLessThan(0.02);
      prev = cur;
      prevSlope = slope;
    }
  });

  it("converts lateral excess into forward reach and leaves central palms untouched", () => {
    expect(constrainPalm([-0.2, 1.3, 0.3])).toEqual([-0.2, 1.3, 0.3]);
    const p = constrainPalm([-0.8, 1.2, 0.1]);
    expect(p[0]).toBeGreaterThan(-PALM_LIMITS.lateralMax);
    expect(p[2]).toBeGreaterThan(0.1);
  });
});

describe("every starter-pack clip stays inside the signing space and the camera frame", () => {
  const LOCI: SpatialLocus[] = ["center", "left_far", "right_far", "high_center", "addressee"];

  it("bounds palms on every pack clip x loci while keeping motion continuous", { timeout: 120_000 }, () => {
    // Millions of comparisons: `expect` is only called for one that fails, it is slow.
    const below = (value: number, limit: number, where: () => string) => {
      if (!(value < limit)) expect(value, where()).toBeLessThan(limit);
    };
    expect(clips.length).toBeGreaterThanOrEqual(64);
    for (const clip of clips) {
      for (const locus of LOCI) {
        // The limits hold before the torso turns with the arms; the tests below include that.
        const s = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false, bodyLanguage: false });
        s.addScore(score(clip, locus));
        let prev = s.sample(500).bones;
        for (let t = 510; t < 1500 + clip.duration_ms; t += 10) {
          const bones = s.sample(t).bones;
          for (const side of ["right", "left"] as const) {
            const p = palmPosition(side, bones);
            below(Math.abs(p[0]), PALM_LIMITS.lateralMax + 0.01, () => `${clip.sign_id}/${locus}@${t}`);
            below(p[1], PALM_LIMITS.highMax + 0.01, () => `${clip.sign_id}/${locus}@${t}`);
            // Visible speed: palms stay under 5 m/s (human peak ~3-4 m/s) at every locus.
            const pPrev = palmPosition(side, prev);
            below(Math.hypot(p[0] - pPrev[0], p[1] - pPrev[1], p[2] - pPrev[2]), 0.05, () => `${clip.sign_id}/${locus}@${t} palm`);
            // Joints: Track B's QC limit (DEFAULT_MAX_ANGULAR_VELOCITY_RAD_S = 18 rad/s) when the
            // clip plays as authored; loci IK on a folded arm may legitimately go faster, but
            // never pop (the bugs this guards against were 40-80 rad/s).
            const maxJoint = locus === "center" ? 0.18 : 0.3;
            for (const bone of [`${side}UpperArm`, `${side}LowerArm`]) {
              below(angleBetween(prev[bone]!, bones[bone]!), maxJoint, () => `${clip.sign_id}/${locus}@${t} ${bone}`);
            }
          }
          prev = bones;
        }
      }
    }
  });

  it("fits the framing box at any overlay aspect, and every sampled palm/elbow projects on screen", { timeout: 30_000 }, () => {
    for (const aspect of [0.5, 0.77, 0.96, 1.33, 1.78]) {
      const cam = new PerspectiveCamera(30, aspect, 0.05, 30);
      const f = fitSigningSpace(30, aspect);
      cam.position.set(...f.position);
      cam.lookAt(...f.target);
      cam.updateMatrixWorld();
      cam.updateProjectionMatrix();
      const ndc = (p: Vec3) => new Vector3(...p).project(cam);
      const b = FRAMING_BOX;
      let maxX = 0;
      let maxY = 0;
      for (const x of [-b.halfWidth, b.halfWidth]) {
        for (const y of [b.minY, b.maxY]) {
          const n = ndc([x, y, b.nearZ]);
          maxX = Math.max(maxX, Math.abs(n.x));
          maxY = Math.max(maxY, Math.abs(n.y));
        }
      }
      expect(maxX).toBeLessThanOrEqual(1);
      expect(maxY).toBeLessThanOrEqual(1);
      // Tight: the box fills at least one dimension (no needless zoom-out).
      expect(Math.max(maxX, maxY)).toBeGreaterThan(0.9);

      for (const clip of clips) {
        const s = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
        s.addScore(score(clip, "center"));
        for (let t = 900; t < 1100 + clip.duration_ms; t += 40) {
          const bones = s.sample(t).bones;
          for (const side of ["right", "left"] as const) {
            for (const p of [palmPosition(side, bones), worldTransform(`${side}LowerArm`, bones).position]) {
              const n = ndc(p);
              expect(Math.abs(n.x), `${clip.sign_id}@${t} aspect ${aspect}`).toBeLessThan(1);
              expect(Math.abs(n.y), `${clip.sign_id}@${t} aspect ${aspect}`).toBeLessThan(1);
            }
          }
        }
      }
    }
  });
  /** Worst case for stale caches or bad authoring: both arms stiffly out in T-pose. */
  const T_POSE_CLIP: SignClip = {
    version: "1.0",
    sign_id: "TPOSE",
    language: "ASL",
    fps: 30,
    duration_ms: 600,
    license: "CC0-1.0",
    source: "procedural",
    anchor_hand: "both",
    stroke: { start_ms: 0, end_ms: 600 },
    bone_tracks: Object.fromEntries(
      ["rightUpperArm", "rightLowerArm", "leftUpperArm", "leftLowerArm"].map((b) => [
        b,
        [
          { t_ms: 0, q: [0, 0, 0, 1] },
          { t_ms: 600, q: [0, 0, 0, 1] },
        ],
      ]),
    ),
    expression_tracks: {},
  } as unknown as SignClip;

  it("keeps the rendered mannequin (fingertips included) inside the overlay for every clip and locus", { timeout: 60_000 }, () => {
    const rig = new MannequinAvatar();
    const meshes: Mesh[] = [];
    rig.root.traverse((o) => {
      if ((o as Mesh).isMesh) meshes.push(o as Mesh);
    });
    const box = new Box3();
    const v = new Vector3();
    const loci: SpatialLocus[] = ["center", "left_far", "right_far", "high_center", "addressee"];
    for (const aspect of [0.6, 1.78]) {
      const cam = new PerspectiveCamera(30, aspect, 0.05, 30);
      const f = fitSigningSpace(30, aspect, rig.eyeHeight);
      cam.position.set(...f.position);
      cam.lookAt(...f.target);
      cam.updateMatrixWorld();
      cam.updateProjectionMatrix();
      for (const clip of [...clips, T_POSE_CLIP]) {
        for (const locus of loci) {
          const s = new MotionScheduler({ clips: { getClip: () => clip }, breathing: false });
          s.addScore(score(clip, locus));
          let maxX = 0;
          let maxY = -1;
          let minY = 1;
          for (let t = 900; t < 1100 + clip.duration_ms; t += 80) {
            const bones = s.sample(t).bones;
            for (const [name, q] of Object.entries(bones)) rig.getBone(name)?.quaternion.set(q[0], q[1], q[2], q[3]);
            rig.root.updateMatrixWorld(true);
            for (const m of meshes) {
              box.setFromObject(m);
              for (const x of [box.min.x, box.max.x]) {
                for (const y of [box.min.y, box.max.y]) {
                  for (const z of [box.min.z, box.max.z]) {
                    v.set(x, y, z).project(cam);
                    maxX = Math.max(maxX, Math.abs(v.x));
                    maxY = Math.max(maxY, v.y);
                    minY = Math.min(minY, v.y);
                  }
                }
              }
            }
            for (const name of Object.keys(bones)) rig.getBone(name)?.quaternion.identity();
          }
          // Widest signs at the far loci come close to the sides; the top keeps a margin.
          // Resting hands may sit low (under the gloss label) but must stay in the canvas.
          const at = `${clip.sign_id}/${locus} aspect ${aspect}`;
          expect(maxX, at).toBeLessThan(0.97);
          expect(maxY, at).toBeLessThan(0.92);
          expect(minY, at).toBeGreaterThan(-0.98);
        }
      }
    }
    rig.dispose();
  });
});

describe("the chest rule follows the body's shape", () => {
  // Front of the realistic avatar's shirt (m) at breast height, by distance from its middle.
  const SHIRT: [number, number][] = [[0, 0.13], [0.09, 0.124], [0.11, 0.111], [0.13, 0.091], [0.15, 0.065], [0.17, 0.009]];

  it("curves back at the sides, but never behind the shirt", () => {
    let last = -1;
    for (const [x, front] of SHIRT) {
      const drop = chestCurve([x, 1.25, 0]);
      expect(drop, `at ${x}`).toBeLessThanOrEqual(0.13 - front + 0.002);
      expect(drop).toBeGreaterThanOrEqual(last);
      expect(chestCurve([-x, 1.25, 0])).toBe(drop);
      last = drop;
    }
    expect(last).toBeGreaterThan(0.05);
  });

  it("slopes back towards the neck, but never behind the shirt", () => {
    for (const [y, front] of [[1.3, 0.13], [1.35, 0.118], [1.4, 0.095], [1.44, 0.066]] as const) {
      expect(chestCurve([0, y, 0]), `at ${y}`).toBeLessThanOrEqual(0.13 - front + 0.002);
    }
    expect(chestCurve([0, 1.44, 0])).toBeGreaterThan(0.05);
  });

  it("leaves the hips as wide as they are", () => {
    expect(chestCurve([0.2, 0.95, 0])).toBe(0);
  });
});
