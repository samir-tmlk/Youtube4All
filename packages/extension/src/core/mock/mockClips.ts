/**
 * Mock Mode clip library.
 *
 * - HELLO comes from the frozen golden fixture.
 * - YOU and WANT (listed in the fixture manifest without clips) are generated
 *   procedurally here as CC0 placeholders so the golden score plays fully.
 *
 * KNOWN CONTRACT ISSUE (reported to the user, see packages/extension/README.md):
 * `sample_sign_clip_hello.json` is authored in the legacy VRM 0.x axis
 * convention (avatar facing -Z). Played literally in VRM 1.0 normalized space,
 * as the contract specifies, its rest keyframe lifts the right hand above the
 * head. Until the fixture is corrected at a sync checkpoint, Mock Mode converts
 * it with `(x, y, z, w) -> (-x, y, -z, w)`. Live clips from the backend are
 * always used as-is.
 */

import type { QuaternionKeyframe, SignClip } from "@youtube4all/sign-dsl";
import { type Quat, fromEuler, normalize } from "../math/quat";
import { handshapeToBones, type Handshape } from "../engine/handshapes";
import { mirrorPose } from "../engine/pose";
import { FIXTURE_HELLO_CLIP } from "./fixtures";

/** Toggle for the VRM 0.x -> 1.0 compatibility shim on the HELLO fixture. */
export const HELLO_FIXTURE_NEEDS_VRM0_SHIM = true;

/** Converts a quaternion from the VRM 0.x (facing -Z) frame to VRM 1.0 (facing +Z). */
export function vrm0ToVrm1(q: readonly number[]): Quat {
  return [-q[0]!, q[1]!, -q[2]!, q[3]!];
}

function convertClipAxes(clip: SignClip): SignClip {
  const bone_tracks: SignClip["bone_tracks"] = {};
  for (const [bone, track] of Object.entries(clip.bone_tracks)) {
    bone_tracks[bone] = track.map((k) => ({ t_ms: k.t_ms, q: vrm0ToVrm1(k.q) }));
  }
  return { ...clip, bone_tracks };
}

const round5 = (v: number) => Math.round(v * 1e5) / 1e5;

type BoneKeys = Record<string, Quat>;

/** Builds a schema-valid clip from pose keyframes (bone maps). */
function buildClip(
  signId: string,
  durationMs: number,
  anchor: "right" | "both",
  keys: Array<{ t: number; bones: BoneKeys }>,
): SignClip {
  const tracks: Record<string, QuaternionKeyframe[]> = {};
  for (const { t, bones } of keys) {
    for (const [bone, q] of Object.entries(bones)) {
      const n = normalize(q);
      (tracks[bone] ??= []).push({
        t_ms: Math.round(t),
        q: [round5(n[0]), round5(n[1]), round5(n[2]), round5(n[3])],
      });
    }
  }
  return {
    version: "1.0",
    sign_id: signId,
    language: "ASL",
    fps: 30,
    duration_ms: durationMs,
    license: "CC0-1.0",
    source: "procedural",
    anchor_hand: anchor,
    bone_tracks: tracks,
  };
}

function bothHands(bones: BoneKeys): BoneKeys {
  return { ...bones, ...mirrorPose({ bones, expressions: {} }).bones };
}

const INDEX_POINT: Handshape = {
  index: [0, 0, 0],
  middle: [1, 1, 0.9],
  ring: [1, 1, 0.9],
  little: [1, 1, 0.9],
  spread: 0,
  thumb: { abduct: 0, oppose: 0.85, curl: 0.6 },
};

const claw = (c: number): Handshape => ({
  index: [0.25 * c + 0.1, 0.6 * c, 0.5 * c],
  middle: [0.25 * c + 0.1, 0.6 * c, 0.5 * c],
  ring: [0.25 * c + 0.1, 0.6 * c, 0.5 * c],
  little: [0.25 * c + 0.1, 0.6 * c, 0.5 * c],
  spread: 0.8,
  thumb: { abduct: 0.7, oppose: 0.2, curl: 0.3 * c },
});

/** YOU: index finger points at the addressee with a short forward push. */
function buildYou(): SignClip {
  const arm = (extend: number): BoneKeys => ({
    rightUpperArm: fromEuler(-1.113, -0.495, 1.067),
    rightLowerArm: fromEuler(1.394, 1.41 + 0.25 * (1 - extend), 0),
    rightHand: fromEuler(0.721, -0.526, 0.156),
    ...handshapeToBones(INDEX_POINT),
  });
  return buildClip("YOU", 450, "right", [
    { t: 0, bones: arm(0) },
    { t: 180, bones: arm(1) },
    { t: 450, bones: arm(1) },
  ]);
}

/** WANT: both clawed hands, palms up, pull toward the body. */
function buildWant(): SignClip {
  const start: BoneKeys = {
    rightUpperArm: fromEuler(-1.419, -1.571, 0.388),
    rightLowerArm: fromEuler(1.593, 1.189, 0),
    rightHand: fromEuler(-1.434, -0.004, 0.243),
    ...handshapeToBones(claw(0.3)),
  };
  const end: BoneKeys = {
    rightUpperArm: fromEuler(-1.183, -1.571, 0.166),
    rightLowerArm: fromEuler(1.6, 1.747, 0),
    rightHand: fromEuler(-1.411, -0.187, 0.356),
    ...handshapeToBones(claw(1)),
  };
  return buildClip("WANT", 650, "both", [
    { t: 0, bones: bothHands(start) },
    { t: 120, bones: bothHands(start) },
    { t: 520, bones: bothHands(end) },
    { t: 650, bones: bothHands(end) },
  ]);
}

let library: Map<string, SignClip> | null = null;

/** All clips available in Mock Mode, keyed by sign_id. */
export function mockClipLibrary(): Map<string, SignClip> {
  if (!library) {
    const hello = HELLO_FIXTURE_NEEDS_VRM0_SHIM ? convertClipAxes(FIXTURE_HELLO_CLIP) : FIXTURE_HELLO_CLIP;
    library = new Map([
      ["HELLO", hello],
      ["YOU", buildYou()],
      ["WANT", buildWant()],
    ]);
  }
  return library;
}

export function getMockClip(signId: string): SignClip | undefined {
  return mockClipLibrary().get(signId.toUpperCase());
}
