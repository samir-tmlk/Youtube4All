/**
 * Writes how the joints of the realistic avatar move in real poses, for fitting joint weights:
 * every letter and digit on both hands, and three moments of every sign of the pack.
 * Output: 32-bit floats, one row-major 3x4 skinning matrix per pose and joint, and a .json with their names.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip } from "@youtube4all/sign-dsl";
import { Matrix4, type Object3D } from "three";
import { ALPHABET } from "@/core/engine/alphabet";
import { letterBones } from "@/core/engine/fingerspeller";
import { type Pose, mirrorPose } from "@/core/engine/pose";
import { capture, soloScore } from "@/capture/performance";
import { SkinnedMeshes } from "../../../tests/helpers/skinnedMeshes";

const MOMENTS = [0.15, 0.5, 0.85];
const FPS = 100;

interface Rigged {
  joints: Object3D[];
  inverseBind: Matrix4[];
}

function signPoses(file: string): Pose[] {
  const clip = JSON.parse(readFileSync(file, "utf8")) as SignClip;
  const c = capture([soloScore(clip)], () => clip, FPS);
  const { start_ms, end_ms } = c.tokens[0]!;
  return MOMENTS.map((at) => c.sample(Math.round(((start_ms + at * (end_ms - start_ms)) * FPS) / 1000)));
}

export function main([pack, avatar, out]: string[]): void {
  const body = new SkinnedMeshes(resolve(avatar!));
  const { joints, inverseBind } = body as unknown as Rigged;
  const names: string[] = [];
  const data: number[] = [];
  const add = (name: string, pose: Pose) => {
    // Bones a pose leaves out go back to the engine's rest, as in the renderer.
    body.rig.root.traverse((o) => void (o.name.startsWith("proxy_") && o.quaternion.identity()));
    body.pose(pose);
    names.push(name);
    joints.forEach((j, i) => {
      const e = new Matrix4().multiplyMatrices(j.matrixWorld, inverseBind[i]!).elements;
      for (let r = 0; r < 3; r++) data.push(e[r]!, e[4 + r]!, e[8 + r]!, e[12 + r]!);
    });
  };
  for (const ch of Object.keys(ALPHABET)) {
    const right: Pose = { bones: letterBones(ch), expressions: {} };
    add(`letter ${ch}`, { bones: { ...right.bones, ...mirrorPose(right).bones }, expressions: {} });
  }
  const { signs } = JSON.parse(readFileSync(resolve(pack!, "manifest.json"), "utf8")) as { signs: { sign_id: string; clip_path: string }[] };
  for (const { sign_id, clip_path } of signs) {
    signPoses(resolve(pack!, clip_path)).forEach((pose, i) => add(`${sign_id} ${MOMENTS[i]}`, pose));
  }
  writeFileSync(out!, new Float32Array(data));
  writeFileSync(`${out!}.json`, JSON.stringify({ poses: names, joints: joints.map((j) => j.name) }));
}
