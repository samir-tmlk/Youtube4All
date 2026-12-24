/**
 * The meshes of the shipped realistic avatar, skinned on the CPU exactly as the GPU does it
 * (four joint influences per vertex), for tests that look at how two meshes move together.
 * Node has no image decoder, so the file is read directly instead of with GLTFLoader.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Matrix4, Object3D } from "three";
import { MhrAvatar } from "@/core/engine/mhrAvatar";
import type { Pose } from "@/core/engine/pose";

export interface MeshData {
  count: number;
  position: Float32Array;
  normal: Float32Array;
  joints: Uint8Array;
  weights: Float32Array;
}

interface Accessor {
  bufferView: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  normalized?: boolean;
  type: "SCALAR" | "VEC2" | "VEC3" | "VEC4" | "MAT4";
}

const WIDTH = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 } as const;
const SIZE: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };

export const AVATAR_PATH = resolve(import.meta.dirname, "../../../../packs/asl-starter/avatars/woman-a.glb");

export class SkinnedMeshes {
  readonly rig: MhrAvatar;
  readonly meshes: Record<string, MeshData> = {};
  private readonly joints: Object3D[];
  private readonly inverseBind: Matrix4[];

  constructor(path = AVATAR_PATH) {
    const file = readFileSync(path);
    const jsonLength = file.readUInt32LE(12);
    const gltf = JSON.parse(file.subarray(20, 20 + jsonLength).toString("utf8"));
    const bin = file.subarray(28 + jsonLength);
    const read = (index: number): Float64Array => {
      const a = gltf.accessors[index] as Accessor;
      const view = gltf.bufferViews[a.bufferView];
      const width = WIDTH[a.type];
      const size = SIZE[a.componentType]!;
      const stride = view.byteStride ?? width * size;
      const start = (view.byteOffset ?? 0) + (a.byteOffset ?? 0);
      const out = new Float64Array(a.count * width);
      for (let i = 0; i < a.count; i++) {
        for (let k = 0; k < width; k++) out[i * width + k] = component(bin, start + i * stride + k * size, a);
      }
      return out;
    };

    const nodes = (gltf.nodes as { name: string; translation?: number[]; rotation?: number[]; children?: number[] }[]).map((n) => {
      const o = new Object3D();
      o.name = n.name;
      if (n.translation) o.position.fromArray(n.translation);
      if (n.rotation) o.quaternion.fromArray(n.rotation);
      return o;
    });
    gltf.nodes.forEach((n: { children?: number[] }, i: number) => n.children?.forEach((c) => nodes[i]!.add(nodes[c]!)));
    const model = nodes[0]!;
    model.updateMatrixWorld(true);

    const skin = gltf.skins[0];
    const bind = read(skin.inverseBindMatrices);
    this.joints = (skin.joints as number[]).map((j) => nodes[j]!);
    this.inverseBind = this.joints.map((_, i) => new Matrix4().fromArray(bind, i * 16));
    for (const m of gltf.meshes as { name: string; primitives: { attributes: Record<string, number> }[] }[]) {
      const { POSITION, NORMAL, JOINTS_0, WEIGHTS_0 } = m.primitives[0]!.attributes;
      this.meshes[m.name] = {
        count: gltf.accessors[POSITION!].count,
        position: Float32Array.from(read(POSITION!)),
        normal: Float32Array.from(read(NORMAL!)),
        joints: Uint8Array.from(read(JOINTS_0!)),
        weights: Float32Array.from(read(WEIGHTS_0!)),
      };
    }
    this.rig = new MhrAvatar("woman-a", model);
    this.rig.update();
  }

  pose({ bones }: Pose): void {
    for (const [name, q] of Object.entries(bones)) this.rig.getBone(name)?.quaternion.set(q[0], q[1], q[2], q[3]);
    this.rig.update();
  }

  /** Posed positions and unit normals of one mesh, three numbers per vertex. */
  skin(name: string): { position: Float32Array; normal: Float32Array } {
    const mesh = this.meshes[name]!;
    const matrices = this.joints.map((j, i) => new Matrix4().multiplyMatrices(j.matrixWorld, this.inverseBind[i]!).elements);
    const position = new Float32Array(mesh.count * 3);
    const normal = new Float32Array(mesh.count * 3);
    for (let v = 0; v < mesh.count; v++) {
      const [px, py, pz] = [mesh.position[3 * v]!, mesh.position[3 * v + 1]!, mesh.position[3 * v + 2]!];
      const [qx, qy, qz] = [mesh.normal[3 * v]!, mesh.normal[3 * v + 1]!, mesh.normal[3 * v + 2]!];
      let x = 0, y = 0, z = 0, nx = 0, ny = 0, nz = 0;
      for (let k = 0; k < 4; k++) {
        const w = mesh.weights[4 * v + k]!;
        if (!w) continue;
        const e = matrices[mesh.joints[4 * v + k]!]!;
        x += w * (e[0]! * px + e[4]! * py + e[8]! * pz + e[12]!);
        y += w * (e[1]! * px + e[5]! * py + e[9]! * pz + e[13]!);
        z += w * (e[2]! * px + e[6]! * py + e[10]! * pz + e[14]!);
        nx += w * (e[0]! * qx + e[4]! * qy + e[8]! * qz);
        ny += w * (e[1]! * qx + e[5]! * qy + e[9]! * qz);
        nz += w * (e[2]! * qx + e[6]! * qy + e[10]! * qz);
      }
      const length = Math.hypot(nx, ny, nz) || 1;
      position.set([x, y, z], 3 * v);
      normal.set([nx / length, ny / length, nz / length], 3 * v);
    }
    return { position, normal };
  }
}

function component(bin: Buffer, offset: number, a: Accessor): number {
  switch (a.componentType) {
    case 5120:
      return a.normalized ? Math.max(bin.readInt8(offset) / 127, -1) : bin.readInt8(offset);
    case 5121:
      return a.normalized ? bin.readUInt8(offset) / 255 : bin.readUInt8(offset);
    case 5122:
      return a.normalized ? Math.max(bin.readInt16LE(offset) / 32767, -1) : bin.readInt16LE(offset);
    case 5123:
      return a.normalized ? bin.readUInt16LE(offset) / 65535 : bin.readUInt16LE(offset);
    case 5125:
      return bin.readUInt32LE(offset);
    default:
      return bin.readFloatLE(offset);
  }
}
