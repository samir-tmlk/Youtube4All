/**
 * Collision body of the shipped realistic avatar, measured from its own mesh:
 * a capsule per finger bone and palm ray, plus the outline of the torso and head.
 * Node has no image decoder, so the file is read directly instead of with GLTFLoader.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Matrix4, Object3D, Vector3 } from "three";
import { segmentDistance } from "@/core/engine/armContact";
import { MhrAvatar } from "@/core/engine/mhrAvatar";
import type { Pose } from "@/core/engine/pose";
import type { Vec3 } from "@/core/math/quat";

interface GltfNode {
  name: string;
  translation?: [number, number, number];
  children?: number[];
}

interface Vertex {
  position: Vector3;
  joint: string;
}

interface Capsule {
  finger: string;
  from: Object3D;
  to: Object3D;
  radius: number;
}

export interface Overlap {
  /** How deep the surfaces are inside each other (m). */
  depth: number;
  parts: string;
}

const FINGERS = ["thumb", "index", "middle", "ring", "pinky"] as const;
const ANGLE_BINS = 24;
const HEIGHT_BIN_M = 0.025;
const TILT_BINS = 12;
const TORSO_JOINTS = /^(c_spine\d|c_neck.*|[rl]_clavicle|root)$/;
const LEG_JOINTS = /^([rl])_upleg/;
const HEAD_JOINTS = /^(c_head|c_jaw)$/;

function readGlb(path: string) {
  const file = readFileSync(path);
  const jsonLength = file.readUInt32LE(12);
  const gltf = JSON.parse(file.subarray(20, 20 + jsonLength).toString("utf8"));
  const bin = file.subarray(28 + jsonLength);
  const read = (index: number): number[][] => {
    const a = gltf.accessors[index];
    const view = gltf.bufferViews[a.bufferView];
    const size = { 5121: 1, 5123: 2, 5126: 4 }[a.componentType as 5121 | 5123 | 5126];
    const width = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type as "VEC3"];
    const start = (view.byteOffset ?? 0) + (a.byteOffset ?? 0);
    const stride = view.byteStride ?? size * width;
    const at = (o: number) => (size === 4 ? bin.readFloatLE(o) : size === 2 ? bin.readUInt16LE(o) : bin.readUInt8(o));
    return Array.from({ length: a.count }, (_, i) => Array.from({ length: width }, (_, k) => at(start + i * stride + k * size)));
  };
  return { gltf, read };
}

function median(values: number[]): number {
  return values.sort((a, b) => a - b)[values.length >> 1]!;
}

export class AvatarBody {
  readonly rig: MhrAvatar;
  private readonly model: Object3D;
  private readonly hands: Record<"right" | "left", Capsule[]>;
  /** Furthest surface point per direction, around the spine and around the head. */
  private readonly torso = new Map<string, number>();
  private readonly head = new Map<string, number>();
  /** Same around each thigh, with the thigh's placement when it was measured. */
  private readonly legs = { r: new Map<string, number>(), l: new Map<string, number>() };
  private readonly legRest = { r: new Matrix4(), l: new Matrix4() };
  private readonly headCenter = new Vector3();
  private readonly headRest = new Vector3();
  private readonly chestRest = new Matrix4();

  constructor(path = resolve(__dirname, "../../../../packs/asl-starter/avatars/woman-a.glb")) {
    const { gltf, read } = readGlb(path);
    const nodes = (gltf.nodes as GltfNode[]).map((n) => {
      const o = new Object3D();
      o.name = n.name;
      if (n.translation) o.position.set(...n.translation);
      return o;
    });
    (gltf.nodes as GltfNode[]).forEach((n, i) => n.children?.forEach((c) => nodes[i]!.add(nodes[c]!)));
    this.model = nodes[0]!;
    this.model.updateMatrixWorld(true);

    const jointNames = (gltf.skins[0].joints as number[]).map((j) => nodes[j]!.name);
    const vertices = (meshes: string[]): Vertex[] =>
      gltf.meshes
        .filter((m: { name: string }) => meshes.includes(m.name))
        .flatMap((m: { primitives: { attributes: Record<string, number> }[] }) => {
          const { POSITION, JOINTS_0, WEIGHTS_0 } = m.primitives[0]!.attributes;
          const joints = read(JOINTS_0!);
          const weights = read(WEIGHTS_0!);
          return read(POSITION!).map((p, i) => ({
            position: new Vector3(p[0], p[1], p[2]),
            joint: jointNames[joints[i]![weights[i]!.indexOf(Math.max(...weights[i]!))]!]!,
          }));
        });

    const skin = vertices(["face", "skin"]);
    this.hands = { right: this.buildHand("r", skin), left: this.buildHand("l", skin) };
    this.buildOutlines([...skin, ...vertices(["outfit"]).filter((v) => TORSO_JOINTS.test(v.joint) || LEG_JOINTS.test(v.joint))]);
    this.rig = new MhrAvatar("woman-a", this.model);
    this.rig.update();
    this.chestRest.copy(this.rig.getBone("upperChest")!.matrixWorld);
  }

  private posed = new Set<string>();

  /**
   * Same rule as the renderer: bones the pose leaves out go back to identity,
   * so nothing from the previous pose lingers (an arm without a track would
   * otherwise keep the last sign's position and skew every measurement).
   */
  pose({ bones }: Pose): void {
    for (const name of this.posed) if (!(name in bones)) this.rig.getBone(name)?.quaternion.identity();
    this.posed = new Set(Object.keys(bones));
    for (const [name, q] of Object.entries(bones)) this.rig.getBone(name)?.quaternion.set(q[0], q[1], q[2], q[3]);
    this.rig.update();
  }

  fingertips(side: "right" | "left"): Vector3[] {
    return FINGERS.map((f) => this.joint(`${side[0]}_${f}_null`).getWorldPosition(new Vector3()));
  }

  /** Deepest overlap between the two hands. With `least` -Infinity, hands apart give the gap as a negative depth. */
  handsOverlap(least = 0): Overlap {
    const right = this.segments("right");
    const left = this.segments("left");
    let worst: Overlap = { depth: least, parts: "" };
    for (const a of right) {
      for (const b of left) {
        const depth = a.radius + b.radius - segmentDistance(a.line, b.line);
        if (depth > worst.depth) worst = { depth, parts: `right ${a.finger} / left ${b.finger}` };
      }
    }
    return worst;
  }

  /** Deepest overlap of a finger with the trousers of the thigh beside it. */
  legOverlap(): Overlap {
    let worst: Overlap = { depth: 0, parts: "" };
    for (const side of ["right", "left"] as const) {
      const s = side[0] as "r" | "l";
      const toRest = this.joint(`${s}_upleg`).matrixWorld.clone().invert().premultiply(this.legRest[s]);
      const axis = new Vector3().setFromMatrixPosition(this.legRest[s]);
      for (const { finger, radius, line } of this.segments(side)) {
        for (const f of [0, 0.5, 1]) {
          const p = new Vector3(...line[0]).lerp(new Vector3(...line[1]), f).applyMatrix4(toRest);
          const surface = this.legs[s].get(legKey(p, axis));
          if (surface === undefined) continue;
          const depth = surface + radius - Math.hypot(p.x - axis.x, p.z - axis.z);
          if (depth > worst.depth) worst = { depth, parts: `${side} ${finger} / leg` };
        }
      }
    }
    return worst;
  }

  /** Deepest point of either hand inside the torso or the head. */
  bodyOverlap(): Overlap {
    let worst: Overlap = { depth: 0, parts: "" };
    const toHead = this.joint("c_head").matrixWorld.clone().invert();
    const chest = this.rig.getBone("upperChest")!;
    const untilt = chest.matrixWorld.clone().invert().premultiply(this.chestRest);
    for (const side of ["right", "left"] as const) {
      for (const { finger, line } of this.segments(side)) {
        const p = new Vector3(...line[1]);
        // The outline was measured on an upright torso.
        const upright = p.clone().applyMatrix4(untilt);
        const inTorso = (this.torso.get(torsoKey(upright)) ?? 0) - Math.hypot(upright.x, upright.z);
        if (inTorso > worst.depth) worst = { depth: inTorso, parts: `${side} ${finger} / torso` };
        const local = p.applyMatrix4(toHead).sub(this.headCenter);
        const inHead = (this.head.get(directionKey(local)) ?? 0) - local.length();
        if (inHead > worst.depth) worst = { depth: inHead, parts: `${side} ${finger} / head` };
      }
    }
    return worst;
  }

  joint(name: string): Object3D {
    return this.model.getObjectByName(name)!;
  }

  private segments(side: "right" | "left"): { finger: string; radius: number; line: [Vec3, Vec3] }[] {
    return this.hands[side].map(({ finger, from, to, radius }) => ({
      finger,
      radius,
      line: [from.getWorldPosition(new Vector3()).toArray(), to.getWorldPosition(new Vector3()).toArray()],
    }));
  }

  private buildHand(s: "r" | "l", skin: Vertex[]): Capsule[] {
    const capsules: Capsule[] = [];
    for (const finger of FINGERS) {
      for (const k of [1, 2, 3]) {
        const name = `${s}_${finger}${k}`;
        const from = this.joint(name);
        const to = this.joint(k === 3 ? `${s}_${finger}_null` : `${s}_${finger}${k + 1}`);
        const a = from.getWorldPosition(new Vector3());
        const line: [Vec3, Vec3] = [a.toArray(), to.getWorldPosition(new Vector3()).toArray()];
        const own = skin.filter((v) => v.joint === name).map((v) => segmentDistance(line, [v.position.toArray(), v.position.toArray()]));
        capsules.push({ finger, from, to, radius: median(own) });
      }
    }
    for (const finger of FINGERS.slice(1)) {
      capsules.push({ finger: "palm", from: this.joint(`${s}_wrist`), to: this.joint(`${s}_${finger}1`), radius: 0.011 });
    }
    return capsules;
  }

  private buildOutlines(all: Vertex[]): void {
    const widen = (map: Map<string, number>, key: string, r: number) => map.set(key, Math.max(map.get(key) ?? 0, r));
    this.headRest.copy(this.joint("c_head").getWorldPosition(new Vector3()));
    const head = all.filter((v) => HEAD_JOINTS.test(v.joint)).map((v) => v.position.clone().sub(this.headRest));
    head.forEach((p) => this.headCenter.add(p));
    this.headCenter.divideScalar(head.length);
    for (const p of head) {
      const d = p.sub(this.headCenter);
      widen(this.head, directionKey(d), d.length());
    }
    for (const s of ["r", "l"] as const) {
      this.legRest[s].copy(this.joint(`${s}_upleg`).matrixWorld);
      const axis = new Vector3().setFromMatrixPosition(this.legRest[s]);
      const onSide = (x: number) => (s === "r" ? x < 0 : x > 0);
      for (const { joint, position: p } of all) {
        const leg = LEG_JOINTS.exec(joint)?.[1] === s;
        const hip = joint === "root" && onSide(p.x) && p.y < axis.y + 0.1;
        if (leg || hip) widen(this.legs[s], legKey(p, axis), Math.hypot(p.x - axis.x, p.z - axis.z));
      }
    }
    for (const v of all) if (TORSO_JOINTS.test(v.joint)) widen(this.torso, torsoKey(v.position), Math.hypot(v.position.x, v.position.z));
  }
}

function angleBin(x: number, z: number): number {
  return Math.floor(((Math.atan2(x, z) + Math.PI) / (2 * Math.PI)) * ANGLE_BINS) % ANGLE_BINS;
}

function torsoKey(p: Vector3): string {
  return `${Math.floor(p.y / HEIGHT_BIN_M)}:${angleBin(p.x, p.z)}`;
}

function legKey(p: Vector3, axis: Vector3): string {
  return `${Math.floor(p.y / HEIGHT_BIN_M)}:${angleBin(p.x - axis.x, p.z - axis.z)}`;
}

function directionKey(d: Vector3): string {
  const tilt = Math.min(TILT_BINS - 1, Math.floor((Math.acos(d.y / (d.length() || 1)) / Math.PI) * TILT_BINS));
  return `${tilt}:${angleBin(d.x, d.z)}`;
}
