/**
 * Named places on the avatar's hands and body that signs bring together.
 *
 * Each one is a point on a triangle of the avatar's own mesh (triangle and barycentric
 * weights), so it moves with the skin. They are found by casting a ray at the model in the pose
 * it was made in (arms down at 45 degrees). After McDonald et al., "A Direct Method for
 * Positioning the Arms of a Human Model" (2002), which places a point of the hand on a point of
 * the body. Any point of any polygon can serve.
 */

import { readFileSync } from "node:fs";
import { Matrix4, type Object3D, Triangle, Vector3 } from "three";
import type { MeshData } from "../../tests/helpers/skinnedMeshes";
import { SkinnedMeshes } from "../../tests/helpers/skinnedMeshes";

export type Side = "right" | "left";
/** Parts of the hand that touch. Where exactly is found on their surface, for each sign. */
export type HandPart = "thumb" | "index" | "middle" | "fingertips" | "index_side" | "index_knuckle" | "palm";
export type BodyPoint = "chin" | "mouth" | "nose_tip" | "nose_side" | "under_eye" | "cheek" | "forehead" | "temple" | "ear" | "chest";

/** Body vertices further than this from the hand cannot touch it (m). */
const REACH_M = 0.2;

export interface MeshPoint {
  mesh: string;
  /** Vertices of the triangle and their weights. */
  vertices: [number, number, number];
  weights: [number, number, number];
}

/** Where to look for each body point: a ray in model space (m), for the signer's right side (x < 0). */
const BODY_RAYS: Record<BodyPoint, { mesh: "face" | "outfit"; from: [number, number, number]; to: [number, number, number] }> = {
  chin: { mesh: "face", from: [0, 1.53, 0.4], to: [0, 1.53, 0] },
  mouth: { mesh: "face", from: [0, 1.557, 0.4], to: [0, 1.557, 0] },
  nose_tip: { mesh: "face", from: [0, 1.59, 0.4], to: [0, 1.59, 0] },
  nose_side: { mesh: "face", from: [-0.1, 1.588, 0.4], to: [-0.01, 1.588, 0.13] },
  under_eye: { mesh: "face", from: [-0.036, 1.605, 0.4], to: [-0.036, 1.605, 0] },
  cheek: { mesh: "face", from: [-0.2, 1.585, 0.35], to: [-0.03, 1.585, 0.08] },
  forehead: { mesh: "face", from: [0, 1.675, 0.4], to: [0, 1.675, 0] },
  temple: { mesh: "face", from: [-0.3, 1.652, 0.2], to: [0, 1.652, 0.05] },
  ear: { mesh: "face", from: [-0.4, 1.607, 0.045], to: [0, 1.607, 0.03] },
  chest: { mesh: "outfit", from: [-0.02, 1.3, 0.5], to: [-0.02, 1.3, 0] },
};

export class ContactBody extends SkinnedMeshes {
  private readonly triangles = new Map<string, Uint32Array>();
  private readonly points = new Map<string, MeshPoint>();
  private readonly parts = new Map<string, number[]>();
  private readonly handVertices: Record<Side, number[]>;
  private readonly internals = this as unknown as { joints: Object3D[]; inverseBind: Matrix4[] };

  constructor(path: string) {
    super(path);
    const file = readFileSync(path);
    const jsonLength = file.readUInt32LE(12);
    const gltf = JSON.parse(file.subarray(20, 20 + jsonLength).toString("utf8"));
    const bin = file.subarray(28 + jsonLength);
    for (const m of gltf.meshes as { name: string; primitives: { indices: number }[] }[]) {
      const a = gltf.accessors[m.primitives[0]!.indices];
      const start = (gltf.bufferViews[a.bufferView].byteOffset ?? 0) + (a.byteOffset ?? 0);
      this.triangles.set(m.name, Uint32Array.from({ length: a.count }, (_, i) => (a.componentType === 5125 ? bin.readUInt32LE(start + 4 * i) : bin.readUInt16LE(start + 2 * i))));
    }
    const skin = this.meshes.skin!;
    const ofHand = (s: string) =>
      Array.from({ length: skin.count }, (_, v) => v).filter((v) => {
        const joint = this.jointOf(skin, v);
        return v % 5 === 0 && new RegExp(`^${s}_(thumb|index|middle|ring|pinky|wrist$)`).test(joint);
      });
    this.handVertices = { right: ofHand("r"), left: ofHand("l") };
    for (const side of ["right", "left"] as const) {
      const mirror = side === "right" ? 1 : -1;
      for (const [name, { mesh, from, to }] of Object.entries(BODY_RAYS)) {
        const at = (p: [number, number, number]) => new Vector3(p[0] * mirror, p[1], p[2]);
        this.points.set(`${side}:${name}`, this.cast(mesh, at(from), at(to)));
      }
    }
  }

  /** Current position (and outward normal) of a point, in avatar space. */
  at(side: Side, name: BodyPoint): { position: Vector3; normal: Vector3 } {
    return this.place(this.points.get(`${side}:${name}`)!);
  }

  place({ mesh, vertices, weights }: MeshPoint): { position: Vector3; normal: Vector3 } {
    const corners = vertices.map((v) => this.skinVertex(this.meshes[mesh]!, v));
    const position = new Vector3();
    corners.forEach((c, i) => position.addScaledVector(c, weights[i]!));
    const normal = corners[1]!.clone().sub(corners[0]!).cross(corners[2]!.clone().sub(corners[0]!)).normalize();
    return { position, normal };
  }

  /** How deep the hand is inside the face or the shirt (m, 0 when outside), from the meshes themselves. */
  handDepth(side: Side, mesh: "face" | "outfit"): number {
    const hand = this.handVertices[side].map((v) => this.skinVertex(this.meshes.skin!, v));
    const centre = hand.reduce((c, p) => c.add(p), new Vector3()).divideScalar(hand.length);
    const { position, normal } = this.skin(mesh);
    const near: number[] = [];
    for (let v = 0; v < position.length; v += 3) {
      if ((position[v]! - centre.x) ** 2 + (position[v + 1]! - centre.y) ** 2 + (position[v + 2]! - centre.z) ** 2 < REACH_M ** 2) near.push(v);
    }
    let deepest = 0;
    for (const p of hand) {
      let best = Infinity;
      let at = -1;
      for (const v of near) {
        const d = (position[v]! - p.x) ** 2 + (position[v + 1]! - p.y) ** 2 + (position[v + 2]! - p.z) ** 2;
        if (d < best) [best, at] = [d, v];
      }
      if (at < 0) continue;
      const out = (p.x - position[at]!) * normal[at]! + (p.y - position[at + 1]!) * normal[at + 1]! + (p.z - position[at + 2]!) * normal[at + 2]!;
      // Where the nearest vertex is off to one side its normal says little: count only what is clearly behind it.
      if (out < 0 && out * out > 0.5 * best) deepest = Math.max(deepest, -out);
    }
    return deepest;
  }

  private skinVertex(mesh: MeshData, v: number): Vector3 {
    const { joints, inverseBind } = this.internals;
    const rest = new Vector3().fromArray(mesh.position, 3 * v);
    const out = new Vector3();
    for (let k = 0; k < 4; k++) {
      const w = mesh.weights[4 * v + k]!;
      if (!w) continue;
      const j = mesh.joints[4 * v + k]!;
      out.addScaledVector(rest.clone().applyMatrix4(inverseBind[j]!).applyMatrix4(joints[j]!.matrixWorld), w);
    }
    return out;
  }

  /** Rest position of a joint in model space, from its bind matrix. */
  private rest(name: string): Vector3 {
    const { joints, inverseBind } = this.internals;
    const i = joints.findIndex((j) => j.name === name);
    if (i < 0) throw new Error(`no joint ${name}`);
    return new Vector3().setFromMatrixPosition(inverseBind[i]!.clone().invert());
  }

  /** Triangles of the hand that belong to a part, by the joint that moves them. */
  private partTriangles(side: Side, part: HandPart): number[] {
    const key = `${side}:${part}`;
    const known = this.parts.get(key);
    if (known) return known;
    const s = side[0]!;
    const joints: Record<HandPart, RegExp> = {
      thumb: /_thumb3$/,
      index: /_index3$/,
      middle: /_middle3$/,
      fingertips: /_(index|middle|ring)3$/,
      index_side: /_index[23]$/,
      index_knuckle: /_index[12]$/,
      palm: /_(wrist|index1|middle1|ring1)$/,
    };
    const skin = this.meshes.skin!;
    const index = this.triangles.get("skin")!;
    const wrist = this.rest(`${s}_wrist`);
    const along = this.rest(`${s}_middle1`).sub(wrist).normalize();
    const back = along.clone().cross(this.rest(`${s}_index1`).sub(this.rest(`${s}_pinky1`))).normalize();
    if (back.x * (side === "right" ? -1 : 1) < 0) back.negate(); // away from the body in this pose
    const knuckle = this.rest(`${s}_index2`);
    const normal = new Vector3();
    const at = new Vector3();
    const out: number[] = [];
    for (let i = 0; i < index.length; i += 3) {
      const v = index[i]!;
      const name = this.jointOf(skin, v);
      if (!name.startsWith(`${s}_`) || !joints[part].test(name)) continue;
      normal.fromArray(skin.normal, 3 * v);
      at.fromArray(skin.position, 3 * v);
      if (part === "palm" && normal.dot(back) > -0.5) continue;
      if (part === "index_knuckle" && (normal.dot(back) < 0.2 || at.distanceTo(knuckle) > 0.016)) continue;
      out.push(i);
    }
    this.parts.set(key, out);
    return out;
  }

  private jointOf(mesh: MeshData, v: number): string {
    const w = [0, 1, 2, 3].map((k) => mesh.weights[4 * v + k]!);
    return this.internals.joints[mesh.joints[4 * v + w.indexOf(Math.max(...w))]!]!.name;
  }

  /** The point of a hand part's surface that is nearest to `target` in the current pose. */
  nearestOnHand(side: Side, part: HandPart, target: Vector3): MeshPoint {
    return this.nearest("skin", this.partTriangles(side, part), target);
  }

  /** Points spread over a hand part, its tip first: the places on it that could make the contact. */
  spread(side: Side, part: HandPart, count: number): MeshPoint[] {
    const index = this.triangles.get("skin")!;
    const centres = this.partTriangles(side, part).map((i) => {
      const point: MeshPoint = { mesh: "skin", vertices: [index[i]!, index[i + 1]!, index[i + 2]!], weights: [1 / 3, 1 / 3, 1 / 3] };
      return { point, at: this.place(point).position };
    });
    const middle = centres.reduce((c, p) => c.add(p.at), new Vector3()).divideScalar(centres.length);
    const wrist = this.rig.getBone(`${side}Hand`)!.getWorldPosition(new Vector3());
    const out = [centres.reduce((a, b) => (b.at.distanceTo(wrist) > a.at.distanceTo(wrist) ? b : a))];
    if (part === "palm" || part === "index_knuckle") out[0] = centres.reduce((a, b) => (b.at.distanceTo(middle) < a.at.distanceTo(middle) ? b : a));
    while (out.length < Math.min(count, centres.length)) {
      const far = (p: { at: Vector3 }) => Math.min(...out.map((o) => o.at.distanceTo(p.at)));
      out.push(centres.reduce((a, b) => (far(b) > far(a) ? b : a)));
    }
    return out.map((o) => o.point);
  }

  /** The point of the shirt's or the face's surface that is nearest to `target` in the current pose. */
  nearestOnBody(mesh: "face" | "outfit", target: Vector3): MeshPoint {
    const index = this.triangles.get(mesh)!;
    if (!this.parts.has(mesh)) {
      // The outer side only: the shirt is folded inwards at its edges, and trousers and hair are part of it.
      const all = Array.from({ length: index.length / 3 }, (_, i) => 3 * i);
      const { position, normal } = this.meshes[mesh]!;
      this.parts.set(mesh, all.filter((i) => position[3 * index[i]! + 1]! > 1.08 && (mesh === "face" || (position[3 * index[i]! + 1]! < 1.48 && normal[3 * index[i]! + 2]! > 0.2))));
    }
    return this.nearest(mesh, this.parts.get(mesh)!, target);
  }

  private nearest(meshName: string, triangles: number[], target: Vector3): MeshPoint {
    const index = this.triangles.get(meshName)!;
    const mesh = this.meshes[meshName]!;
    const posed = new Map<number, Vector3>();
    const corner = (v: number) => {
      let p = posed.get(v);
      if (!p) posed.set(v, (p = this.skinVertex(mesh, v)));
      return p;
    };
    const triangle = new Triangle();
    const point = new Vector3();
    const bary = new Vector3();
    let best: MeshPoint | null = null;
    let nearest = Infinity;
    for (const i of triangles) {
      const v = [index[i]!, index[i + 1]!, index[i + 2]!] as [number, number, number];
      triangle.set(corner(v[0]), corner(v[1]), corner(v[2]));
      const d = triangle.closestPointToPoint(target, point).distanceTo(target);
      if (d >= nearest || !triangle.getBarycoord(point, bary)) continue;
      nearest = d;
      best = { mesh: meshName, vertices: v, weights: [bary.x, bary.y, bary.z] };
    }
    if (!best) throw new Error(`no surface for ${meshName}`);
    return best;
  }

  /** First triangle of a mesh on the way from one point to another, in model space. */
  private cast(meshName: string, from: Vector3, to: Vector3): MeshPoint {
    const mesh = this.meshes[meshName]!;
    const index = this.triangles.get(meshName)!;
    const direction = to.clone().sub(from).normalize();
    const [a, e1, e2, h, s, q] = Array.from({ length: 6 }, () => new Vector3()) as [Vector3, Vector3, Vector3, Vector3, Vector3, Vector3];
    let best: MeshPoint | null = null;
    let nearest = Infinity;
    for (let i = 0; i < index.length; i += 3) {
      const [i0, i1, i2] = [index[i]!, index[i + 1]!, index[i + 2]!];
      a.fromArray(mesh.position, 3 * i0);
      e1.fromArray(mesh.position, 3 * i1).sub(a);
      e2.fromArray(mesh.position, 3 * i2).sub(a);
      h.crossVectors(direction, e2);
      const det = e1.dot(h);
      if (det < 1e-14) continue; // seen from behind
      s.subVectors(from, a);
      const u = s.dot(h) / det;
      q.crossVectors(s, e1);
      const v = direction.dot(q) / det;
      const t = e2.dot(q) / det;
      if (u < 0 || v < 0 || u + v > 1 || t < 0 || t > nearest) continue;
      nearest = t;
      best = { mesh: meshName, vertices: [i0, i1, i2], weights: [1 - u - v, u, v] };
    }
    if (!best) throw new Error(`nothing hit on ${meshName}`);
    return best;
  }
}
