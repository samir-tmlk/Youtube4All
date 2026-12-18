/**
 * Realistic glTF humans on a 3ds Max Biped skeleton (Microsoft Rocketbox, MIT).
 *
 * The engine poses a *normalized* VRM 1.0 humanoid: T-pose, identity rest
 * rotations, facing +Z. This rig exposes such a skeleton as proxy nodes and
 * copies their rotations onto the real bones every frame:
 *
 *   real world rotation = proxy world rotation * real T-pose world rotation
 *
 * Rocketbox models are bound in a relaxed A-pose with slightly curled fingers,
 * so the T-pose is first derived from the bind pose by straightening the arms
 * and fingers (Biped bones point along their local +X axis).
 */

import { type Material, type Mesh, Object3D, Quaternion, type SkinnedMesh, Vector3, Matrix4 } from "three";
import type { AvatarRig } from "./avatarRig";
import { FINGER_NAMES, type Side, SPINE_BONES, armBones, fingerBone } from "./bones";

const SPINE_MAP: Record<(typeof SPINE_BONES)[number], string> = {
  hips: "Pelvis",
  spine: "Spine",
  chest: "Spine1",
  upperChest: "Spine2",
  neck: "Neck",
  head: "Head",
};

/** Rest direction of the straight thumb for the right hand (mirrored on the left). */
const RIGHT_THUMB_DIR = new Vector3(-0.6, -0.15, 0.78).normalize();

/** [VRM bone, Biped bone, VRM parent], ordered parents first. */
function boneTable(): [string, string, string | null][] {
  const rows: [string, string, string | null][] = [];
  let parent: string | null = null;
  for (const b of SPINE_BONES) {
    rows.push([b, `Bip01 ${SPINE_MAP[b]}`, parent]);
    parent = b;
  }
  for (const side of ["right", "left"] as const) {
    const n = armBones(side);
    const S = side === "right" ? "R" : "L";
    rows.push(
      [n.shoulder, `Bip01 ${S} Clavicle`, "upperChest"],
      [n.upperArm, `Bip01 ${S} UpperArm`, n.shoulder],
      [n.lowerArm, `Bip01 ${S} Forearm`, n.upperArm],
      [n.hand, `Bip01 ${S} Hand`, n.lowerArm],
    );
    FINGER_NAMES.forEach((f, i) => {
      const suffix = ["", "1", "2"] as const;
      ([0, 1, 2] as const).forEach((j) =>
        rows.push([fingerBone(side, f, j), `Bip01 ${S} Finger${i}${suffix[j]}`, j === 0 ? n.hand : fingerBone(side, f, (j - 1) as 0 | 1)]),
      );
    });
  }
  return rows;
}

/** GLTFLoader replaces characters that are unsafe in animation paths. */
const nodeKey = (name: string) => name.replace(/\s/g, "_");

/** `AK_03_BrowInnerUp` -> `browInnerUp`; other morphs are not used by the engine. */
export function arkitName(morph: string): string | null {
  const m = /^AK_\d+_(\w+)$/.exec(morph);
  return m ? m[1]![0]!.toLowerCase() + m[1]!.slice(1) : null;
}

interface Link {
  proxy: Object3D;
  real: Object3D;
  /** World rotation of the real bone in the derived T-pose. */
  restWorld: Quaternion;
}

export class BipedAvatar implements AvatarRig {
  readonly root = new Object3D();
  readonly expressionNames: readonly string[];
  readonly eyeHeight: number;
  private readonly proxies = new Map<string, Object3D>();
  private readonly proxyRoot = new Object3D();
  private readonly links: Link[] = [];
  private readonly morphs = new Map<string, { mesh: Mesh; index: number }[]>();

  constructor(
    readonly skinId: string,
    private readonly model: Object3D,
  ) {
    this.root.name = `Youtube4AllBiped:${skinId}`;
    this.root.add(model);
    this.root.updateMatrixWorld(true);

    const byKey = new Map<string, Object3D>();
    model.traverse((o) => {
      const key = nodeKey(o.name);
      if (!byKey.has(key)) byKey.set(key, o);
    });
    const real = (name: string): Object3D => {
      const o = byKey.get(nodeKey(name));
      if (!o) throw new Error(`Biped bone missing: ${name}`);
      return o;
    };

    // Biped hangs the clavicles on the neck; a head turn must not drag the arms.
    for (const s of ["R", "L"]) real("Bip01 Spine2").attach(real(`Bip01 ${s} Clavicle`));

    const eyeL = real("Bip01 LEye").getWorldPosition(new Vector3());
    this.eyeHeight = eyeL.y;
    for (const side of ["right", "left"] as const) this.straighten(side, real);
    this.root.updateMatrixWorld(true);

    const world = new Map<string, Vector3>();
    for (const [vrm, biped, parent] of boneTable()) {
      const bone = real(biped);
      const p = bone.getWorldPosition(new Vector3());
      world.set(vrm, p);
      const proxy = new Object3D();
      proxy.name = vrm;
      proxy.position.copy(parent ? p.clone().sub(world.get(parent)!) : p);
      (parent ? this.proxies.get(parent)! : this.proxyRoot).add(proxy);
      this.proxies.set(vrm, proxy);
      this.links.push({ proxy, real: bone, restWorld: bone.getWorldQuaternion(new Quaternion()) });
    }
    this.root.add(this.proxyRoot);

    model.traverse((o) => {
      const mesh = o as SkinnedMesh;
      if (!mesh.isMesh) return;
      // Arms leave the bind-pose bounds, which would cull the mesh wrongly.
      mesh.frustumCulled = false;
      for (const [name, index] of Object.entries(mesh.morphTargetDictionary ?? {})) {
        const key = arkitName(name);
        if (!key) continue;
        const list = this.morphs.get(key) ?? [];
        list.push({ mesh, index });
        this.morphs.set(key, list);
      }
    });
    this.expressionNames = [...this.morphs.keys()];
    this.update(0);
  }

  /** Canonical-space proxy joint (T-pose, identity rest rotation). */
  getBone(name: string): Object3D | null {
    return this.proxies.get(name) ?? null;
  }

  setExpression(name: string, weight: number): void {
    for (const { mesh, index } of this.morphs.get(name) ?? []) mesh.morphTargetInfluences![index] = weight;
  }

  update(_deltaSeconds: number): void {
    // Work in root space so turning the whole avatar does not disturb the bones.
    this.root.updateMatrixWorld(true);
    const rootInv = this.root.getWorldQuaternion(new Quaternion()).invert();
    const parentQ = new Quaternion();
    for (const { proxy, real, restWorld } of this.links) {
      const target = rootInv.clone().multiply(proxy.getWorldQuaternion(new Quaternion())).multiply(restWorld);
      real.parent!.getWorldQuaternion(parentQ).premultiply(rootInv);
      real.quaternion.copy(parentQ.invert().multiply(target));
      real.updateWorldMatrix(false, false);
    }
    this.root.updateMatrixWorld(true);
  }

  dispose(): void {
    this.model.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh) return;
      mesh.geometry.dispose();
      for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) disposeMaterial(m);
    });
    this.root.removeFromParent();
  }

  /** Turns the A-pose arm into the canonical T-pose: palm down, fingers straight. */
  private straighten(side: Side, real: (name: string) => Object3D): void {
    const S = side === "right" ? "R" : "L";
    const out = new Vector3(side === "right" ? -1 : 1, 0, 0);
    const bone = (n: string) => real(`Bip01 ${S} ${n}`);
    for (const n of ["UpperArm", "Forearm"]) aim(bone(n), out);

    // Hand: fingers outward and the index finger toward the viewer, so the palm faces down.
    const hand = bone("Hand");
    hand.updateWorldMatrix(true, true);
    const at = (n: string) => bone(n).getWorldPosition(new Vector3());
    const wrist = hand.getWorldPosition(new Vector3());
    const fingers = at("Finger2").sub(wrist).normalize();
    const across = at("Finger1").sub(at("Finger4"));
    across.addScaledVector(fingers, -across.dot(fingers)).normalize();
    const basis = (x: Vector3, z: Vector3) => new Matrix4().makeBasis(x, new Vector3().crossVectors(z, x), z);
    const from = new Quaternion().setFromRotationMatrix(basis(fingers, across));
    const to = new Quaternion().setFromRotationMatrix(basis(out, new Vector3(0, 0, 1)));
    rotateWorld(hand, to.multiply(from.invert()));

    const thumb = RIGHT_THUMB_DIR.clone();
    if (side === "left") thumb.x *= -1;
    FINGER_NAMES.forEach((f, i) => {
      for (const j of ["", "1", "2"]) aim(bone(`Finger${i}${j}`), f === "Thumb" ? thumb : out);
    });
  }
}

/** Rotates a bone by a world-space rotation. */
function rotateWorld(bone: Object3D, delta: Quaternion): void {
  const world = bone.getWorldQuaternion(new Quaternion()).premultiply(delta);
  const parent = bone.parent!.getWorldQuaternion(new Quaternion());
  bone.quaternion.copy(parent.invert().multiply(world));
  bone.updateWorldMatrix(true, true);
}

/** Points a Biped bone (local +X) along a world direction with the smallest rotation. */
function aim(bone: Object3D, dir: Vector3): void {
  bone.updateWorldMatrix(true, true);
  const now = new Vector3(1, 0, 0).applyQuaternion(bone.getWorldQuaternion(new Quaternion()));
  rotateWorld(bone, new Quaternion().setFromUnitVectors(now.normalize(), dir));
}

function disposeMaterial(m: Material): void {
  for (const v of Object.values(m)) if (v && (v as { isTexture?: boolean }).isTexture) (v as { dispose(): void }).dispose();
  m.dispose();
}
