/**
 * Realistic avatars built on Meta's Momentum Human Rig (MHR, Apache-2.0).
 *
 * An MHR file has identity joint rotations in an A-pose. The engine poses
 * normalized VRM bones (identity rest in a T-pose, +Z forward), so this rig
 * keeps a proxy skeleton for the engine and copies it onto the MHR joints
 * through a fixed rest offset per joint.
 */

import { type Material, Matrix4, Mesh, Object3D, Quaternion, ShaderChunk, type Texture, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { AvatarRig } from "./avatarRig";
import { FINGER_NAMES, armBones, fingerBone } from "./bones";
import type { SkinLoader } from "./skinRegistry";

/** Right thumb direction in the engine's rest pose (mirrored for the left hand). */
const THUMB_DIR = new Vector3(-0.6, -0.15, 0.78).normalize();
const EYES_ABOVE_HEAD_JOINT_M = 0.07;
/** Weight of the lid shapes per radian the eyes look up or down: lids ride on the eyeballs. */
const LID_FOLLOW_PER_RAD = 1.7;

/**
 * Sideways travel of the pelvis per radian of its tilt (m): the hip over the leg
 * that carries the weight moves outwards and up, while the feet stay in place.
 */
const HIP_TRAVEL_PER_RAD = 0.5;

interface Leg {
  joint: Object3D;
  /** Where the foot stands, and the direction to it at rest (avatar space). */
  foot: Vector3;
  down: Vector3;
}

interface JointLink {
  proxy: Object3D;
  joint: Object3D;
  rest: Quaternion;
}

/** Helper joints that spread a limb's axial rotation so the skin does not pinch. */
interface TwistChain {
  from: Object3D;
  to: Object3D;
  axis: Vector3;
  rest: Quaternion;
  nodes: { node: Object3D; share: number }[];
  /** Upper arms unwind from the shoulder; forearms wind up towards the wrist. */
  local: "child" | "parent";
}

/** Signed rotation of `q` around `axis`, in (-pi, pi]. */
function twistAngle(q: Quaternion, axis: Vector3): number {
  const a = 2 * Math.atan2(q.x * axis.x + q.y * axis.y + q.z * axis.z, q.w);
  return Math.atan2(Math.sin(a), Math.cos(a));
}

function basis(x: Vector3, z: Vector3): Quaternion {
  return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, new Vector3().crossVectors(z, x), z));
}

export class MhrAvatar implements AvatarRig {
  readonly look = "studio";
  readonly root = new Object3D();
  readonly expressionNames: readonly string[];
  readonly eyeHeight: number;
  private readonly proxyRoot = new Object3D();
  private readonly proxies = new Map<string, Object3D>();
  private readonly links: JointLink[] = [];
  private readonly wrists: JointLink[] = [];
  private readonly twists: TwistChain[] = [];
  private readonly legs: Leg[] = [];
  private readonly pelvis: { proxy: Object3D; joint: Object3D; proxyX: number; jointX: number };
  private readonly hip = new Vector3();
  private readonly morphs = new Map<string, { mesh: Mesh; index: number }[]>();
  /** Expression weights as set from outside, before the lids follow the eyes. */
  private readonly weights = new Map<string, number>();
  private readonly qa = new Quaternion();
  private readonly qb = new Quaternion();
  private readonly qRoot = new Quaternion();

  constructor(
    readonly skinId: string,
    private readonly model: Object3D,
  ) {
    this.root.add(model);
    this.root.updateMatrixWorld(true);
    const head = this.joint("c_head").getWorldPosition(new Vector3());
    const eye = model.getObjectByName("r_eye")?.getWorldPosition(new Vector3());
    this.eyeHeight = eye?.y ?? head.y + EYES_ABOVE_HEAD_JOINT_M;
    this.buildProxy();
    for (const side of ["r", "l"] as const) {
      this.buildTwists(side);
      const joint = this.joint(`${side}_upleg`);
      const foot = this.joint(`${side}_foot`).getWorldPosition(new Vector3());
      this.legs.push({ joint, foot, down: foot.clone().sub(joint.getWorldPosition(new Vector3())).normalize() });
    }
    this.root.add(this.proxyRoot);
    const proxy = this.proxies.get("hips")!;
    const joint = this.joint("root");
    this.pelvis = { proxy, joint, proxyX: proxy.position.x, jointX: joint.position.x };

    model.traverse((o) => {
      o.frustumCulled = false;
      if (!(o instanceof Mesh) || !o.morphTargetDictionary) return;
      for (const [name, index] of Object.entries(o.morphTargetDictionary)) {
        const list = this.morphs.get(name) ?? [];
        list.push({ mesh: o, index });
        this.morphs.set(name, list);
      }
    });
    this.expressionNames = [...this.morphs.keys()];
    this.update();
  }

  getBone(name: string): Object3D | null {
    return this.proxies.get(name) ?? null;
  }

  setExpression(name: string, weight: number): void {
    this.weights.set(name, weight);
    this.morph(name, weight);
  }

  private morph(name: string, weight: number): void {
    for (const { mesh, index } of this.morphs.get(name) ?? []) mesh.morphTargetInfluences![index] = weight;
  }

  update(): void {
    const { proxy, joint, proxyX, jointX } = this.pelvis;
    const travel = HIP_TRAVEL_PER_RAD * 2 * Math.atan2(proxy.quaternion.z, proxy.quaternion.w);
    proxy.position.x = proxyX + travel;
    joint.position.x = jointX + travel;
    this.root.updateMatrixWorld(true);
    this.root.getWorldQuaternion(this.qRoot).invert();
    for (const link of this.links) this.drive(link);
    for (const leg of this.legs) this.plant(leg);
    for (const t of this.twists) {
      const rel = t.from.getWorldQuaternion(this.qa).invert().multiply(t.to.getWorldQuaternion(this.qb));
      const delta = t.local === "child" ? this.qb.copy(t.rest).invert().multiply(rel) : rel.multiply(this.qb.copy(t.rest).invert());
      const angle = twistAngle(delta, t.axis);
      for (const { node, share } of t.nodes) node.quaternion.setFromAxisAngle(t.axis, angle * share);
    }
    // The wrist hangs below a twist joint that has just moved: solve it again.
    for (const link of this.wrists) {
      link.joint.parent!.updateWorldMatrix(false, false);
      this.drive(link);
    }
    this.root.updateMatrixWorld(true);
    // `mouthClose` brings the lips back together over an open jaw. With the jaw shut it would crush them.
    this.morph("mouthClose", Math.min(this.weights.get("mouthClose") ?? 0, this.weights.get("jawOpen") ?? 0));
    for (const side of ["Left", "Right"] as const) {
      const eye = this.proxies.get(`${side.toLowerCase()}Eye`)!.quaternion;
      const down = LID_FOLLOW_PER_RAD * 2 * Math.atan2(eye.x, eye.w);
      for (const [name, follow] of [[`eyeLookDown${side}`, down], [`eyeLookUp${side}`, -down]] as const) {
        this.morph(name, Math.min(1, Math.max(0, follow) + (this.weights.get(name) ?? 0)));
      }
    }
  }

  dispose(): void {
    this.root.removeFromParent();
    this.model.traverse((o) => {
      if (!(o instanceof Mesh)) return;
      o.geometry.dispose();
      for (const m of [o.material].flat()) {
        for (const value of Object.values(m) as unknown[]) if ((value as Texture | null)?.isTexture) (value as Texture).dispose();
        m.dispose();
      }
    });
  }

  private joint(name: string): Object3D {
    const o = this.model.getObjectByName(name);
    if (!o) throw new Error(`not an MHR model: joint '${name}' is missing`);
    return o;
  }

  /** Gives `joint` the proxy's orientation (in avatar space) plus its rest offset. */
  private drive({ proxy, joint, rest }: JointLink): void {
    const target = proxy.getWorldQuaternion(this.qa).premultiply(this.qRoot).multiply(rest);
    const parent = joint.parent!.getWorldQuaternion(this.qb).premultiply(this.qRoot).invert();
    joint.quaternion.copy(parent.multiply(target));
    joint.updateWorldMatrix(false, false);
  }

  /** Turns a leg so that its foot stays where it stands. */
  private plant({ joint, foot, down }: Leg): void {
    const hip = this.root.worldToLocal(joint.getWorldPosition(this.hip));
    const target = this.qa.setFromUnitVectors(down, hip.subVectors(foot, hip).normalize());
    joint.quaternion.copy(joint.parent!.getWorldQuaternion(this.qb).premultiply(this.qRoot).invert().multiply(target));
  }

  private buildProxy(): void {
    const pos = (n: string) => this.joint(n).getWorldPosition(new Vector3());
    const rest = new Map<string, Quaternion>();
    const rows: [bone: string, joint: string, parent: string | null][] = [
      ["hips", "root", null],
      ["spine", "c_spine1", "hips"],
      ["chest", "c_spine2", "spine"],
      ["upperChest", "c_spine3", "chest"],
      ["neck", "c_neck", "upperChest"],
      ["head", "c_head", "neck"],
      ["leftEye", "l_eye", "head"],
      ["rightEye", "r_eye", "head"],
    ];
    for (const side of ["right", "left"] as const) {
      const s = `${side[0]}_`;
      const mirror = side === "right" ? 1 : -1;
      const out = new Vector3(-mirror, 0, 0);
      const thumb = THUMB_DIR.clone().multiply(new Vector3(mirror, 1, 1));
      const n = armBones(side);
      rows.push(
        [n.shoulder, `${s}clavicle`, "upperChest"],
        [n.upperArm, `${s}uparm`, n.shoulder],
        [n.lowerArm, `${s}lowarm`, n.upperArm],
        [n.hand, `${s}wrist`, n.lowerArm],
      );
      const dir = (a: string, b: string) => pos(s + b).sub(pos(s + a)).normalize();
      rest.set(`${s}uparm`, new Quaternion().setFromUnitVectors(dir("uparm", "lowarm"), out));
      rest.set(`${s}lowarm`, new Quaternion().setFromUnitVectors(dir("lowarm", "wrist"), out));
      const along = dir("wrist", "middle1");
      const across = dir("pinky1", "index1");
      across.addScaledVector(along, -across.dot(along)).normalize();
      const hand = basis(out, new Vector3(0, 0, 1)).multiply(basis(along, across).invert());
      rest.set(`${s}wrist`, hand);
      for (const finger of FINGER_NAMES) {
        const key = finger === "Little" ? "pinky" : finger.toLowerCase();
        for (const j of [0, 1, 2] as const) {
          const joint = `${key}${j + 1}`;
          const next = j === 2 ? `${key}_null` : `${key}${j + 2}`;
          rows.push([fingerBone(side, finger, j), s + joint, j ? fingerBone(side, finger, (j - 1) as 0 | 1) : n.hand]);
          const aim = new Quaternion().setFromUnitVectors(dir(joint, next).applyQuaternion(hand), finger === "Thumb" ? thumb : out);
          rest.set(s + joint, aim.multiply(hand));
        }
      }
    }

    // Put the model itself in the engine's rest pose, then mirror it with proxies.
    for (const [, name] of rows) {
      const o = this.joint(name);
      o.quaternion.copy(o.parent!.getWorldQuaternion(new Quaternion()).invert().multiply(rest.get(name) ?? new Quaternion()));
      o.updateWorldMatrix(false, true);
    }
    const at = new Map<string, Vector3>();
    for (const [bone, name, parent] of rows) {
      const p = pos(name);
      at.set(bone, p);
      const proxy = new Object3D();
      proxy.name = `proxy_${bone}`;
      proxy.position.copy(parent ? p.clone().sub(at.get(parent)!) : p);
      (parent ? this.proxies.get(parent)! : this.proxyRoot).add(proxy);
      this.proxies.set(bone, proxy);
      const link = { proxy, joint: this.joint(name), rest: rest.get(name) ?? new Quaternion() };
      this.links.push(link);
      if (name.endsWith("_wrist")) this.wrists.push(link);
    }
  }

  private buildTwists(side: "r" | "l"): void {
    const add = (from: string, to: string, local: TwistChain["local"], nodes: TwistChain["nodes"]) => {
      const a = this.joint(`${side}_${from}`);
      const b = this.joint(`${side}_${to}`);
      const rest = a.getWorldQuaternion(new Quaternion()).invert().multiply(b.getWorldQuaternion(new Quaternion()));
      const axis = nodes.at(-1)!.node.position.clone().normalize();
      this.twists.push({ from: a, to: b, local, nodes, rest, axis });
    };
    const helper = (limb: string, k: number) => this.joint(`${side}_${limb}_twist${k}_proc`);
    add("clavicle", "uparm", "child", [0, 1, 2, 3, 4].map((k) => ({ node: helper("uparm", k), share: k / 4 - 1 })));
    add("lowarm", "wrist", "parent", [
      ...[1, 2, 3, 4].map((k) => ({ node: helper("lowarm", k), share: k / 5 })),
      { node: this.joint(`${side}_wrist_twist`), share: 1 },
    ]);
  }
}

/**
 * Light that enters skin comes out again a little further on, red the furthest:
 * the edge of a shadow is soft and warm. Done by letting direct light reach
 * slightly past the point where the surface turns away from it.
 */
const SKIN_WRAP = "vec3(0.32, 0.12, 0.06)";

/**
 * Creases, eye sockets and the space between fingers get less light, from the main light as well, and what is
 * left there has bounced between skin: it is red, not grey. Only for avatars that bring an occlusion map.
 */
const SKIN_CREASES = `
#ifdef USE_AOMAP
  vec3 open = pow(vec3(clamp(texture2D(aoMap, vAoMapUv).r, 0.02, 1.0)), vec3(0.78, 1.12, 1.25));
  reflectedLight.directDiffuse *= mix(vec3(1.0), open, 0.65);
  reflectedLight.directSpecular *= open.g;
  reflectedLight.indirectDiffuse *= open;
  reflectedLight.indirectSpecular *= open.g * open.g;
#endif`;

function softenSkin(material: Material): void {
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <lights_physical_pars_fragment>",
      ShaderChunk.lights_physical_pars_fragment.replace(
        /reflectedLight\.directDiffuse \+= irradiance \*/,
        `reflectedLight.directDiffuse += saturate((dot(geometryNormal, directLight.direction) + ${SKIN_WRAP}) / (1.0 + ${SKIN_WRAP})) * directLight.color *`,
      ),
    ).replace("#include <aomap_fragment>", SKIN_CREASES);
  };
  material.customProgramCacheKey = () => "skin";
}

/** Loose fibres catch light at the outline of cloth, which makes it look soft instead of painted. */
const FUZZ = 0.35;

function softenCloth(material: Material): void {
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <lights_fragment_end>",
      `#include <lights_fragment_end>
      float fuzz = pow(1.0 - saturate(dot(geometryNormal, geometryViewDir)), 3.0) * ${FUZZ.toFixed(2)};
      reflectedLight.indirectDiffuse += fuzz * (reflectedLight.indirectDiffuse + reflectedLight.directDiffuse * 0.5);`,
    );
  };
  material.customProgramCacheKey = () => "cloth";
}

/** Too thin or too deep in the face to take part in shadows. */
const NO_SHADOW = new Set(["eyes", "lashes", "nails"]);

export const mhrSkinLoader: SkinLoader = async (entry, ctx) => {
  const url = entry.url ?? (entry.file ? ctx.resolveFile(entry.file) : null);
  if (!url) throw new Error("mhr skin has no file or url");
  const gltf = await new GLTFLoader().loadAsync(url);
  gltf.scene.traverse((o) => {
    if (!(o instanceof Mesh)) return;
    const material = o.material as Material;
    // Hair strands are too fine to need their back and front sides in separate passes.
    material.forceSinglePass = true;
    // Hands that throw a shadow on the chest or the face show how close they are.
    o.castShadow = !material.transparent && !NO_SHADOW.has(material.name);
    o.receiveShadow = !material.transparent && material.name !== "eyes";
    if (material.name === "skin") softenSkin(material);
    if (material.name === "outfit") softenCloth(material);
  });
  return new MhrAvatar(entry.skin_id, gltf.scene);
};
