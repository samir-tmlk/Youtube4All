/**
 * Three.js renderer for a single avatar in a transparent canvas.
 */

import {
  DirectionalLight,
  HemisphereLight,
  PerspectiveCamera,
  Scene,
  WebGLRenderer,
} from "three";
import type { AvatarRig } from "./avatarRig";
import { CANONICAL_EYE_HEIGHT, fitSigningSpace } from "./signingSpace";
import { ExpressionMapper } from "./expressionMapper";
import type { Pose } from "./pose";

export interface RendererOptions {
  /** Upper bound on devicePixelRatio to keep the overlay cheap. */
  maxPixelRatio?: number;
}

export class AvatarRenderer {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(30, 1, 0.05, 30);
  private eyeHeight = CANONICAL_EYE_HEIGHT;
  private readonly renderer: WebGLRenderer;
  private rig: AvatarRig | null = null;
  private mapper = new ExpressionMapper([]);
  private touchedBones = new Set<string>();
  private touchedExpressions = new Set<string>();

  constructor(
    readonly canvas: HTMLCanvasElement,
    opts: RendererOptions = {},
  ) {
    this.renderer = new WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "low-power",
      preserveDrawingBuffer: false,
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(Math.min(opts.maxPixelRatio ?? 2, globalThis.devicePixelRatio || 1));

    const hemi = new HemisphereLight(0xffffff, 0x445566, 1.6);
    const key = new DirectionalLight(0xffffff, 2.2);
    key.position.set(0.6, 2.0, 2.4);
    const rim = new DirectionalLight(0x99bbff, 0.8);
    rim.position.set(-1.5, 1.8, -1.5);
    this.scene.add(hemi, key, rim);
    this.frame();
  }

  get avatar(): AvatarRig | null {
    return this.rig;
  }

  /** Swaps the displayed avatar; the previous one is disposed. */
  setAvatar(rig: AvatarRig): void {
    if (this.rig) {
      this.scene.remove(this.rig.root);
      this.rig.dispose();
    }
    this.rig = rig;
    this.scene.add(rig.root);
    this.mapper = new ExpressionMapper(rig.expressionNames);
    this.touchedBones.clear();
    this.touchedExpressions.clear();
    this.eyeHeight = rig.eyeHeight;
    this.frame();
  }

  /**
   * Frames the whole ASL signing space (scaled to the avatar) for the current
   * aspect ratio, so wide signs never leave a narrow or portrait overlay.
   */
  private frame(): void {
    const f = fitSigningSpace(this.camera.fov, this.camera.aspect, this.eyeHeight);
    this.camera.position.set(...f.position);
    this.camera.lookAt(...f.target);
    this.camera.updateProjectionMatrix();
  }

  applyPose(pose: Pose): void {
    const rig = this.rig;
    if (!rig) return;
    const nextBones = new Set<string>();
    for (const [name, q] of Object.entries(pose.bones)) {
      const node = rig.getBone(name);
      if (!node) continue;
      node.quaternion.set(q[0], q[1], q[2], q[3]);
      nextBones.add(name);
    }
    for (const name of this.touchedBones) {
      if (!nextBones.has(name)) rig.getBone(name)?.quaternion.identity();
    }
    this.touchedBones = nextBones;

    const mapped = this.mapper.map(pose.expressions);
    const nextExpr = new Set(Object.keys(mapped));
    for (const [name, w] of Object.entries(mapped)) rig.setExpression(name, w);
    for (const name of this.touchedExpressions) {
      if (!nextExpr.has(name)) rig.setExpression(name, 0);
    }
    this.touchedExpressions = nextExpr;
  }

  resize(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.frame();
  }

  render(deltaSeconds: number): void {
    this.rig?.update(deltaSeconds);
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.rig?.dispose();
    this.rig = null;
    this.renderer.dispose();
  }
}
