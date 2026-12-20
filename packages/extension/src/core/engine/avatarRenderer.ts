/**
 * Three.js renderer for a single avatar in a transparent canvas.
 */

import {
  Color,
  DirectionalLight,
  HemisphereLight,
  type Light,
  Mesh,
  NeutralToneMapping,
  NoToneMapping,
  PCFShadowMap,
  PerspectiveCamera,
  PMREMGenerator,
  Scene,
  type Texture,
  Vector3,
  type WebGLRenderTarget,
  WebGLRenderer,
} from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import type { AvatarRig } from "./avatarRig";
import { CANONICAL_EYE_HEIGHT, faceCameraFrame, faceInsetRect, fitSigningSpace } from "./signingSpace";
import { ExpressionMapper } from "./expressionMapper";
import type { Pose } from "./pose";

/** Lets the page handle input and draw before the next piece of work. */
function nextTask(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

const SHADOW_MAP_PX = 1024;
/** Share of the plain lights kept next to image-based light: mostly the main light, so that shadows read. */
const STUDIO_LIGHT = { HemisphereLight: 0.22, DirectionalLight: 0.92 } as const;

export interface RendererOptions {
  /** Upper bound on devicePixelRatio to keep the overlay cheap. */
  maxPixelRatio?: number;
}

export class AvatarRenderer {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(30, 1, 0.05, 30);
  /** Close-up of the face (non-manual markers) drawn as a corner inset. */
  readonly faceCamera = new PerspectiveCamera(22, 1, 0.05, 10);
  /** Draws the face close-up inset when the canvas is large enough. */
  faceInset = true;
  private cssSize = { w: 0, h: 0 };
  private readonly headPos = new Vector3();
  private eyeHeight = CANONICAL_EYE_HEIGHT;
  private readonly renderer: WebGLRenderer;
  private readonly lights: { light: Light; flat: number }[];
  private readonly key: DirectionalLight;
  private studioEnvironment: WebGLRenderTarget | null = null;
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
    this.key = key;
    this.setUpShadow(key);
    this.lights = [hemi, key, rim].map((light) => ({ light, flat: light.intensity }));
    this.frame();
  }

  get avatar(): AvatarRig | null {
    return this.rig;
  }

  /**
   * Gets an avatar ready on the GPU before it is shown: compiles its shaders in
   * the background and uploads one texture per frame. Without this the first
   * frame does it all at once, which freezes the page.
   */
  async warmUp(rig: AvatarRig): Promise<void> {
    // With another avatar on screen the light must stay as it is until the swap.
    if (!this.rig) this.applyLook(rig.look === "studio");
    const textures = new Set<Texture>();
    rig.root.traverse((o) => {
      if (!(o instanceof Mesh)) return;
      for (const m of [o.material].flat() as { map?: Texture | null }[]) if (m.map) textures.add(m.map);
    });
    const compiled = this.renderer.compileAsync(rig.root, this.camera, this.scene);
    for (const texture of textures) {
      this.renderer.initTexture(texture);
      await nextTask();
    }
    await compiled;
  }

  /** Swaps the displayed avatar; the previous one is disposed. */
  setAvatar(rig: AvatarRig): void {
    if (this.rig) {
      this.scene.remove(this.rig.root);
      this.rig.dispose();
    }
    this.rig = rig;
    this.applyLook(rig.look === "studio");
    this.scene.add(rig.root);
    this.mapper = new ExpressionMapper(rig.expressionNames);
    this.touchedBones.clear();
    this.touchedExpressions.clear();
    this.eyeHeight = rig.eyeHeight;
    this.frame();
  }

  /** One shadow from the main light, over the space where hands and body meet. */
  private setUpShadow(key: DirectionalLight): void {
    key.target.position.set(0, 1.25, 0);
    key.position.add(key.target.position);
    this.scene.add(key.target);
    key.shadow.mapSize.set(SHADOW_MAP_PX, SHADOW_MAP_PX);
    Object.assign(key.shadow.camera, { left: -0.62, right: 0.62, top: 0.75, bottom: -0.55, near: 1.6, far: 4.4 });
    key.shadow.radius = 4;
    key.shadow.normalBias = 0.012;
    key.shadow.intensity = 0.85;
    this.renderer.shadowMap.type = PCFShadowMap;
    // The face close-up reuses the shadow of the main view.
    this.renderer.shadowMap.autoUpdate = false;
  }

  /** Photographic avatars get soft image-based light; flat-coloured ones keep the plain lights. */
  private applyLook(studio: boolean): void {
    if (studio && !this.studioEnvironment) {
      const pmrem = new PMREMGenerator(this.renderer);
      const room = new RoomEnvironment();
      this.studioEnvironment = pmrem.fromScene(room, 0.04);
      room.dispose();
      pmrem.dispose();
    }
    this.renderer.shadowMap.enabled = studio;
    this.key.castShadow = studio;
    this.scene.environment = studio ? this.studioEnvironment!.texture : null;
    this.scene.environmentIntensity = 0.36;
    this.renderer.toneMapping = studio ? NeutralToneMapping : NoToneMapping;
    this.renderer.toneMappingExposure = studio ? 0.95 : 1;
    for (const { light, flat } of this.lights) light.intensity = studio ? flat * STUDIO_LIGHT[light.type as keyof typeof STUDIO_LIGHT] : flat;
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
    this.cssSize = { w: width, h: height };
    this.camera.aspect = width / height;
    this.frame();
  }

  render(deltaSeconds: number): void {
    this.rig?.update(deltaSeconds);
    const r = this.renderer;
    const { w, h } = this.cssSize;
    r.setScissorTest(false);
    r.setViewport(0, 0, w, h);
    r.shadowMap.needsUpdate = true;
    r.render(this.scene, this.camera);
    const inset = this.faceInset && this.rig ? faceInsetRect(w, h) : null;
    const head = this.rig?.getBone("head");
    if (!inset || !head) return;

    // Picture-in-picture: eyebrows / mouth morphemes stay legible even when the
    // whole signing space is framed. three.js viewports use a bottom-left origin.
    head.getWorldPosition(this.headPos);
    const f = faceCameraFrame([this.headPos.x, this.headPos.y, this.headPos.z], this.eyeHeight, this.faceCamera.fov);
    this.faceCamera.position.set(...f.position);
    this.faceCamera.lookAt(...f.target);
    this.faceCamera.aspect = 1;
    this.faceCamera.updateProjectionMatrix();
    const border = 2;
    const yGl = h - inset.y - inset.size;
    const prevColor = r.getClearColor(new Color());
    const prevAlpha = r.getClearAlpha();
    r.setScissorTest(true);
    r.setScissor(inset.x - border, yGl - border, inset.size + 2 * border, inset.size + 2 * border);
    r.setClearColor(0xffffff, 0.55);
    r.clear(true, true, false);
    r.setScissor(inset.x, yGl, inset.size, inset.size);
    r.setViewport(inset.x, yGl, inset.size, inset.size);
    r.setClearColor(0x2a3140, 0.92);
    r.render(this.scene, this.faceCamera);
    r.setClearColor(prevColor, prevAlpha);
    r.setScissorTest(false);
    r.setViewport(0, 0, w, h);
  }

  dispose(): void {
    this.rig?.dispose();
    this.rig = null;
    this.studioEnvironment?.dispose();
    this.renderer.dispose();
  }
}
