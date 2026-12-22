/**
 * Photo-studio surroundings for realistic avatars: large soft boxes in a dim room.
 * Reflections of soft boxes give skin, eyes and nails their highlights.
 */

import { BackSide, BoxGeometry, Color, Mesh, MeshBasicMaterial, Scene, SphereGeometry, Vector3 } from "three";

interface SoftBox {
  /** Direction from the avatar (x: her left, y: up, z: towards the camera). */
  at: [number, number, number];
  size: [number, number];
  color: number;
  power: number;
}

const DISTANCE_M = 5;
const BOXES: readonly SoftBox[] = [
  // Main light: a big window-like box in front, above and to one side.
  { at: [1.1, 0.9, 1.5], size: [3.4, 3.4], color: 0xfff1e2, power: 9 },
  // Fill from the other side, larger and weaker.
  { at: [-1.7, 0.25, 1.2], size: [4, 4], color: 0xf6f4f2, power: 2.4 },
  // Two strips behind her outline hair, shoulders and arms against any video.
  { at: [1.5, 0.5, -1.2], size: [1.2, 5], color: 0xfaf8f6, power: 8 },
  { at: [-1.5, 0.5, -1.2], size: [1.2, 5], color: 0xffeedd, power: 7 },
  { at: [0, 1, 0.05], size: [4, 3], color: 0xffffff, power: 2.4 },
];

export function studioRoom(): Scene {
  const scene = new Scene();
  const wall = new Mesh(new SphereGeometry(10, 24, 16), new MeshBasicMaterial({ color: new Color(0x8c8780).multiplyScalar(0.62), side: BackSide }));
  scene.add(wall);
  for (const { at, size, color, power } of BOXES) {
    const box = new Mesh(new BoxGeometry(size[0], size[1], 0.05), new MeshBasicMaterial({ color: new Color(color).multiplyScalar(power) }));
    box.position.copy(new Vector3(...at).normalize().multiplyScalar(DISTANCE_M));
    box.lookAt(0, 0, 0);
    scene.add(box);
  }
  return scene;
}

export function disposeRoom(scene: Scene): void {
  scene.traverse((o) => {
    if (!(o instanceof Mesh)) return;
    o.geometry.dispose();
    (o.material as MeshBasicMaterial).dispose();
  });
}
