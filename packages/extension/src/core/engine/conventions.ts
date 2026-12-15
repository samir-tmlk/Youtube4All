/**
 * Shared VRM 1.0 normalized-space conventions (Sign DSL v1.1).
 *
 * `packages/sign-dsl/conventions/vrm1_canonical.json` is the single source of
 * truth for skeleton proportions, per-side axes, the torso collision box, QC
 * bounds and golden poses. Track B's Python QC loads the same file, so both
 * tracks compute identical forward kinematics.
 */

import raw from "@sign-dsl/conventions/vrm1_canonical.json";
import type { Quat, Vec3 } from "../math/quat";
import type { Side } from "./bones";

interface SideAxes {
  arm_tpose_dir: Vec3;
  arm_lower_axis: Vec3;
  finger_flexion_axis: Vec3;
  thumb_opposition_axis: Vec3;
}

export interface CanonicalConventions {
  version: string;
  space: "vrm1_normalized";
  coordinate_frame: { forward: Vec3; up: Vec3; character_left: Vec3; rest_pose: "t_pose" };
  axes: Record<Side, SideAxes>;
  skeleton: Record<string, { parent: string | null; offset: Vec3 }>;
  palm_center_offset_m: number;
  torso_box: { half_width: number; min_y: number; max_y: number; front_z: number; back_z: number };
  qc_bounds: { rest_palm_y_min: number; rest_palm_y_max: number; max_palm_y: number; min_palm_z: number };
  golden_poses: {
    rest_right: { rotations: Record<string, Quat>; expected_right_palm: Vec3; tolerance_m: number };
    hello_salute_right: {
      rotations: Record<string, Quat>;
      expected_right_palm_y_range: [number, number];
      expected_right_palm_min_z: number;
    };
  };
}

export const CONVENTIONS = raw as unknown as CanonicalConventions;

if (CONVENTIONS.space !== "vrm1_normalized") {
  throw new Error(`Unsupported skeleton convention space '${String(CONVENTIONS.space)}'`);
}
