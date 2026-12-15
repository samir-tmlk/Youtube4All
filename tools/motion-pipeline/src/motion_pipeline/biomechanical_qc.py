"""Deterministic biomechanical quality checks for VRM 1.0 SignClip assets.

Validates:
- VRM 1.0 standard Humanoid bone naming
- Unit quaternion normalization
- Strict timestamp monotonicity and duration bounds
- Maximum angular velocity limits (prevents teleporting / snapping artifacts)
- Valid scalar expression bounds
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from sign_dsl import SignClip


@lru_cache(maxsize=1)
def load_canonical_conventions() -> dict[str, Any]:
    """Load shared VRM 1.0 canonical skeleton, torso box, and QC bounds from packages/sign-dsl."""
    repo_root = Path(__file__).resolve().parents[4]
    conv_path = repo_root / "packages" / "sign-dsl" / "conventions" / "vrm1_canonical.json"
    return json.loads(conv_path.read_text(encoding="utf-8"))

# Official VRM 1.0 Humanoid bone names relevant to upper-body & hand signing
VRM_1_0_HUMANOID_BONES: frozenset[str] = frozenset(
    {
        "hips",
        "spine",
        "chest",
        "upperChest",
        "neck",
        "head",
        "leftEye",
        "rightEye",
        "jaw",
        "leftShoulder",
        "leftUpperArm",
        "leftLowerArm",
        "leftHand",
        "rightShoulder",
        "rightUpperArm",
        "rightLowerArm",
        "rightHand",
        "leftThumbMetacarpal",
        "leftThumbProximal",
        "leftThumbDistal",
        "leftIndexProximal",
        "leftIndexIntermediate",
        "leftIndexDistal",
        "leftMiddleProximal",
        "leftMiddleIntermediate",
        "leftMiddleDistal",
        "leftRingProximal",
        "leftRingIntermediate",
        "leftRingDistal",
        "leftLittleProximal",
        "leftLittleIntermediate",
        "leftLittleDistal",
        "rightThumbMetacarpal",
        "rightThumbProximal",
        "rightThumbDistal",
        "rightIndexProximal",
        "rightIndexIntermediate",
        "rightIndexDistal",
        "rightMiddleProximal",
        "rightMiddleIntermediate",
        "rightMiddleDistal",
        "rightRingProximal",
        "rightRingIntermediate",
        "rightRingDistal",
        "rightLittleProximal",
        "rightLittleIntermediate",
        "rightLittleDistal",
    }
)

# Max physically comfortable angular speed in radians/second for upper body & hand joints
DEFAULT_MAX_ANGULAR_VELOCITY_RAD_S = 18.0


@dataclass(frozen=True)
class QcIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    bone_or_track: str | None = None


@dataclass
class QcReport:
    sign_id: str
    issues: list[QcIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)


def normalize_quat(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Normalize a [x, y, z, w] quaternion to unit length with w >= 0 canonical sign."""
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return (round(x, 6), round(y, 6), round(z, 6), round(w, 6))


def euler_xyz_to_quat(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """Convert XYZ Euler angles (radians) to a normalized [x, y, z, w] quaternion."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)

    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    w = cx * cy * cz - sx * sy * sz
    return normalize_quat((x, y, z, w))


def quaternion_angle_rad(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> float:
    """Compute geodesic angular distance in radians between two unit quaternions."""
    dot = abs(q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3])
    dot = min(1.0, max(-1.0, dot))
    return 2.0 * math.acos(dot)


def _rotate_vec_by_quat(
    v: tuple[float, float, float],
    q: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Rotate 3D vector v by unit quaternion q = (x, y, z, w)."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _quat_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _check_arm_torso_collisions(clip: SignClip, report: QcReport) -> None:
    """Canonical VRM 1.0 FK check driven by shared packages/sign-dsl/conventions/vrm1_canonical.json."""
    conv = load_canonical_conventions()
    skel = conv["skeleton"]
    shoulder_y = (
        skel["hips"]["offset"][1]
        + skel["spine"]["offset"][1]
        + skel["chest"]["offset"][1]
        + skel["upperChest"]["offset"][1]
        + skel["rightShoulder"]["offset"][1]
    )
    right_shoulder_x = skel["rightShoulder"]["offset"][0] + skel["rightUpperArm"]["offset"][0]
    left_shoulder_x = skel["leftShoulder"]["offset"][0] + skel["leftUpperArm"]["offset"][0]
    upper_len = abs(skel["rightLowerArm"]["offset"][0])
    lower_len = abs(skel["rightHand"]["offset"][0])
    palm_offset = float(conv["palm_center_offset_m"])

    torso = conv["torso_box"]
    torso_half_w = float(torso["half_width"])
    torso_min_y = float(torso["min_y"])
    torso_max_y = float(torso["max_y"])
    torso_front_z = float(torso["front_z"])
    torso_back_z = float(torso["back_z"])

    bounds = conv["qc_bounds"]
    max_palm_y = float(bounds["max_palm_y"])
    min_palm_z = float(bounds["min_palm_z"])

    for side, shoulder_x, rest_dir in (
        ("right", right_shoulder_x, tuple(conv["axes"]["right"]["arm_tpose_dir"])),
        ("left", left_shoulder_x, tuple(conv["axes"]["left"]["arm_tpose_dir"])),
    ):
        upper_track = clip.bone_tracks.get(f"{side}UpperArm")
        lower_track = clip.bone_tracks.get(f"{side}LowerArm")
        hand_track = clip.bone_tracks.get(f"{side}Hand")
        if not upper_track:
            continue

        lower_by_t = {kf.t_ms: kf.q for kf in (lower_track or [])}
        hand_by_t = {kf.t_ms: kf.q for kf in (hand_track or [])}

        for kf in upper_track:
            q_upper = kf.q
            q_lower = lower_by_t.get(kf.t_ms, (0.0, 0.0, 0.0, 1.0))
            q_hand = hand_by_t.get(kf.t_ms, (0.0, 0.0, 0.0, 1.0))

            upper_dir = _rotate_vec_by_quat(rest_dir, q_upper)
            elbow = (
                shoulder_x + upper_dir[0] * upper_len,
                shoulder_y + upper_dir[1] * upper_len,
                upper_dir[2] * upper_len,
            )
            q_world_lower = _quat_mul(q_upper, q_lower)
            lower_dir = _rotate_vec_by_quat(rest_dir, q_world_lower)
            wrist = (
                elbow[0] + lower_dir[0] * lower_len,
                elbow[1] + lower_dir[1] * lower_len,
                elbow[2] + lower_dir[2] * lower_len,
            )
            q_world_hand = _quat_mul(q_world_lower, q_hand)
            palm_dir = _rotate_vec_by_quat(rest_dir, q_world_hand)
            palm = (
                wrist[0] + palm_dir[0] * palm_offset,
                wrist[1] + palm_dir[1] * palm_offset,
                wrist[2] + palm_dir[2] * palm_offset,
            )

            if palm[1] > max_palm_y:
                report.issues.append(
                    QcIssue(
                        severity="error",
                        code="PALM_OUT_OF_BOUNDS",
                        message=(
                            f"{side} palm at t={kf.t_ms}ms exceeds {max_palm_y:.2f}m ceiling "
                            f"(y={palm[1]:.2f}m; possible VRM 0.x axis error)."
                        ),
                        bone_or_track=f"{side}UpperArm",
                    )
                )
            if palm[2] < min_palm_z:
                report.issues.append(
                    QcIssue(
                        severity="error",
                        code="PALM_BEHIND_TORSO",
                        message=(
                            f"{side} palm at t={kf.t_ms}ms is behind the torso "
                            f"(z={palm[2]:.2f}m < {min_palm_z:.2f}m)."
                        ),
                        bone_or_track=f"{side}UpperArm",
                    )
                )

            inside_torso = (
                abs(palm[0]) < torso_half_w
                and torso_min_y < palm[1] < torso_max_y
                and torso_back_z < palm[2] < torso_front_z
            )
            if inside_torso:
                report.issues.append(
                    QcIssue(
                        severity="warning",
                        code="TORSO_COLLISION_RISK",
                        message=(
                            f"{side} palm at t={kf.t_ms}ms penetrates canonical torso box "
                            f"(x={palm[0]:.2f}, y={palm[1]:.2f}, z={palm[2]:.2f})."
                        ),
                        bone_or_track=f"{side}LowerArm",
                    )
                )


def validate_sign_clip(
    clip: SignClip,
    *,
    max_angular_velocity_rad_s: float = DEFAULT_MAX_ANGULAR_VELOCITY_RAD_S,
) -> QcReport:
    """Run deterministic biomechanical and schema-level QC on a SignClip."""
    report = QcReport(sign_id=clip.sign_id)

    for bone_name, frames in clip.bone_tracks.items():
        if bone_name not in VRM_1_0_HUMANOID_BONES:
            report.issues.append(
                QcIssue(
                    severity="error",
                    code="UNKNOWN_VRM_BONE",
                    message=f"Bone '{bone_name}' is not a supported VRM 1.0 humanoid bone.",
                    bone_or_track=bone_name,
                )
            )

        prev_t: int | None = None
        prev_q: tuple[float, float, float, float] | None = None

        for kf in frames:
            norm = math.sqrt(sum(c * c for c in kf.q))
            if abs(norm - 1.0) > 0.015:
                report.issues.append(
                    QcIssue(
                        severity="error",
                        code="NON_UNIT_QUATERNION",
                        message=f"Quaternion at t={kf.t_ms}ms has norm={norm:.4f}.",
                        bone_or_track=bone_name,
                    )
                )

            if kf.t_ms > clip.duration_ms:
                report.issues.append(
                    QcIssue(
                        severity="error",
                        code="KEYFRAME_OUT_OF_BOUNDS",
                        message=f"Keyframe t={kf.t_ms}ms exceeds duration_ms={clip.duration_ms}.",
                        bone_or_track=bone_name,
                    )
                )

            if prev_t is not None and prev_q is not None:
                if kf.t_ms <= prev_t:
                    report.issues.append(
                        QcIssue(
                            severity="error",
                            code="NON_MONOTONIC_TIMESTAMPS",
                            message=f"Keyframe t={kf.t_ms}ms is not strictly after {prev_t}ms.",
                            bone_or_track=bone_name,
                        )
                    )
                else:
                    raw_dot = (
                        prev_q[0] * kf.q[0]
                        + prev_q[1] * kf.q[1]
                        + prev_q[2] * kf.q[2]
                        + prev_q[3] * kf.q[3]
                    )
                    if raw_dot < -0.25:
                        report.issues.append(
                            QcIssue(
                                severity="warning",
                                code="QUATERNION_HEMISPHERE_FLIP",
                                message=(
                                    f"Quaternion sign flip (dot={raw_dot:.3f}) between {prev_t}ms "
                                    f"and {kf.t_ms}ms may cause SLERP long-arc spin."
                                ),
                                bone_or_track=bone_name,
                            )
                        )
                    dt_s = (kf.t_ms - prev_t) / 1000.0
                    angle = quaternion_angle_rad(prev_q, kf.q)
                    vel = angle / dt_s
                    if vel > max_angular_velocity_rad_s:
                        report.issues.append(
                            QcIssue(
                                severity="warning",
                                code="HIGH_ANGULAR_VELOCITY",
                                message=(
                                    f"Angular velocity {vel:.2f} rad/s between {prev_t}ms and "
                                    f"{kf.t_ms}ms exceeds {max_angular_velocity_rad_s} rad/s."
                                ),
                                bone_or_track=bone_name,
                            )
                        )

            prev_t = kf.t_ms
            prev_q = kf.q

    _check_arm_torso_collisions(clip, report)

    for expr_name, frames in clip.expression_tracks.items():
        prev_t = None
        for kf in frames:
            if kf.t_ms > clip.duration_ms:
                report.issues.append(
                    QcIssue(
                        severity="error",
                        code="EXPRESSION_OUT_OF_BOUNDS",
                        message=f"Expression t={kf.t_ms}ms exceeds duration_ms={clip.duration_ms}.",
                        bone_or_track=expr_name,
                    )
                )
            if prev_t is not None and kf.t_ms <= prev_t:
                report.issues.append(
                    QcIssue(
                        severity="error",
                        code="NON_MONOTONIC_EXPRESSION",
                        message=f"Expression t={kf.t_ms}ms is not strictly after {prev_t}ms.",
                        bone_or_track=expr_name,
                    )
                )
            prev_t = kf.t_ms

    return report
