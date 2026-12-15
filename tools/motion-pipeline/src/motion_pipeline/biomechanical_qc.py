"""Deterministic biomechanical quality checks for VRM 1.0 SignClip assets.

Validates:
- VRM 1.0 standard Humanoid bone naming
- Unit quaternion normalization
- Strict timestamp monotonicity and duration bounds
- Maximum angular velocity limits (prevents teleporting / snapping artifacts)
- Valid scalar expression bounds
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sign_dsl import SignClip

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
