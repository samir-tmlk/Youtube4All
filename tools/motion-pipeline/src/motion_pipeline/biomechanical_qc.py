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

from sign_dsl import SignClip, SignStroke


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

    # Flag sustained hand-tracking dropouts (>= 200 ms) inside the lexical stroke (X-23)
    if clip.source != "procedural":
        max_gap = measure_max_hand_gap_ms(clip)
        if max_gap >= 200:
            report.issues.append(
                QcIssue(
                    severity="warning",
                    code="HAND_TRACKING_GAP",
                    message=(
                        f"Active hand tracking lost for {max_gap}ms inside stroke "
                        "(>= 200ms threshold)."
                    ),
                    bone_or_track="rightHand",
                )
            )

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


@dataclass(frozen=True)
class ClipGeometryMetrics:
    """Detailed 3D geometry & tracking diagnostics for candidate selection and regression gates."""

    max_forearm_torso_pen_m: float
    min_arm_arm_dist_m: float | None
    median_head_abs_pitch_deg: float
    active_hand_stroke_coverage: float
    max_angular_velocity_rad_s: float
    max_palm_speed_m_s: float = 0.0
    max_hand_gap_ms: int = 0


def measure_max_hand_gap_ms(clip: SignClip) -> int:
    """Return the longest contiguous hand-tracking dropout (ms) inside the stroke window (X-23)."""
    if clip.source == "procedural":
        return 0
    s0 = clip.stroke.start_ms if clip.stroke else 0
    s1 = clip.stroke.end_ms if clip.stroke else clip.duration_ms
    if s1 <= s0:
        return 0

    sides: list[str] = []
    if clip.anchor_hand == "right" and "rightUpperArm" in clip.bone_tracks:
        sides.append("right")
    elif clip.anchor_hand == "left" and "leftUpperArm" in clip.bone_tracks:
        sides.append("left")
    else:
        for s in ("right", "left"):
            if f"{s}UpperArm" in clip.bone_tracks and f"{s}Hand" in clip.bone_tracks:
                sides.append(s)

    worst_gap = 0
    for side in sides:
        hand_kfs = clip.bone_tracks.get(f"{side}Hand") or clip.bone_tracks.get(f"{side}IndexProximal") or []
        in_stroke = [k.t_ms for k in hand_kfs if s0 <= k.t_ms <= s1]
        if not in_stroke:
            worst_gap = max(worst_gap, s1 - s0)
            continue
        gap = max(in_stroke[0] - s0, s1 - in_stroke[-1])
        for i in range(1, len(in_stroke)):
            gap = max(gap, in_stroke[i] - in_stroke[i - 1])
        worst_gap = max(worst_gap, gap)
    return worst_gap


def estimate_relative_stroke_from_clip(clip: SignClip) -> SignStroke | None:
    """Re-estimate a tight lexical stroke [start_ms, end_ms] using per-clip relative hand height & speed (X-22).

    Seated signers rest their hands higher than the canonical standing rest band, so rest
    is detected relative to each clip's own 10th-percentile floor and 92nd-percentile peak
    rather than a fixed Y threshold.
    """
    if clip.source == "procedural" or clip.duration_ms < 260:
        return clip.stroke

    conv = load_canonical_conventions()
    skel = conv["skeleton"]
    ts = sorted({k.t_ms for s in ("rightUpperArm", "leftUpperArm") for k in clip.bone_tracks.get(s, [])})
    if len(ts) < 5:
        return clip.stroke

    def _fk_palm(side_name: str, t_ms: int) -> tuple[float, float, float] | None:
        u_kfs = clip.bone_tracks.get(f"{side_name}UpperArm")
        if not u_kfs:
            return None
        uk = min(u_kfs, key=lambda k: abs(k.t_ms - t_ms))
        l_kfs = clip.bone_tracks.get(f"{side_name}LowerArm")
        ql = min(l_kfs, key=lambda k: abs(k.t_ms - t_ms)).q if l_kfs else (0.0, 0.0, 0.0, 1.0)
        qw = _quat_mul(uk.q, ql)
        sh = (-0.16 if side_name == "right" else 0.16, 1.41, 0.0)
        ua = tuple(skel[f"{side_name}LowerArm"]["offset"])
        la = tuple(skel[f"{side_name}Hand"]["offset"])
        po = (-0.07, 0.0, 0.0) if side_name == "right" else (0.07, 0.0, 0.0)
        el_d = _rotate_vec_by_quat(ua, uk.q)
        la_d = _rotate_vec_by_quat(la, qw)
        po_d = _rotate_vec_by_quat(po, qw)
        return (
            sh[0] + el_d[0] + la_d[0] + po_d[0],
            sh[1] + el_d[1] + la_d[1] + po_d[1],
            sh[2] + el_d[2] + la_d[2] + po_d[2],
        )

    r_palms = [_fk_palm("right", t) for t in ts]
    l_palms = [_fk_palm("left", t) for t in ts]
    if clip.anchor_hand == "right" and any(p is not None for p in r_palms):
        active_series: tuple[list[tuple[float, float, float] | None], ...] = (r_palms,)
    elif clip.anchor_hand == "left" and any(p is not None for p in l_palms):
        active_series = (l_palms,)
    else:
        active_series = (r_palms, l_palms)

    heights: list[float] = []
    for i in range(len(ts)):
        ys = [s[i][1] for s in active_series if s[i] is not None]
        heights.append(max(ys) if ys else 0.0)

    raw_speeds: list[float] = [0.0]
    for i in range(1, len(ts)):
        dt_s = max((ts[i] - ts[i - 1]) / 1000.0, 1e-3)
        v_max = 0.0
        for s in active_series:
            if s[i] is not None and s[i - 1] is not None:
                v_max = max(v_max, math.dist(s[i], s[i - 1]) / dt_s)  # type: ignore[arg-type]
        raw_speeds.append(v_max)

    speeds = [
        sum(raw_speeds[max(0, i - 1) : min(len(raw_speeds), i + 2)])
        / (min(len(raw_speeds), i + 2) - max(0, i - 1))
        for i in range(len(raw_speeds))
    ]
    peak_speed = max(speeds) if speeds else 0.0
    if peak_speed < 0.04:
        return clip.stroke

    h_sorted = sorted(heights)
    h_floor = h_sorted[int(0.10 * (len(h_sorted) - 1))]
    h_peak = h_sorted[int(0.92 * (len(h_sorted) - 1))]
    lift_range = h_peak - h_floor

    active_idx: list[int] = []
    if lift_range >= 0.08:
        # Per-clip relative elevation gate trims seated rest lead-in and lead-out
        h_elev = h_floor + 0.35 * lift_range
        h_high = h_floor + 0.65 * lift_range
        active_idx = [
            i
            for i in range(len(ts))
            if heights[i] >= h_elev and (speeds[i] >= 0.14 * peak_speed or heights[i] >= h_high)
        ]

    if len(active_idx) < 2:
        for ratio in (0.22, 0.30, 0.38, 0.48):
            cand = [i for i, v in enumerate(speeds) if v >= peak_speed * ratio]
            if len(cand) >= 2:
                active_idx = cand
                if ts[cand[-1]] - ts[cand[0]] <= 2400:
                    break

    if len(active_idx) < 2:
        return clip.stroke

    start_ms = max(0, ts[active_idx[0]])
    end_ms = min(clip.duration_ms, ts[active_idx[-1]])

    min_stroke_ms = min(2400, max(260, round(0.30 * clip.duration_ms)))
    if end_ms - start_ms < min_stroke_ms:
        needed = min_stroke_ms - (end_ms - start_ms)
        start_ms = max(0, start_ms - needed // 2)
        end_ms = min(clip.duration_ms, end_ms + (needed - needed // 2))
        if end_ms - start_ms < min_stroke_ms:
            if start_ms == 0:
                end_ms = min(clip.duration_ms, min_stroke_ms)
            elif end_ms == clip.duration_ms:
                start_ms = max(0, clip.duration_ms - min_stroke_ms)

    if end_ms - start_ms > 2400:
        peak_i = max(range(len(ts)), key=lambda i: heights[i] + 0.15 * speeds[i])
        peak_t = ts[peak_i]
        start_ms = max(0, min(peak_t - 1200, clip.duration_ms - 2400))
        end_ms = min(clip.duration_ms, start_ms + 2400)

    if end_ms - start_ms < 80:
        return clip.stroke
    return SignStroke(start_ms=start_ms, end_ms=end_ms)


def _seg_seg_dist(
    a0: tuple[float, float, float],
    a1: tuple[float, float, float],
    b0: tuple[float, float, float],
    b1: tuple[float, float, float],
) -> float:
    best = 999.0
    for i in range(11):
        ta = i / 10.0
        pa = (a0[0] + ta * (a1[0] - a0[0]), a0[1] + ta * (a1[1] - a0[1]), a0[2] + ta * (a1[2] - a0[2]))
        for j in range(11):
            tb = j / 10.0
            pb = (b0[0] + tb * (b1[0] - b0[0]), b0[1] + tb * (b1[1] - b0[1]), b0[2] + tb * (b1[2] - b0[2]))
            d = math.dist(pa, pb)
            best = min(best, d)
    return best


def measure_clip_geometry(clip: SignClip) -> ClipGeometryMetrics:
    """Measure forearm-torso clearance, arm-arm clearance, head pitch, hand coverage, and speed."""
    conv = load_canonical_conventions()
    skel = conv["skeleton"]
    torso = conv["torso_box"]
    s0 = clip.stroke.start_ms if clip.stroke else 0
    s1 = clip.stroke.end_ms if clip.stroke else clip.duration_ms

    max_vel = 0.0
    for frames in clip.bone_tracks.values():
        for i in range(1, len(frames)):
            dt = (frames[i].t_ms - frames[i - 1].t_ms) / 1000.0
            if dt > 0:
                max_vel = max(max_vel, quaternion_angle_rad(frames[i - 1].q, frames[i].q) / dt)

    head_pitches: list[float] = []
    if "head" in clip.bone_tracks:
        for kf in clip.bone_tracks["head"]:
            fwd = _rotate_vec_by_quat((0.0, 0.0, 1.0), kf.q)
            head_pitches.append(abs(math.degrees(math.atan2(-fwd[1], math.hypot(fwd[0], fwd[2])))))
    head_pitches.sort()
    med_pitch = head_pitches[len(head_pitches) // 2] if head_pitches else 0.0

    # Active hand coverage during stroke
    active_cov = 1.0
    if clip.source != "procedural":
        side = "right" if clip.anchor_hand == "right" else ("left" if clip.anchor_hand == "left" else None)
        if side is not None:
            arm_ts = [k.t_ms for k in clip.bone_tracks.get(f"{side}UpperArm", []) if s0 <= k.t_ms <= s1]
            hand_ts = [k.t_ms for k in clip.bone_tracks.get(f"{side}Hand", []) if s0 <= k.t_ms <= s1]
            if arm_ts:
                active_cov = len(hand_ts) / len(arm_ts)

    def _fk_arm(side_name: str, t_ms: int) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        u_kfs = clip.bone_tracks.get(f"{side_name}UpperArm", [])
        if not u_kfs:
            return None
        uk = min(u_kfs, key=lambda k: abs(k.t_ms - t_ms))
        l_kfs = clip.bone_tracks.get(f"{side_name}LowerArm", [])
        ql = min(l_kfs, key=lambda k: abs(k.t_ms - t_ms)).q if l_kfs else (0.0, 0.0, 0.0, 1.0)
        qw = _quat_mul(uk.q, ql)
        sh = (-0.16 if side_name == "right" else 0.16, 1.41, 0.0)
        ua = tuple(skel[f"{side_name}LowerArm"]["offset"])
        la = tuple(skel[f"{side_name}Hand"]["offset"])
        po = (-0.07, 0.0, 0.0) if side_name == "right" else (0.07, 0.0, 0.0)
        el_d = _rotate_vec_by_quat(ua, uk.q)
        la_d = _rotate_vec_by_quat(la, qw)
        po_d = _rotate_vec_by_quat(po, qw)
        el = (sh[0] + el_d[0], sh[1] + el_d[1], sh[2] + el_d[2])
        wr = (el[0] + la_d[0], el[1] + la_d[1], el[2] + la_d[2])
        pm = (wr[0] + po_d[0], wr[1] + po_d[1], wr[2] + po_d[2])
        return el, pm

    max_torso_pen = 0.0
    min_arm_dist: float | None = None
    max_palm_speed = 0.0
    prev_palm: dict[str, tuple[int, tuple[float, float, float]]] = {}
    for t in range(s0, s1 + 1, 33):
        ra = _fk_arm("right", t)
        la = _fk_arm("left", t)
        if ra is not None and la is not None:
            d = _seg_seg_dist(ra[0], ra[1], la[0], la[1])
            min_arm_dist = d if min_arm_dist is None else min(min_arm_dist, d)
        for side_name, arm in (("right", ra), ("left", la)):
            if arm is None:
                continue
            if side_name in prev_palm:
                pt_prev, p_prev = prev_palm[side_name]
                dt_s = (t - pt_prev) / 1000.0
                if dt_s > 0:
                    max_palm_speed = max(max_palm_speed, math.dist(arm[1], p_prev) / dt_s)
            prev_palm[side_name] = (t, arm[1])
            for i in range(11):
                u = i / 10.0
                px = arm[0][0] + u * (arm[1][0] - arm[0][0])
                py = arm[0][1] + u * (arm[1][1] - arm[0][1])
                pz = arm[0][2] + u * (arm[1][2] - arm[0][2])
                if (
                    abs(px) < torso["half_width"]
                    and torso["min_y"] < py < torso["max_y"]
                    and torso["back_z"] < pz < torso["front_z"]
                ):
                    pen = min(torso["front_z"] - pz, torso["half_width"] - abs(px))
                    max_torso_pen = max(max_torso_pen, pen)

    return ClipGeometryMetrics(
        max_forearm_torso_pen_m=round(max_torso_pen, 4),
        min_arm_arm_dist_m=round(min_arm_dist, 4) if min_arm_dist is not None else None,
        median_head_abs_pitch_deg=round(med_pitch, 2),
        active_hand_stroke_coverage=round(active_cov, 4),
        max_angular_velocity_rad_s=round(max_vel, 2),
        max_palm_speed_m_s=round(max_palm_speed, 2),
        max_hand_gap_ms=measure_max_hand_gap_ms(clip),
    )
