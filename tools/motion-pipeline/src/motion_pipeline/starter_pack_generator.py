"""Generate the original open-licensed (CC0-1.0 / CC-BY-4.0) ASL starter pack.

Produces biomechanically validated VRM 1.0 procedural SignClip files and
packs/asl-starter/manifest.json with zero third-party non-commercial data.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from sign_dsl import (
    DominantHand,
    LexiconEntry,
    PackManifest,
    QuaternionKeyframe,
    ScalarKeyframe,
    SignClip,
    SignStroke,
)

from .biomechanical_qc import euler_xyz_to_quat, validate_sign_clip

# Neutral relaxed arm rest Euler angles (radians) in VRM 1.0 normalized bone space
REST_RIGHT_UPPER = (0.05, 0.0, -1.05)
REST_LEFT_UPPER = (0.05, 0.0, 1.05)
REST_LOWER = (0.0, 0.0, 0.0)
REST_HAND = (0.0, 0.0, 0.0)


def _deg(x: float, y: float, z: float) -> tuple[float, float, float]:
    return (math.radians(x), math.radians(y), math.radians(z))


def _bone_track(
    keyframes: list[tuple[int, tuple[float, float, float]]],
) -> list[QuaternionKeyframe]:
    """Emit VRM 1.0 normalized bone quaternions (+Z forward, +X character left, +Y up).

    Specs are authored in intuitive viewer-facing Euler coordinates and mapped into
    VRM 1.0 normalized humanoid space via the 180-deg Y-axis basis change
    (x, y, z, w) -> (-x, y, -z, w).
    """
    out: list[QuaternionKeyframe] = []
    for t, (rx, ry, rz) in keyframes:
        qx, qy, qz, qw = euler_xyz_to_quat(rx, ry, rz)
        out.append(QuaternionKeyframe(t_ms=t, q=(-qx, qy, -qz, qw)))
    return out


def _finger_curl_tracks(
    side: str,
    duration_ms: int,
    curls_deg: dict[str, float],
) -> dict[str, list[QuaternionKeyframe]]:
    """Build smooth curl/uncurl tracks for finger proximal + intermediate joints."""
    tracks: dict[str, list[QuaternionKeyframe]] = {}
    t_in = int(duration_ms * 0.25)
    t_hold = int(duration_ms * 0.72)
    sign = -1.0 if side == "right" else 1.0

    for finger, angle_deg in curls_deg.items():
        if finger == "Thumb":
            prox_bone = f"{side}ThumbProximal"
            dist_bone = f"{side}ThumbDistal"
            tracks[prox_bone] = _bone_track(
                [
                    (0, _deg(0, 0, 0)),
                    (t_in, _deg(0, sign * angle_deg * 0.6, sign * angle_deg * 0.3)),
                    (t_hold, _deg(0, sign * angle_deg * 0.6, sign * angle_deg * 0.3)),
                    (duration_ms, _deg(0, 0, 0)),
                ]
            )
            tracks[dist_bone] = _bone_track(
                [
                    (0, _deg(0, 0, 0)),
                    (t_in, _deg(0, sign * angle_deg * 0.5, 0)),
                    (t_hold, _deg(0, sign * angle_deg * 0.5, 0)),
                    (duration_ms, _deg(0, 0, 0)),
                ]
            )
        else:
            prox_bone = f"{side}{finger}Proximal"
            mid_bone = f"{side}{finger}Intermediate"
            tracks[prox_bone] = _bone_track(
                [
                    (0, _deg(0, 0, 0)),
                    (t_in, _deg(0, 0, sign * angle_deg)),
                    (t_hold, _deg(0, 0, sign * angle_deg)),
                    (duration_ms, _deg(0, 0, 0)),
                ]
            )
            tracks[mid_bone] = _bone_track(
                [
                    (0, _deg(0, 0, 0)),
                    (t_in, _deg(0, 0, sign * angle_deg * 0.85)),
                    (t_hold, _deg(0, 0, sign * angle_deg * 0.85)),
                    (duration_ms, _deg(0, 0, 0)),
                ]
            )
    return tracks


def _expr_pulse(duration_ms: int, peak: float) -> list[ScalarKeyframe]:
    return [
        ScalarKeyframe(t_ms=0, v=0.0),
        ScalarKeyframe(t_ms=int(duration_ms * 0.25), v=peak),
        ScalarKeyframe(t_ms=int(duration_ms * 0.75), v=peak),
        ScalarKeyframe(t_ms=duration_ms, v=0.0),
    ]


@dataclass(frozen=True)
class StarterSignSpec:
    sign_id: str
    gloss: str
    aliases: list[str]
    tags: list[str]
    duration_ms: int
    anchor_hand: DominantHand
    right_upper: list[tuple[int, tuple[float, float, float]]] | None = None
    right_lower: list[tuple[int, tuple[float, float, float]]] | None = None
    right_hand: list[tuple[int, tuple[float, float, float]]] | None = None
    left_upper: list[tuple[int, tuple[float, float, float]]] | None = None
    left_lower: list[tuple[int, tuple[float, float, float]]] | None = None
    left_hand: list[tuple[int, tuple[float, float, float]]] | None = None
    head: list[tuple[int, tuple[float, float, float]]] | None = None
    right_curls: dict[str, float] | None = None
    left_curls: dict[str, float] | None = None
    expressions: dict[str, float] | None = None


def _build_clip(spec: StarterSignSpec) -> SignClip:
    bone_tracks: dict[str, list[QuaternionKeyframe]] = {}

    if spec.right_upper:
        bone_tracks["rightUpperArm"] = _bone_track(spec.right_upper)
    if spec.right_lower:
        bone_tracks["rightLowerArm"] = _bone_track(spec.right_lower)
    if spec.right_hand:
        bone_tracks["rightHand"] = _bone_track(spec.right_hand)
    if spec.left_upper:
        bone_tracks["leftUpperArm"] = _bone_track(spec.left_upper)
    if spec.left_lower:
        bone_tracks["leftLowerArm"] = _bone_track(spec.left_lower)
    if spec.left_hand:
        bone_tracks["leftHand"] = _bone_track(spec.left_hand)
    if spec.head:
        bone_tracks["head"] = _bone_track(spec.head)

    if spec.right_curls:
        bone_tracks.update(_finger_curl_tracks("right", spec.duration_ms, spec.right_curls))
    if spec.left_curls:
        bone_tracks.update(_finger_curl_tracks("left", spec.duration_ms, spec.left_curls))

    expression_tracks = {
        expr: _expr_pulse(spec.duration_ms, peak)
        for expr, peak in (spec.expressions or {}).items()
    }

    stroke_start = int(spec.duration_ms * 0.28)
    stroke_end = max(stroke_start + 50, int(spec.duration_ms * 0.68))

    return SignClip(
        version="1.0",
        sign_id=spec.sign_id,
        language="ASL",
        fps=30,
        duration_ms=spec.duration_ms,
        license="CC0-1.0",
        source="procedural",
        anchor_hand=spec.anchor_hand,
        stroke=SignStroke(start_ms=stroke_start, end_ms=min(spec.duration_ms, stroke_end)),
        bone_tracks=bone_tracks,
        expression_tracks=expression_tracks,
    )


def _tuck_into_signing_space(
    euler: tuple[float, float, float],
    *,
    side: str,
) -> tuple[float, float, float]:
    """Tuck upper-arm poses forward (+Z) and comfortably lowered into compact ASL signing space (|x| <= 0.46m)."""
    rx, ry, rz = euler
    yaw_tuck = math.radians(34.0)
    drop_tuck = math.radians(24.0)
    if side == "right":
        # Before VRM0->VRM1 (-x, y, -z, w): +ry swings right arm forward (+Z), -rz lowers right arm (-Y)
        return (rx * 0.45, max(ry, math.radians(18.0)) + yaw_tuck, rz - drop_tuck)
    # Mirror for left arm: -ry swings left arm forward (+Z), +rz lowers left arm (-Y)
    return (rx * 0.45, min(ry, -math.radians(18.0)) - yaw_tuck, rz + drop_tuck)


def _symmetric_both_arm_spec(
    *,
    sign_id: str,
    gloss: str,
    aliases: list[str],
    tags: list[str],
    duration_ms: int,
    ru_mid: tuple[float, float, float],
    ru_end: tuple[float, float, float],
    rl_mid: tuple[float, float, float],
    rl_end: tuple[float, float, float],
    rh_mid: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rh_end: tuple[float, float, float] = (0.0, 0.0, 0.0),
    curls: dict[str, float] | None = None,
    expressions: dict[str, float] | None = None,
) -> StarterSignSpec:
    t1 = int(duration_ms * 0.28)
    t2 = int(duration_ms * 0.68)
    ru_mid_t = _tuck_into_signing_space(ru_mid, side="right")
    ru_end_t = _tuck_into_signing_space(ru_end, side="right")
    lu_mid_t = (ru_mid_t[0], -ru_mid_t[1], -ru_mid_t[2])
    lu_end_t = (ru_end_t[0], -ru_end_t[1], -ru_end_t[2])
    ll_mid = (rl_mid[0], -rl_mid[1], -rl_mid[2])
    ll_end = (rl_end[0], -rl_end[1], -rl_end[2])
    lh_mid = (rh_mid[0], -rh_mid[1], -rh_mid[2])
    lh_end = (rh_end[0], -rh_end[1], -rh_end[2])
    return StarterSignSpec(
        sign_id=sign_id,
        gloss=gloss,
        aliases=aliases,
        tags=tags,
        duration_ms=duration_ms,
        anchor_hand="both",
        right_upper=[(0, REST_RIGHT_UPPER), (t1, ru_mid_t), (t2, ru_end_t), (duration_ms, REST_RIGHT_UPPER)],
        right_lower=[(0, REST_LOWER), (t1, rl_mid), (t2, rl_end), (duration_ms, REST_LOWER)],
        right_hand=[(0, REST_HAND), (t1, rh_mid), (t2, rh_end), (duration_ms, REST_HAND)],
        left_upper=[(0, REST_LEFT_UPPER), (t1, lu_mid_t), (t2, lu_end_t), (duration_ms, REST_LEFT_UPPER)],
        left_lower=[(0, REST_LOWER), (t1, ll_mid), (t2, ll_end), (duration_ms, REST_LOWER)],
        left_hand=[(0, REST_HAND), (t1, lh_mid), (t2, lh_end), (duration_ms, REST_HAND)],
        right_curls=curls,
        left_curls=curls,
        expressions=expressions,
    )


def _asymmetric_both_arm_spec(
    *,
    sign_id: str,
    gloss: str,
    aliases: list[str],
    tags: list[str],
    duration_ms: int,
    ru_mid: tuple[float, float, float],
    ru_end: tuple[float, float, float],
    rl_mid: tuple[float, float, float],
    rl_end: tuple[float, float, float],
    rh_mid: tuple[float, float, float],
    rh_end: tuple[float, float, float],
    lu_mid: tuple[float, float, float],
    lu_end: tuple[float, float, float],
    ll_mid: tuple[float, float, float],
    ll_end: tuple[float, float, float],
    lh_mid: tuple[float, float, float],
    lh_end: tuple[float, float, float],
    right_curls: dict[str, float] | None = None,
    left_curls: dict[str, float] | None = None,
    expressions: dict[str, float] | None = None,
) -> StarterSignSpec:
    """Asymmetric two-handed ASL sign with independent base (left) and active (right) hand poses."""
    t1 = int(duration_ms * 0.28)
    t2 = int(duration_ms * 0.68)
    ru_mid_t = _tuck_into_signing_space(ru_mid, side="right")
    ru_end_t = _tuck_into_signing_space(ru_end, side="right")
    lu_mid_t = _tuck_into_signing_space(lu_mid, side="left")
    lu_end_t = _tuck_into_signing_space(lu_end, side="left")
    return StarterSignSpec(
        sign_id=sign_id,
        gloss=gloss,
        aliases=aliases,
        tags=tags,
        duration_ms=duration_ms,
        anchor_hand="both",
        right_upper=[(0, REST_RIGHT_UPPER), (t1, ru_mid_t), (t2, ru_end_t), (duration_ms, REST_RIGHT_UPPER)],
        right_lower=[(0, REST_LOWER), (t1, rl_mid), (t2, rl_end), (duration_ms, REST_LOWER)],
        right_hand=[(0, REST_HAND), (t1, rh_mid), (t2, rh_end), (duration_ms, REST_HAND)],
        left_upper=[(0, REST_LEFT_UPPER), (t1, lu_mid_t), (t2, lu_end_t), (duration_ms, REST_LEFT_UPPER)],
        left_lower=[(0, REST_LOWER), (t1, ll_mid), (t2, ll_end), (duration_ms, REST_LOWER)],
        left_hand=[(0, REST_HAND), (t1, lh_mid), (t2, lh_end), (duration_ms, REST_HAND)],
        right_curls=right_curls,
        left_curls=left_curls if left_curls is not None else right_curls,
        expressions=expressions,
    )


def _right_hand_spec(
    *,
    sign_id: str,
    gloss: str,
    aliases: list[str],
    tags: list[str],
    duration_ms: int,
    ru_mid: tuple[float, float, float],
    ru_end: tuple[float, float, float],
    rl_mid: tuple[float, float, float],
    rl_end: tuple[float, float, float],
    rh_mid: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rh_end: tuple[float, float, float] = (0.0, 0.0, 0.0),
    head: list[tuple[int, tuple[float, float, float]]] | None = None,
    curls: dict[str, float] | None = None,
    expressions: dict[str, float] | None = None,
) -> StarterSignSpec:
    t1 = int(duration_ms * 0.28)
    t2 = int(duration_ms * 0.68)
    ru_mid_t = _tuck_into_signing_space(ru_mid, side="right")
    ru_end_t = _tuck_into_signing_space(ru_end, side="right")
    return StarterSignSpec(
        sign_id=sign_id,
        gloss=gloss,
        aliases=aliases,
        tags=tags,
        duration_ms=duration_ms,
        anchor_hand="right",
        right_upper=[(0, REST_RIGHT_UPPER), (t1, ru_mid_t), (t2, ru_end_t), (duration_ms, REST_RIGHT_UPPER)],
        right_lower=[(0, REST_LOWER), (t1, rl_mid), (t2, rl_end), (duration_ms, REST_LOWER)],
        right_hand=[(0, REST_HAND), (t1, rh_mid), (t2, rh_end), (duration_ms, REST_HAND)],
        head=head,
        right_curls=curls,
        expressions=expressions,
    )


# Curated 32-sign ASL core starter vocabulary (100% original procedural CC0-1.0 animations)
FIST_CURLS = {"Thumb": 35, "Index": 75, "Middle": 78, "Ring": 80, "Little": 80}
POINT_CURLS = {"Thumb": 35, "Index": 0, "Middle": 78, "Ring": 80, "Little": 80}
V_CURLS = {"Thumb": 40, "Index": 0, "Middle": 0, "Ring": 80, "Little": 80}
CLAW_CURLS = {"Thumb": 25, "Index": 35, "Middle": 35, "Ring": 35, "Little": 35}
OPEN_CURLS = {"Thumb": 5, "Index": 5, "Middle": 5, "Ring": 5, "Little": 5}

STARTER_SPECS: list[StarterSignSpec] = [
    # --- Greetings & Social ---
    _right_hand_spec(
        sign_id="HELLO",
        gloss="HELLO",
        aliases=["hi", "hey", "greetings", "hello"],
        tags=["greeting", "core"],
        duration_ms=750,
        ru_mid=_deg(20, 28, 36),
        ru_end=_deg(16, 36, 46),
        rl_mid=_deg(0, 74, 14),
        rl_end=_deg(0, 48, 8),
        rh_mid=_deg(6, 12, -6),
        rh_end=_deg(2, -10, -10),
        curls=OPEN_CURLS,
        expressions={"browInnerUp": 0.45, "mouthSmileLeft": 0.5, "mouthSmileRight": 0.5},
    ),
    _right_hand_spec(
        sign_id="THANK_YOU",
        gloss="THANK YOU",
        aliases=["thanks", "thank you", "grateful", "appreciate"],
        tags=["social", "core"],
        duration_ms=700,
        ru_mid=_deg(30, 18, 12),
        ru_end=_deg(48, 8, -14),
        rl_mid=_deg(0, 92, 10),
        rl_end=_deg(0, 32, 0),
        rh_mid=_deg(-12, 0, 0),
        rh_end=_deg(10, 0, 0),
        head=[(0, _deg(0, 0, 0)), (250, _deg(6, 0, 0)), (500, _deg(10, 0, 0)), (700, _deg(0, 0, 0))],
        curls=OPEN_CURLS,
        expressions={"mouthSmileLeft": 0.55, "mouthSmileRight": 0.55},
    ),
    _right_hand_spec(
        sign_id="PLEASE",
        gloss="PLEASE",
        aliases=["please", "kindly"],
        tags=["social", "core"],
        duration_ms=800,
        ru_mid=_deg(18, 22, -16),
        ru_end=_deg(26, 28, -22),
        rl_mid=_deg(0, 88, 12),
        rl_end=_deg(0, 82, 22),
        curls=OPEN_CURLS,
        expressions={"browInnerUp": 0.35},
    ),
    _right_hand_spec(
        sign_id="SORRY",
        gloss="SORRY",
        aliases=["sorry", "apologize", "excuse"],
        tags=["social", "core"],
        duration_ms=800,
        ru_mid=_deg(20, 24, -18),
        ru_end=_deg(28, 30, -24),
        rl_mid=_deg(0, 92, 16),
        rl_end=_deg(0, 84, 24),
        curls=FIST_CURLS,
        expressions={"browInnerUp": 0.6, "mouthFrownLeft": 0.35, "mouthFrownRight": 0.35},
    ),
    _right_hand_spec(
        sign_id="WELCOME",
        gloss="WELCOME",
        aliases=["welcome", "invite"],
        tags=["greeting", "core"],
        duration_ms=850,
        ru_mid=_deg(40, -10, -10),
        ru_end=_deg(20, 28, -24),
        rl_mid=_deg(0, 28, 0),
        rl_end=_deg(0, 76, 12),
        curls=OPEN_CURLS,
        expressions={"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5},
    ),
    _right_hand_spec(
        sign_id="GOODBYE",
        gloss="GOODBYE",
        aliases=["bye", "goodbye", "farewell", "see you"],
        tags=["greeting", "core"],
        duration_ms=750,
        ru_mid=_deg(18, 12, 32),
        ru_end=_deg(18, 12, 32),
        rl_mid=_deg(0, 70, 10),
        rl_end=_deg(0, 70, 10),
        rh_mid=_deg(-18, 0, 10),
        rh_end=_deg(24, 0, -10),
        curls=OPEN_CURLS,
        expressions={"mouthSmileLeft": 0.4, "mouthSmileRight": 0.4},
    ),
    # --- Pronouns ---
    _right_hand_spec(
        sign_id="I",
        gloss="I",
        aliases=["i", "me", "my", "myself"],
        tags=["pronoun", "core"],
        duration_ms=450,
        ru_mid=_deg(16, 26, -20),
        ru_end=_deg(18, 28, -22),
        rl_mid=_deg(0, 96, 18),
        rl_end=_deg(0, 98, 20),
        curls=POINT_CURLS,
    ),
    _right_hand_spec(
        sign_id="YOU",
        gloss="YOU",
        aliases=["you", "your", "yourself"],
        tags=["pronoun", "core"],
        duration_ms=450,
        ru_mid=_deg(46, 6, -12),
        ru_end=_deg(52, 6, -12),
        rl_mid=_deg(0, 22, 0),
        rl_end=_deg(0, 18, 0),
        curls=POINT_CURLS,
    ),
    _right_hand_spec(
        sign_id="WE",
        gloss="WE",
        aliases=["we", "us", "our", "ourselves"],
        tags=["pronoun", "core"],
        duration_ms=650,
        ru_mid=_deg(22, 24, -14),
        ru_end=_deg(22, -10, -24),
        rl_mid=_deg(0, 88, 12),
        rl_end=_deg(0, 82, 8),
        curls=POINT_CURLS,
    ),
    _right_hand_spec(
        sign_id="THEY",
        gloss="THEY",
        aliases=["they", "them", "their", "those"],
        tags=["pronoun", "core"],
        duration_ms=600,
        ru_mid=_deg(44, -16, -10),
        ru_end=_deg(44, 16, -10),
        rl_mid=_deg(0, 24, 0),
        rl_end=_deg(0, 24, 0),
        curls=POINT_CURLS,
    ),
    # --- Core Verbs ---
    # WANT: open/clawed hands palms UP, shoulder-width apart, pulling inward toward torso
    _symmetric_both_arm_spec(
        sign_id="WANT",
        gloss="WANT",
        aliases=["want", "desire", "wish", "would like"],
        tags=["verb", "core"],
        duration_ms=650,
        ru_mid=_deg(38, 2, -20),
        ru_end=_deg(24, 10, -24),
        rl_mid=_deg(0, 34, 4),
        rl_end=_deg(0, 66, 8),
        rh_mid=_deg(155, 0, -6),
        rh_end=_deg(160, 0, -4),
        curls=CLAW_CURLS,
    ),
    _right_hand_spec(
        sign_id="NEED",
        gloss="NEED",
        aliases=["need", "must", "require", "necessary"],
        tags=["verb", "core"],
        duration_ms=600,
        ru_mid=_deg(34, 8, -14),
        ru_end=_deg(26, 8, -22),
        rl_mid=_deg(0, 58, 6),
        rl_end=_deg(0, 68, 8),
        rh_mid=_deg(-10, 0, 0),
        rh_end=_deg(22, 0, 0),
        curls={"Thumb": 35, "Index": 45, "Middle": 78, "Ring": 80, "Little": 80},
        expressions={"browDownLeft": 0.3, "browDownRight": 0.3},
    ),
    _right_hand_spec(
        sign_id="LIKE",
        gloss="LIKE",
        aliases=["like", "enjoy", "prefer"],
        tags=["verb", "core"],
        duration_ms=650,
        ru_mid=_deg(20, 22, -16),
        ru_end=_deg(42, 8, -12),
        rl_mid=_deg(0, 86, 12),
        rl_end=_deg(0, 40, 4),
        curls={"Thumb": 30, "Index": 10, "Middle": 45, "Ring": 10, "Little": 10},
        expressions={"mouthSmileLeft": 0.45, "mouthSmileRight": 0.45},
    ),
    # X-16: Asymmetric crossed-arms X-pose on the chest (right arm in front by ~8.5 cm in Z,
    # both wrists past midline with fists near opposite shoulders, >= 7.5 cm forearm clearance).
    StarterSignSpec(
        sign_id="LOVE",
        gloss="LOVE",
        aliases=["love", "adore"],
        tags=["verb", "core"],
        duration_ms=750,
        anchor_hand="both",
        right_upper=[
            (0, REST_RIGHT_UPPER),
            (210, _deg(48, 82, -74)),
            (510, _deg(50, 85, -75)),
            (750, REST_RIGHT_UPPER),
        ],
        right_lower=[
            (0, REST_LOWER),
            (210, _deg(0, 92, 8)),
            (510, _deg(0, 95, 10)),
            (750, REST_LOWER),
        ],
        right_hand=[
            (0, REST_HAND),
            (210, _deg(10, 0, 0)),
            (510, _deg(10, 0, 0)),
            (750, REST_HAND),
        ],
        left_upper=[
            (0, REST_LEFT_UPPER),
            (210, _deg(10, -88, 52)),
            (510, _deg(10, -90, 50)),
            (750, REST_LEFT_UPPER),
        ],
        left_lower=[
            (0, REST_LOWER),
            (210, _deg(0, -112, -14)),
            (510, _deg(0, -115, -15)),
            (750, REST_LOWER),
        ],
        left_hand=[
            (0, REST_HAND),
            (210, _deg(10, 0, 0)),
            (510, _deg(10, 0, 0)),
            (750, REST_HAND),
        ],
        right_curls=FIST_CURLS,
        left_curls=FIST_CURLS,
        expressions={"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6},
    ),
    _right_hand_spec(
        sign_id="KNOW",
        gloss="KNOW",
        aliases=["know", "aware", "familiar"],
        tags=["verb", "core"],
        duration_ms=550,
        ru_mid=_deg(28, 16, 28),
        ru_end=_deg(26, 18, 24),
        rl_mid=_deg(0, 92, 16),
        rl_end=_deg(0, 96, 18),
        curls=OPEN_CURLS,
    ),
    _right_hand_spec(
        sign_id="UNDERSTAND",
        gloss="UNDERSTAND",
        aliases=["understand", "comprehend", "get it", "got it"],
        tags=["verb", "core"],
        duration_ms=600,
        ru_mid=_deg(28, 14, 28),
        ru_end=_deg(30, 14, 34),
        rl_mid=_deg(0, 90, 14),
        rl_end=_deg(0, 86, 14),
        curls=POINT_CURLS,
        expressions={"browInnerUp": 0.4},
    ),
    # LEARN: left flat palm-up base at chest; right hand lifts from near left palm to forehead
    _asymmetric_both_arm_spec(
        sign_id="LEARN",
        gloss="LEARN",
        aliases=["learn", "study", "education"],
        tags=["verb", "core"],
        duration_ms=800,
        ru_mid=_deg(26, 16, -16),
        ru_end=_deg(28, 16, 28),
        rl_mid=_deg(0, 74, 10),
        rl_end=_deg(0, 92, 16),
        rh_mid=_deg(-10, 0, 6),
        rh_end=_deg(35, 0, 10),
        lu_mid=_deg(24, -16, 28),
        lu_end=_deg(24, -16, 28),
        ll_mid=_deg(0, -72, -10),
        ll_end=_deg(0, -72, -10),
        lh_mid=_deg(160, 0, 0),
        lh_end=_deg(160, 0, 0),
        right_curls=CLAW_CURLS,
        left_curls=OPEN_CURLS,
    ),
    # BUILD: flat hands palms DOWN stacking closely one above the other
    _asymmetric_both_arm_spec(
        sign_id="BUILD",
        gloss="BUILD",
        aliases=["build", "create", "construct", "develop"],
        tags=["verb", "tech", "core"],
        duration_ms=800,
        ru_mid=_deg(30, 18, -12),
        ru_end=_deg(36, 18, 2),
        rl_mid=_deg(0, 76, 12),
        rl_end=_deg(0, 78, 12),
        rh_mid=_deg(-15, 0, 0),
        rh_end=_deg(-15, 0, 0),
        lu_mid=_deg(26, -18, 24),
        lu_end=_deg(30, -18, 14),
        ll_mid=_deg(0, -76, -12),
        ll_end=_deg(0, -76, -12),
        lh_mid=_deg(-15, 0, 0),
        lh_end=_deg(-15, 0, 0),
        right_curls=OPEN_CURLS,
        left_curls=OPEN_CURLS,
    ),
    _right_hand_spec(
        sign_id="WATCH",
        gloss="WATCH",
        aliases=["watch", "look", "view", "observe"],
        tags=["verb", "media", "core"],
        duration_ms=600,
        ru_mid=_deg(34, 8, 8),
        ru_end=_deg(46, 6, -4),
        rl_mid=_deg(0, 64, 6),
        rl_end=_deg(0, 36, 4),
        curls=V_CURLS,
    ),
    _right_hand_spec(
        sign_id="SEE",
        gloss="SEE",
        aliases=["see", "saw", "notice", "visual"],
        tags=["verb", "core"],
        duration_ms=550,
        ru_mid=_deg(28, 12, 18),
        ru_end=_deg(44, 6, 4),
        rl_mid=_deg(0, 84, 12),
        rl_end=_deg(0, 38, 4),
        curls=V_CURLS,
    ),
    # HELP: right A-fist (thumb up, palm inward) resting closely on top of left flat palm UP, lifting together
    _asymmetric_both_arm_spec(
        sign_id="HELP",
        gloss="HELP",
        aliases=["help", "assist", "support", "aid"],
        tags=["verb", "core"],
        duration_ms=700,
        ru_mid=_deg(26, 20, -16),
        ru_end=_deg(38, 20, 2),
        rl_mid=_deg(0, 78, 12),
        rl_end=_deg(0, 76, 12),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(65, 0, 0),
        lu_mid=_deg(24, -18, 28),
        lu_end=_deg(34, -18, 12),
        ll_mid=_deg(0, -76, -12),
        ll_end=_deg(0, -74, -12),
        lh_mid=_deg(165, 0, 0),
        lh_end=_deg(165, 0, 0),
        right_curls={"Thumb": 5, "Index": 75, "Middle": 78, "Ring": 80, "Little": 80},
        left_curls=OPEN_CURLS,
    ),
    _symmetric_both_arm_spec(
        sign_id="GO",
        gloss="GO",
        aliases=["go", "move", "leave", "proceed"],
        tags=["verb", "core"],
        duration_ms=600,
        ru_mid=_deg(26, 10, -18),
        ru_end=_deg(48, 4, -14),
        rl_mid=_deg(0, 64, 6),
        rl_end=_deg(0, 26, 2),
        curls=POINT_CURLS,
    ),
    _symmetric_both_arm_spec(
        sign_id="MAKE",
        gloss="MAKE",
        aliases=["make", "produce", "craft"],
        tags=["verb", "core"],
        duration_ms=700,
        ru_mid=_deg(26, 18, -22),
        ru_end=_deg(30, 14, -18),
        rl_mid=_deg(0, 76, 12),
        rl_end=_deg(0, 78, 16),
        curls=FIST_CURLS,
    ),
    # --- Responses, Questions & Core Concepts ---
    _right_hand_spec(
        sign_id="YES",
        gloss="YES",
        aliases=["yes", "yeah", "yep", "correct", "right", "agree"],
        tags=["response", "core"],
        duration_ms=550,
        ru_mid=_deg(26, 8, 2),
        ru_end=_deg(26, 8, 2),
        rl_mid=_deg(0, 74, 8),
        rl_end=_deg(0, 74, 8),
        rh_mid=_deg(-18, 0, 0),
        rh_end=_deg(26, 0, 0),
        head=[(0, _deg(0, 0, 0)), (180, _deg(12, 0, 0)), (380, _deg(-4, 0, 0)), (550, _deg(0, 0, 0))],
        curls=FIST_CURLS,
    ),
    _right_hand_spec(
        sign_id="NO",
        gloss="NO",
        aliases=["no", "not", "never", "nope", "don't", "cannot"],
        tags=["response", "negation", "core"],
        duration_ms=550,
        ru_mid=_deg(32, 6, -4),
        ru_end=_deg(34, 6, -6),
        rl_mid=_deg(0, 64, 6),
        rl_end=_deg(0, 62, 6),
        head=[(0, _deg(0, 0, 0)), (170, _deg(0, -14, 0)), (380, _deg(0, 14, 0)), (550, _deg(0, 0, 0))],
        curls={"Thumb": 35, "Index": 25, "Middle": 25, "Ring": 80, "Little": 80},
        expressions={"browDownLeft": 0.45, "browDownRight": 0.45},
    ),
    _right_hand_spec(
        sign_id="GOOD",
        gloss="GOOD",
        aliases=["good", "great", "nice", "awesome", "well", "fine"],
        tags=["adjective", "core"],
        duration_ms=650,
        ru_mid=_deg(28, 18, 12),
        ru_end=_deg(38, 10, -18),
        rl_mid=_deg(0, 92, 10),
        rl_end=_deg(0, 50, 4),
        curls=OPEN_CURLS,
        expressions={"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5},
    ),
    _right_hand_spec(
        sign_id="BAD",
        gloss="BAD",
        aliases=["bad", "poor", "wrong", "terrible", "broken"],
        tags=["adjective", "core"],
        duration_ms=650,
        ru_mid=_deg(28, 18, 12),
        ru_end=_deg(38, 10, -24),
        rl_mid=_deg(0, 92, 10),
        rl_end=_deg(0, 42, -8),
        rh_mid=_deg(0, 0, 0),
        rh_end=_deg(35, 20, -25),
        curls=OPEN_CURLS,
        expressions={"browDownLeft": 0.5, "browDownRight": 0.5, "mouthFrownLeft": 0.4, "mouthFrownRight": 0.4},
    ),
    # WHAT: open hands palms UP, held comfortably apart, slight outward shake
    _symmetric_both_arm_spec(
        sign_id="WHAT",
        gloss="WHAT",
        aliases=["what", "which"],
        tags=["question", "core"],
        duration_ms=650,
        ru_mid=_deg(26, -8, -24),
        ru_end=_deg(26, -16, -20),
        rl_mid=_deg(0, 48, -6),
        rl_end=_deg(0, 40, -10),
        rh_mid=_deg(160, 0, -6),
        rh_end=_deg(165, 0, -10),
        curls=OPEN_CURLS,
        expressions={"browDownLeft": 0.6, "browDownRight": 0.6},
    ),
    _right_hand_spec(
        sign_id="WHY",
        gloss="WHY",
        aliases=["why", "reason"],
        tags=["question", "core"],
        duration_ms=650,
        ru_mid=_deg(28, 14, 30),
        ru_end=_deg(36, 4, 8),
        rl_mid=_deg(0, 92, 14),
        rl_end=_deg(0, 62, 6),
        curls={"Thumb": 0, "Index": 70, "Middle": 72, "Ring": 74, "Little": 0},
        expressions={"browDownLeft": 0.6, "browDownRight": 0.6},
    ),
    # HOW: curved hands starting with knuckles near each other, rolling outward to palms UP
    _symmetric_both_arm_spec(
        sign_id="HOW",
        gloss="HOW",
        aliases=["how", "method", "way"],
        tags=["question", "core"],
        duration_ms=650,
        ru_mid=_deg(26, 8, -22),
        ru_end=_deg(30, -4, -18),
        rl_mid=_deg(0, 64, 8),
        rl_end=_deg(0, 50, -2),
        rh_mid=_deg(45, 0, 8),
        rh_end=_deg(155, 0, -8),
        curls=CLAW_CURLS,
        expressions={"browDownLeft": 0.55, "browDownRight": 0.55},
    ),
    # TODAY: Y-hands palms UP, shoulder-width apart, bouncing downward
    _symmetric_both_arm_spec(
        sign_id="TODAY",
        gloss="TODAY",
        aliases=["today", "now", "currently", "present"],
        tags=["time", "core"],
        duration_ms=600,
        ru_mid=_deg(28, 0, -16),
        ru_end=_deg(22, 0, -26),
        rl_mid=_deg(0, 54, 4),
        rl_end=_deg(0, 60, 6),
        rh_mid=_deg(158, 0, 0),
        rh_end=_deg(162, 0, 0),
        curls={"Thumb": 0, "Index": 70, "Middle": 72, "Ring": 74, "Little": 0},
    ),
    # VIDEO: left flat hand vertical (palm facing right); right flat hand rotating cleanly beside it
    _asymmetric_both_arm_spec(
        sign_id="VIDEO",
        gloss="VIDEO",
        aliases=["video", "youtube", "channel", "episode", "clip", "film", "movie"],
        tags=["media", "youtube", "core"],
        duration_ms=700,
        ru_mid=_deg(32, 4, -12),
        ru_end=_deg(34, -4, -10),
        rl_mid=_deg(0, 60, 6),
        rl_end=_deg(0, 54, 4),
        rh_mid=_deg(55, 10, 0),
        rh_end=_deg(105, -10, 0),
        lu_mid=_deg(28, -14, 18),
        lu_end=_deg(28, -14, 18),
        ll_mid=_deg(0, -68, -8),
        ll_end=_deg(0, -68, -8),
        lh_mid=_deg(60, 0, 0),
        lh_end=_deg(60, 0, 0),
        right_curls=OPEN_CURLS,
        left_curls=OPEN_CURLS,
    ),
    # --- CP2 Expansion: Time, Discourse, Tech, Emotions & Common Verbs (32 more -> 64 total) ---
    _right_hand_spec(
        sign_id="TIME",
        gloss="TIME",
        aliases=["time", "clock", "hour", "minute", "schedule"],
        tags=["time", "core"],
        duration_ms=550,
        ru_mid=_deg(24, 24, -22),
        ru_end=_deg(26, 26, -24),
        rl_mid=_deg(0, 86, 14),
        rl_end=_deg(0, 90, 16),
        curls=POINT_CURLS,
    ),
    # START: left flat hand vertical (palm facing right); right index twists cleanly in front/right
    _asymmetric_both_arm_spec(
        sign_id="START",
        gloss="START",
        aliases=["start", "begin", "launch", "open", "initiate"],
        tags=["verb", "core"],
        duration_ms=650,
        ru_mid=_deg(28, 6, -14),
        ru_end=_deg(32, 4, -10),
        rl_mid=_deg(0, 64, 6),
        rl_end=_deg(0, 60, 10),
        rh_mid=_deg(15, 0, 0),
        rh_end=_deg(110, 0, 0),
        lu_mid=_deg(26, -12, 20),
        lu_end=_deg(26, -12, 20),
        ll_mid=_deg(0, -68, -8),
        ll_end=_deg(0, -68, -8),
        lh_mid=_deg(65, 0, 0),
        lh_end=_deg(65, 0, 0),
        right_curls=POINT_CURLS,
        left_curls=OPEN_CURLS,
    ),
    _symmetric_both_arm_spec(
        sign_id="FINISH",
        gloss="FINISH",
        aliases=["finish", "done", "complete", "end", "already"],
        tags=["verb", "time", "core"],
        duration_ms=600,
        ru_mid=_deg(28, 12, -10),
        ru_end=_deg(34, -18, -22),
        rl_mid=_deg(0, 64, 8),
        rl_end=_deg(0, 44, -12),
        curls=OPEN_CURLS,
    ),
    _symmetric_both_arm_spec(
        sign_id="WAIT",
        gloss="WAIT",
        aliases=["wait", "hold on", "pause", "stay"],
        tags=["verb", "core"],
        duration_ms=700,
        ru_mid=_deg(28, 8, -22),
        ru_end=_deg(30, 10, -20),
        rl_mid=_deg(0, 66, 8),
        rl_end=_deg(0, 62, 6),
        curls=OPEN_CURLS,
    ),
    # NEW: left flat palm-up base; right curved hand scoops cleanly above and forward across left palm
    _asymmetric_both_arm_spec(
        sign_id="NEW",
        gloss="NEW",
        aliases=["new", "fresh", "latest", "recent", "modern"],
        tags=["adjective", "core"],
        duration_ms=650,
        ru_mid=_deg(24, 10, -10),
        ru_end=_deg(36, 0, -4),
        rl_mid=_deg(0, 68, 8),
        rl_end=_deg(0, 48, 2),
        rh_mid=_deg(125, 0, 0),
        rh_end=_deg(150, 0, -8),
        lu_mid=_deg(24, -14, 30),
        lu_end=_deg(24, -14, 30),
        ll_mid=_deg(0, -68, -8),
        ll_end=_deg(0, -68, -8),
        lh_mid=_deg(160, 0, 0),
        lh_end=_deg(160, 0, 0),
        right_curls=CLAW_CURLS,
        left_curls=OPEN_CURLS,
    ),
    _right_hand_spec(
        sign_id="OLD",
        gloss="OLD",
        aliases=["old", "age", "ancient", "previous", "legacy"],
        tags=["adjective", "core"],
        duration_ms=650,
        ru_mid=_deg(28, 16, 12),
        ru_end=_deg(20, 16, -24),
        rl_mid=_deg(0, 92, 12),
        rl_end=_deg(0, 72, 8),
        curls=FIST_CURLS,
    ),
    # IMPORTANT: F-hands palms facing inward, starting low and arcing up to chest-level hold
    _symmetric_both_arm_spec(
        sign_id="IMPORTANT",
        gloss="IMPORTANT",
        aliases=["important", "key", "crucial", "essential", "valuable", "worth"],
        tags=["adjective", "core"],
        duration_ms=750,
        ru_mid=_deg(24, 2, -26),
        ru_end=_deg(34, 8, 2),
        rl_mid=_deg(0, 58, 6),
        rl_end=_deg(0, 64, 8),
        rh_mid=_deg(70, 0, 0),
        rh_end=_deg(65, 0, 6),
        curls={"Thumb": 35, "Index": 55, "Middle": 10, "Ring": 10, "Little": 10},
        expressions={"browInnerUp": 0.45},
    ),
    _right_hand_spec(
        sign_id="QUESTION",
        gloss="QUESTION",
        aliases=["question", "ask", "inquire", "query"],
        tags=["discourse", "core"],
        duration_ms=650,
        ru_mid=_deg(36, 6, 12),
        ru_end=_deg(32, 6, -8),
        rl_mid=_deg(0, 62, 6),
        rl_end=_deg(0, 68, 6),
        curls={"Thumb": 35, "Index": 35, "Middle": 78, "Ring": 80, "Little": 80},
        expressions={"browInnerUp": 0.55},
    ),
    # ANSWER: index fingers pointing upward/forward with palms inward, pivoting forward together
    _asymmetric_both_arm_spec(
        sign_id="ANSWER",
        gloss="ANSWER",
        aliases=["answer", "reply", "respond", "solution"],
        tags=["discourse", "core"],
        duration_ms=650,
        ru_mid=_deg(30, 8, 10),
        ru_end=_deg(46, 2, -8),
        rl_mid=_deg(0, 74, 8),
        rl_end=_deg(0, 32, 4),
        rh_mid=_deg(65, 0, 12),
        rh_end=_deg(65, 0, -10),
        lu_mid=_deg(34, -4, 14),
        lu_end=_deg(48, 0, 22),
        ll_mid=_deg(0, -64, -6),
        ll_end=_deg(0, -28, -4),
        lh_mid=_deg(65, 0, -12),
        lh_end=_deg(65, 0, 10),
        right_curls=POINT_CURLS,
        left_curls=POINT_CURLS,
    ),
    _right_hand_spec(
        sign_id="THINK",
        gloss="THINK",
        aliases=["think", "idea", "consider", "believe", "thought"],
        tags=["verb", "core"],
        duration_ms=600,
        ru_mid=_deg(28, 14, 30),
        ru_end=_deg(26, 18, 28),
        rl_mid=_deg(0, 94, 16),
        rl_end=_deg(0, 98, 18),
        curls=POINT_CURLS,
        expressions={"browDownLeft": 0.25, "browDownRight": 0.25},
    ),
    _right_hand_spec(
        sign_id="FEEL",
        gloss="FEEL",
        aliases=["feel", "emotion", "sense", "feeling"],
        tags=["verb", "core"],
        duration_ms=650,
        ru_mid=_deg(18, 24, -22),
        ru_end=_deg(24, 24, -10),
        rl_mid=_deg(0, 90, 14),
        rl_end=_deg(0, 88, 14),
        curls={"Thumb": 10, "Index": 10, "Middle": 50, "Ring": 10, "Little": 10},
    ),
    _right_hand_spec(
        sign_id="SPEAK",
        gloss="SPEAK",
        aliases=["speak", "talk", "say", "tell", "voice", "explain"],
        tags=["verb", "communication", "core"],
        duration_ms=650,
        ru_mid=_deg(30, 16, 14),
        ru_end=_deg(44, 10, -4),
        rl_mid=_deg(0, 90, 12),
        rl_end=_deg(0, 48, 6),
        curls=OPEN_CURLS,
    ),
    _right_hand_spec(
        sign_id="LISTEN",
        gloss="LISTEN",
        aliases=["listen", "hear", "audio", "sound"],
        tags=["verb", "communication", "core"],
        duration_ms=650,
        ru_mid=_deg(24, 10, 26),
        ru_end=_deg(26, 12, 24),
        rl_mid=_deg(0, 94, 14),
        rl_end=_deg(0, 96, 16),
        curls=CLAW_CURLS,
    ),
    _symmetric_both_arm_spec(
        sign_id="READ",
        gloss="READ",
        aliases=["read", "article", "text", "document", "caption", "subtitle"],
        tags=["verb", "core"],
        duration_ms=700,
        ru_mid=_deg(28, 16, -16),
        ru_end=_deg(22, 16, -24),
        rl_mid=_deg(0, 74, 10),
        rl_end=_deg(0, 78, 12),
        curls=V_CURLS,
    ),
    # WRITE: left flat palm-up base; right pinched pen hand strokes closely across left palm
    _asymmetric_both_arm_spec(
        sign_id="WRITE",
        gloss="WRITE",
        aliases=["write", "note", "author", "type", "script"],
        tags=["verb", "core"],
        duration_ms=750,
        ru_mid=_deg(28, 18, -14),
        ru_end=_deg(28, 10, -14),
        rl_mid=_deg(0, 76, 12),
        rl_end=_deg(0, 68, 8),
        rh_mid=_deg(25, 0, -14),
        rh_end=_deg(35, 0, -10),
        lu_mid=_deg(24, -18, 28),
        lu_end=_deg(24, -18, 28),
        ll_mid=_deg(0, -74, -10),
        ll_end=_deg(0, -74, -10),
        lh_mid=_deg(155, 0, 0),
        lh_end=_deg(155, 0, 0),
        right_curls={"Thumb": 40, "Index": 45, "Middle": 75, "Ring": 80, "Little": 80},
        left_curls=OPEN_CURLS,
    ),
    # WORK: left S-fist base palm down; right S-fist taps down closely onto top of left wrist/fist
    _asymmetric_both_arm_spec(
        sign_id="WORK",
        gloss="WORK",
        aliases=["work", "job", "task", "project", "effort"],
        tags=["verb", "core"],
        duration_ms=700,
        ru_mid=_deg(30, 18, -2),
        ru_end=_deg(26, 20, -16),
        rl_mid=_deg(0, 76, 10),
        rl_end=_deg(0, 80, 12),
        rh_mid=_deg(-10, 0, -12),
        rh_end=_deg(-15, 0, 8),
        lu_mid=_deg(24, -18, 28),
        lu_end=_deg(24, -18, 28),
        ll_mid=_deg(0, -76, -12),
        ll_end=_deg(0, -76, -12),
        lh_mid=_deg(-15, 0, 0),
        lh_end=_deg(-15, 0, 0),
        right_curls=FIST_CURLS,
        left_curls=FIST_CURLS,
    ),
    # PLAY: Y-hands held shoulder-width apart, palms inward twisting outward
    _symmetric_both_arm_spec(
        sign_id="PLAY",
        gloss="PLAY",
        aliases=["play", "game", "fun", "enjoyment"],
        tags=["verb", "media", "core"],
        duration_ms=700,
        ru_mid=_deg(26, -10, -18),
        ru_end=_deg(30, -16, -12),
        rl_mid=_deg(0, 56, -4),
        rl_end=_deg(0, 50, 4),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(125, 0, -10),
        curls={"Thumb": 0, "Index": 72, "Middle": 75, "Ring": 78, "Little": 0},
        expressions={"mouthSmileLeft": 0.45, "mouthSmileRight": 0.45},
    ),
    # STOP: left flat B-hand base palm UP; right flat B-hand edge vertical (palm inward) chops closely onto left palm
    _asymmetric_both_arm_spec(
        sign_id="STOP",
        gloss="STOP",
        aliases=["stop", "halt", "quit", "cancel", "block"],
        tags=["verb", "core"],
        duration_ms=550,
        ru_mid=_deg(34, 18, 4),
        ru_end=_deg(28, 20, -16),
        rl_mid=_deg(0, 74, 10),
        rl_end=_deg(0, 78, 12),
        rh_mid=_deg(65, 0, -10),
        rh_end=_deg(65, 0, 6),
        lu_mid=_deg(24, -18, 28),
        lu_end=_deg(24, -18, 28),
        ll_mid=_deg(0, -76, -12),
        ll_end=_deg(0, -76, -12),
        lh_mid=_deg(165, 0, 0),
        lh_end=_deg(165, 0, 0),
        right_curls=OPEN_CURLS,
        left_curls=OPEN_CURLS,
        expressions={"browDownLeft": 0.35, "browDownRight": 0.35},
    ),
    # MORE: pinched O-hands facing each other (palms inward), tapping fingertips cleanly together
    _symmetric_both_arm_spec(
        sign_id="MORE",
        gloss="MORE",
        aliases=["more", "extra", "additional", "increase", "plus"],
        tags=["quantifier", "core"],
        duration_ms=600,
        ru_mid=_deg(26, 2, -20),
        ru_end=_deg(26, 13, -20),
        rl_mid=_deg(0, 58, 6),
        rl_end=_deg(0, 71, 10),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(65, 0, 4),
        curls=CLAW_CURLS,
    ),
    _symmetric_both_arm_spec(
        sign_id="ALL",
        gloss="ALL",
        aliases=["all", "every", "everyone", "everything", "whole", "full"],
        tags=["quantifier", "core"],
        duration_ms=750,
        ru_mid=_deg(36, -14, -12),
        ru_end=_deg(24, 10, -22),
        rl_mid=_deg(0, 44, 0),
        rl_end=_deg(0, 64, 8),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(145, 0, 0),
        curls=OPEN_CURLS,
    ),
    # HERE: flat hands palms UP, comfortably apart, gentle horizontal circling
    _symmetric_both_arm_spec(
        sign_id="HERE",
        gloss="HERE",
        aliases=["here", "local", "this place"],
        tags=["location", "core"],
        duration_ms=600,
        ru_mid=_deg(26, -2, -24),
        ru_end=_deg(26, -12, -22),
        rl_mid=_deg(0, 52, 2),
        rl_end=_deg(0, 46, 0),
        rh_mid=_deg(162, 0, 0),
        rh_end=_deg(165, 0, -6),
        curls=OPEN_CURLS,
    ),
    _right_hand_spec(
        sign_id="THERE",
        gloss="THERE",
        aliases=["there", "remote", "over there", "that place"],
        tags=["location", "core"],
        duration_ms=550,
        ru_mid=_deg(44, -22, -8),
        ru_end=_deg(48, -24, -6),
        rl_mid=_deg(0, 22, 0),
        rl_end=_deg(0, 18, 0),
        curls=POINT_CURLS,
    ),
    # PEOPLE: P/V-hands palms inward/down, comfortably apart, alternating vertical circles
    _asymmetric_both_arm_spec(
        sign_id="PEOPLE",
        gloss="PEOPLE",
        aliases=["people", "community", "users", "audience", "everyone"],
        tags=["noun", "core"],
        duration_ms=750,
        ru_mid=_deg(32, -4, -10),
        ru_end=_deg(38, -4, -22),
        rl_mid=_deg(0, 56, 4),
        rl_end=_deg(0, 48, 4),
        rh_mid=_deg(55, 0, 0),
        rh_end=_deg(55, 0, -10),
        lu_mid=_deg(38, 4, 22),
        lu_end=_deg(32, 4, 10),
        ll_mid=_deg(0, -48, -4),
        ll_end=_deg(0, -56, -4),
        lh_mid=_deg(55, 0, 10),
        lh_end=_deg(55, 0, 0),
        right_curls=V_CURLS,
        left_curls=V_CURLS,
    ),
    # WORLD: left W-hand base palm inward; right W-hand circles above and around left hand
    _asymmetric_both_arm_spec(
        sign_id="WORLD",
        gloss="WORLD",
        aliases=["world", "global", "earth", "planet", "international"],
        tags=["noun", "core"],
        duration_ms=800,
        ru_mid=_deg(34, 10, 4),
        ru_end=_deg(28, 12, -10),
        rl_mid=_deg(0, 62, 6),
        rl_end=_deg(0, 68, 8),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(65, 0, 6),
        lu_mid=_deg(26, -14, 32),
        lu_end=_deg(26, -14, 32),
        ll_mid=_deg(0, -70, -10),
        ll_end=_deg(0, -70, -10),
        lh_mid=_deg(65, 0, 0),
        lh_end=_deg(65, 0, 0),
        right_curls={"Thumb": 40, "Index": 0, "Middle": 0, "Ring": 0, "Little": 78},
        left_curls={"Thumb": 40, "Index": 0, "Middle": 0, "Ring": 0, "Little": 78},
    ),
    # COMPUTER: left forearm/fist base palm down; right C-hand circles cleanly above left wrist/forearm
    _asymmetric_both_arm_spec(
        sign_id="COMPUTER",
        gloss="COMPUTER",
        aliases=["computer", "laptop", "mac", "pc", "machine", "hardware", "gpu"],
        tags=["tech", "core"],
        duration_ms=750,
        ru_mid=_deg(30, 10, -4),
        ru_end=_deg(32, 6, 4),
        rl_mid=_deg(0, 68, 8),
        rl_end=_deg(0, 64, 8),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(65, 0, -6),
        lu_mid=_deg(24, -14, 32),
        lu_end=_deg(24, -14, 32),
        ll_mid=_deg(0, -72, -10),
        ll_end=_deg(0, -72, -10),
        lh_mid=_deg(-15, 0, 0),
        lh_end=_deg(-15, 0, 0),
        right_curls=CLAW_CURLS,
        left_curls=FIST_CURLS,
    ),
    # CODE: curved typing hands palms DOWN, shoulder-width apart, alternating lightly
    _asymmetric_both_arm_spec(
        sign_id="CODE",
        gloss="CODE",
        aliases=["code", "program", "software", "programming", "python", "javascript", "api"],
        tags=["tech", "core"],
        duration_ms=750,
        ru_mid=_deg(30, 2, -14),
        ru_end=_deg(26, 2, -22),
        rl_mid=_deg(0, 56, 6),
        rl_end=_deg(0, 62, 8),
        rh_mid=_deg(-18, 0, 0),
        rh_end=_deg(-18, 0, 6),
        lu_mid=_deg(26, -2, 22),
        lu_end=_deg(30, -2, 14),
        ll_mid=_deg(0, -62, -8),
        ll_end=_deg(0, -56, -6),
        lh_mid=_deg(-18, 0, -6),
        lh_end=_deg(-18, 0, 0),
        right_curls=CLAW_CURLS,
        left_curls=CLAW_CURLS,
    ),
    # MUSIC: left forearm/hand horizontal palm down; right flat hand waves smoothly above left forearm
    _asymmetric_both_arm_spec(
        sign_id="MUSIC",
        gloss="MUSIC",
        aliases=["music", "song", "melody", "sing", "band"],
        tags=["media", "core"],
        duration_ms=800,
        ru_mid=_deg(28, 12, -2),
        ru_end=_deg(30, 0, -2),
        rl_mid=_deg(0, 72, 10),
        rl_end=_deg(0, 58, 6),
        rh_mid=_deg(60, 0, -8),
        rh_end=_deg(60, 0, 8),
        lu_mid=_deg(22, -14, 34),
        lu_end=_deg(22, -14, 34),
        ll_mid=_deg(0, -76, -10),
        ll_end=_deg(0, -76, -10),
        lh_mid=_deg(-10, 0, 0),
        lh_end=_deg(-10, 0, 0),
        right_curls=OPEN_CURLS,
        left_curls=OPEN_CURLS,
        expressions={"mouthSmileLeft": 0.4, "mouthSmileRight": 0.4},
    ),
    # FRIEND: hooked X-index hands — left palm up-inward slightly lower, right palm down-inward closely above
    _asymmetric_both_arm_spec(
        sign_id="FRIEND",
        gloss="FRIEND",
        aliases=["friend", "buddy", "partner", "team", "colleague"],
        tags=["social", "core"],
        duration_ms=700,
        ru_mid=_deg(28, 18, -10),
        ru_end=_deg(30, 20, -16),
        rl_mid=_deg(0, 76, 10),
        rl_end=_deg(0, 80, 12),
        rh_mid=_deg(20, 0, 8),
        rh_end=_deg(15, 0, 12),
        lu_mid=_deg(24, -18, 28),
        lu_end=_deg(24, -18, 28),
        ll_mid=_deg(0, -76, -12),
        ll_end=_deg(0, -76, -12),
        lh_mid=_deg(135, 0, -8),
        lh_end=_deg(135, 0, -8),
        right_curls={"Thumb": 35, "Index": 50, "Middle": 78, "Ring": 80, "Little": 80},
        left_curls={"Thumb": 35, "Index": 50, "Middle": 78, "Ring": 80, "Little": 80},
        expressions={"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5},
    ),
    _symmetric_both_arm_spec(
        sign_id="HAPPY",
        gloss="HAPPY",
        aliases=["happy", "glad", "excited", "joy", "cheerful"],
        tags=["emotion", "core"],
        duration_ms=700,
        ru_mid=_deg(18, 12, -22),
        ru_end=_deg(28, 12, -8),
        rl_mid=_deg(0, 72, 10),
        rl_end=_deg(0, 68, 8),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(65, 0, 0),
        curls=OPEN_CURLS,
        expressions={"browInnerUp": 0.35, "mouthSmileLeft": 0.75, "mouthSmileRight": 0.75},
    ),
    _symmetric_both_arm_spec(
        sign_id="SAD",
        gloss="SAD",
        aliases=["sad", "unhappy", "disappointed", "upset"],
        tags=["emotion", "core"],
        duration_ms=750,
        ru_mid=_deg(28, 6, 16),
        ru_end=_deg(22, 6, -14),
        rl_mid=_deg(0, 74, 8),
        rl_end=_deg(0, 66, 6),
        rh_mid=_deg(65, 0, 0),
        rh_end=_deg(65, 0, 0),
        curls=OPEN_CURLS,
        expressions={"browInnerUp": 0.65, "mouthFrownLeft": 0.6, "mouthFrownRight": 0.6},
    ),
    # EASY: curved B-hands palms up-inward; right brushes upward cleanly in front of/above left fingertips
    _asymmetric_both_arm_spec(
        sign_id="EASY",
        gloss="EASY",
        aliases=["easy", "simple", "effortless", "basic", "light"],
        tags=["adjective", "core"],
        duration_ms=650,
        ru_mid=_deg(28, 6, -8),
        ru_end=_deg(36, 2, 6),
        rl_mid=_deg(0, 64, 8),
        rl_end=_deg(0, 56, 4),
        rh_mid=_deg(125, 0, 0),
        rh_end=_deg(135, 0, -10),
        lu_mid=_deg(24, -12, 30),
        lu_end=_deg(24, -12, 30),
        ll_mid=_deg(0, -68, -8),
        ll_end=_deg(0, -68, -8),
        lh_mid=_deg(135, 0, 0),
        lh_end=_deg(135, 0, 0),
        right_curls=CLAW_CURLS,
        left_curls=CLAW_CURLS,
        expressions={"mouthSmileLeft": 0.3, "mouthSmileRight": 0.3},
    ),
    # HARD: bent-V hands palms down; right strikes down closely onto top of left hand
    _asymmetric_both_arm_spec(
        sign_id="HARD",
        gloss="HARD",
        aliases=["hard", "difficult", "complex", "tough", "challenge"],
        tags=["adjective", "core"],
        duration_ms=700,
        ru_mid=_deg(32, 18, 0),
        ru_end=_deg(26, 20, -16),
        rl_mid=_deg(0, 76, 10),
        rl_end=_deg(0, 80, 12),
        rh_mid=_deg(-10, 0, -10),
        rh_end=_deg(-12, 0, 6),
        lu_mid=_deg(24, -18, 28),
        lu_end=_deg(24, -18, 28),
        ll_mid=_deg(0, -76, -12),
        ll_end=_deg(0, -76, -12),
        lh_mid=_deg(-12, 0, 0),
        lh_end=_deg(-12, 0, 0),
        right_curls={"Thumb": 35, "Index": 45, "Middle": 45, "Ring": 80, "Little": 80},
        left_curls={"Thumb": 35, "Index": 45, "Middle": 45, "Ring": 80, "Little": 80},
        expressions={"browDownLeft": 0.5, "browDownRight": 0.5},
    ),
]


def generate_asl_starter_pack(pack_dir: Path) -> PackManifest:
    """Write validated .signclip.json clips and manifest.json into pack_dir."""
    clips_dir = pack_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    entries: list[LexiconEntry] = []
    for spec in STARTER_SPECS:
        clip = _build_clip(spec)
        qc = validate_sign_clip(clip)
        if not qc.passed:
            details = "; ".join(f"{i.code}: {i.message}" for i in qc.issues)
            raise ValueError(f"Generated clip {spec.sign_id} failed QC: {details}")

        rel_clip_path = f"clips/{spec.sign_id}.signclip.json"
        out_path = pack_dir / rel_clip_path
        out_path.write_text(
            json.dumps(clip.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )

        entries.append(
            LexiconEntry(
                sign_id=spec.sign_id,
                gloss=spec.gloss,
                aliases=spec.aliases,
                tags=spec.tags,
                duration_ms=spec.duration_ms,
                clip_path=rel_clip_path,
            )
        )

    manifest = PackManifest(
        version="1.0",
        pack_id="asl-starter",
        language="ASL",
        display_name="ASL Starter Pack (Original Open-Licensed Demo)",
        license="CC-BY-4.0",
        has_fingerspelling=True,
        signs=entries,
    )
    (pack_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[4]
    target = repo_root / "packs" / "asl-starter"
    manifest = generate_asl_starter_pack(target)
    print(f"Generated {len(manifest.signs)} validated ASL starter clips in {target}")
