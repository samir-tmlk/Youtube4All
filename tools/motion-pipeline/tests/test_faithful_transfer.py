"""The avatar's hand must reach the pose the signer reached, without the tracker's shake."""

from __future__ import annotations

import itertools
import math

import pytest

from motion_pipeline.biomechanical_qc import DEFAULT_MAX_ANGULAR_VELOCITY_RAD_S
from motion_pipeline.retarget_vrm import (
    HAND_FINGER_CHAINS,
    _quat_rotate_vec,
    _solve_hand_fingers,
    _steady,
    quat_mul,
)
from motion_pipeline.smoothing import (
    fit_quaternion_track,
    fit_vec3_sequence,
    smooth_quaternion_track,
)

Vec3 = tuple[float, float, float]
FRAME_MS = 33


def _bend(angle: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))


def _bend_of(q: tuple[float, float, float, float]) -> float:
    return 2.0 * math.atan2(q[2], q[3])


def _hand(side: str, bends: tuple[float, float, float], splay: float) -> list[Vec3]:
    """A flat hand in the avatar's rest pose with every finger bent and spread by known angles."""
    x = -1.0 if side == "right" else 1.0
    points: list[Vec3] = [(0.0, 0.0, 0.0)] * 21
    points[1:5] = [(x * 0.02 * i, 0.0, 0.03 + 0.01 * i) for i in range(1, 5)]
    for row, finger in enumerate(("Index", "Middle", "Ring", "Little")):
        turn = splay if finger == "Index" else 0.0
        point = (x * 0.09, 0.0, 0.025 - 0.017 * row if finger != "Middle" else 0.0)
        chain = HAND_FINGER_CHAINS[finger]
        points[chain[0]] = point
        total = 0.0
        for joint, bend, length in zip(chain[1:], bends, (0.045, 0.028, 0.022), strict=True):
            total += bend
            flat = math.cos(total) * length
            point = (
                point[0] + x * flat * math.cos(turn),
                point[1] - math.sin(total) * length,
                point[2] + flat * math.sin(turn),
            )
            points[joint] = point
    return points


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("bends", [(0.0, 0.0, 0.0), (0.3, 0.9, 0.5), (1.2, 1.6, 1.0)])
@pytest.mark.parametrize("splay", [0.0, 0.3])
def test_every_finger_bone_points_where_the_signers_does(
    side: str, bends: tuple[float, float, float], splay: float
) -> None:
    points = _hand(side, bends, splay)
    quats = _solve_hand_fingers(points, side)
    rest = (-1.0, 0.0, 0.0) if side == "right" else (1.0, 0.0, 0.0)
    for finger in ("Index", "Middle", "Ring", "Little"):
        chain = HAND_FINGER_CHAINS[finger]
        world = (0.0, 0.0, 0.0, 1.0)
        for a, b, suffix in zip(
            chain, chain[1:], ("Proximal", "Intermediate", "Distal"), strict=False
        ):
            world = quat_mul(world, quats[f"{side}{finger}{suffix}"])
            got = _quat_rotate_vec(world, rest)
            bone = tuple(q - p for p, q in zip(points[a], points[b], strict=True))
            length = math.sqrt(sum(c * c for c in bone))
            cosine = sum(g * c / length for g, c in zip(got, bone, strict=True))
            # The spread of a bent finger is carried by the knuckle, so a small twist remains.
            assert cosine > math.cos(math.radians(12.0)), (finger, suffix, cosine)


def test_outer_joints_never_bend_backwards() -> None:
    points = _hand("right", (0.0, -0.8, -0.8), 0.0)
    quats = _solve_hand_fingers(points, "right")
    for finger in ("Index", "Middle", "Ring", "Little"):
        for suffix in ("Intermediate", "Distal"):
            assert _bend_of(quats[f"right{finger}{suffix}"]) >= -0.151


def test_a_quick_bend_keeps_its_full_extent() -> None:
    times = [i * FRAME_MS for i in range(31)]
    # Open, closed and open again in about a third of a second.
    truth = [1.5 * math.exp(-0.5 * ((i - 15) / 2.5) ** 2) for i in range(31)]
    track = [_bend(a) for a in truth]
    fitted = max(_bend_of(q) for q in fit_quaternion_track(track, times))
    filtered = max(_bend_of(q) for q in smooth_quaternion_track(track, times, min_cutoff=2.3))
    assert fitted > 0.85 * 1.5
    assert fitted > filtered + 0.1 * 1.5


def test_shake_and_single_frame_flips_are_removed() -> None:
    times = [i * FRAME_MS for i in range(40)]
    shake = [0.02 if i % 2 else -0.02 for i in range(40)]
    points = [(0.01 * i, s, 0.0) for i, s in enumerate(shake)]
    points[20] = (0.2, 1.0, 0.0)
    fitted = fit_vec3_sequence(points, times)
    assert max(abs(p[1]) for p in fitted[3:-3]) < 0.02
    assert fitted[30][0] == pytest.approx(0.30, abs=0.01)


def test_short_tracks_and_wrong_lengths() -> None:
    assert fit_vec3_sequence([(1.0, 2.0, 3.0)], [0]) == [(1.0, 2.0, 3.0)]
    with pytest.raises(ValueError, match="equal length"):
        fit_vec3_sequence([(1.0, 2.0, 3.0)], [0, 33])
    with pytest.raises(ValueError, match="equal length"):
        fit_quaternion_track([(0.0, 0.0, 0.0, 1.0)], [])


def test_a_long_tracking_flip_stays_below_the_speed_limit() -> None:
    times = [i * FRAME_MS for i in range(30)]
    track = [_bend(2.6 if 10 <= i < 20 else 0.0) for i in range(30)]
    steady = _steady(track, times, 60.0)
    speeds = [
        abs(_bend_of(b) - _bend_of(a)) * 1000 / FRAME_MS
        for a, b in itertools.pairwise(steady)
    ]
    assert max(speeds) < DEFAULT_MAX_ANGULAR_VELOCITY_RAD_S
