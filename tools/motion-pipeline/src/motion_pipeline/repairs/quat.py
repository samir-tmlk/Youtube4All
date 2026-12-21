"""Quaternion helpers for clip repairs ((x, y, z, w), as in SignClip)."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence

Quat = tuple[float, float, float, float]
IDENTITY: Quat = (0.0, 0.0, 0.0, 1.0)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def normalize(q: Sequence[float]) -> Quat:
    n = math.sqrt(dot(q, q)) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def multiply(a: Sequence[float], b: Sequence[float]) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def from_axis_angle(axis: Sequence[float], angle_rad: float) -> Quat:
    n = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2) or 1.0
    s = math.sin(angle_rad / 2) / n
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle_rad / 2))


def angle_between(a: Sequence[float], b: Sequence[float]) -> float:
    return 2 * math.acos(min(1.0, abs(dot(normalize(a), normalize(b)))))


def slerp(a: Sequence[float], b: Sequence[float], t: float) -> Quat:
    """Shortest-arc interpolation; `t` outside 0..1 extrapolates along the same arc."""
    a = normalize(a)
    b = normalize(b)
    d = dot(a, b)
    if d < 0:
        b = (-b[0], -b[1], -b[2], -b[3])
        d = -d
    if d > 0.9995:
        return normalize(tuple(x + t * (y - x) for x, y in zip(a, b, strict=True)))
    theta = math.acos(d)
    s = math.sin(theta)
    wa = math.sin((1 - t) * theta) / s
    wb = math.sin(t * theta) / s
    return normalize(tuple(wa * x + wb * y for x, y in zip(a, b, strict=True)))


def smoothstep(x: float) -> float:
    c = min(1.0, max(0.0, x))
    return c * c * (3 - 2 * c)


def sample_track(times: Sequence[int], quats: Sequence[Quat], t_ms: float) -> Quat:
    """Shortest-arc interpolation between the keys around `t_ms`, held past either end."""
    i = bisect_left(times, t_ms)
    if i < len(times) and times[i] == t_ms:
        return quats[i]
    if i == 0:
        return quats[0]
    if i == len(times):
        return quats[-1]
    lo, hi = times[i - 1], times[i]
    return slerp(quats[i - 1], quats[i], (t_ms - lo) / (hi - lo))


def align_hemispheres(quats: list[Quat]) -> list[Quat]:
    """Flip signs so consecutive keys lie in the same hemisphere (same rotations, no long-way blends)."""
    out: list[Quat] = []
    for q in quats:
        if out and dot(out[-1], q) < 0:
            q = (-q[0], -q[1], -q[2], -q[3])
        out.append(q)
    return out
