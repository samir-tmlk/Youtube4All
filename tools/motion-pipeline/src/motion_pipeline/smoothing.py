"""Signal smoothing utilities for motion capture landmark & quaternion tracks.

Implements:
- One-Euro Filter (Casiez et al., CHI 2012) for adaptive low-latency jitter removal
  without lagging fast signing motions.
- Quaternion hemisphere continuity enforcement so SLERP always takes the shortest arc.
"""

from __future__ import annotations

import math

Quat = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]


def _smoothing_factor(dt_s: float, cutoff_hz: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
    return 1.0 / (1.0 + tau / max(dt_s, 1e-6))


def _exp_smooth(alpha: float, value: float, prev: float) -> float:
    return alpha * value + (1.0 - alpha) * prev


class OneEuroFilter1D:
    """Adaptive low-pass filter balancing jitter suppression and fast-motion responsiveness."""

    def __init__(
        self,
        *,
        min_cutoff: float = 1.5,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def filter(self, value: float, timestamp_s: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._t_prev = timestamp_s
            return value

        dt = max(timestamp_s - self._t_prev, 1e-4)
        dx = (value - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self._d_cutoff)
        dx_hat = _exp_smooth(a_d, dx, self._dx_prev)

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = _exp_smooth(a, value, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp_s
        return x_hat


def smooth_vec3_sequence(
    points: list[Vec3],
    timestamps_ms: list[int],
    *,
    min_cutoff: float = 1.5,
    beta: float = 0.04,
) -> list[Vec3]:
    """Smooth a 3D trajectory with independent per-axis One-Euro filters."""
    if len(points) != len(timestamps_ms):
        raise ValueError("points and timestamps_ms must have equal length")
    if len(points) <= 1:
        return list(points)

    fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
    fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
    fz = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)

    result: list[Vec3] = []
    for (x, y, z), t_ms in zip(points, timestamps_ms, strict=True):
        t_s = t_ms / 1000.0
        result.append((fx.filter(x, t_s), fy.filter(y, t_s), fz.filter(z, t_s)))
    return result


def enforce_quaternion_continuity(quats: list[Quat]) -> list[Quat]:
    """Ensure consecutive unit quaternions stay in the same hemisphere (dot >= 0).

    Prevents Three.js SLERP from spinning 360 degrees across sign flips.
    """
    if not quats:
        return []
    out: list[Quat] = [quats[0]]
    for q in quats[1:]:
        prev = out[-1]
        dot = prev[0] * q[0] + prev[1] * q[1] + prev[2] * q[2] + prev[3] * q[3]
        if dot < 0.0:
            out.append((-q[0], -q[1], -q[2], -q[3]))
        else:
            out.append(q)
    return out


def smooth_quaternion_track(
    quats: list[Quat],
    timestamps_ms: list[int],
    *,
    min_cutoff: float = 2.0,
    beta: float = 0.06,
) -> list[Quat]:
    """Smooth a quaternion sequence via hemisphere-aligned One-Euro filtering + renormalization."""
    if len(quats) != len(timestamps_ms):
        raise ValueError("quats and timestamps_ms must have equal length")
    if len(quats) <= 1:
        return list(quats)

    aligned = enforce_quaternion_continuity(quats)
    filters = [OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta) for _ in range(4)]

    smoothed: list[Quat] = []
    for q, t_ms in zip(aligned, timestamps_ms, strict=True):
        t_s = t_ms / 1000.0
        vals = [filters[i].filter(q[i], t_s) for i in range(4)]
        norm = math.sqrt(sum(v * v for v in vals))
        if norm < 1e-8:
            smoothed.append((0.0, 0.0, 0.0, 1.0))
        else:
            smoothed.append(
                (
                    round(vals[0] / norm, 6),
                    round(vals[1] / norm, 6),
                    round(vals[2] / norm, 6),
                    round(vals[3] / norm, 6),
                )
            )
    return enforce_quaternion_continuity(smoothed)
