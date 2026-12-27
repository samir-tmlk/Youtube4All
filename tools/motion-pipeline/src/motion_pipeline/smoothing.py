"""Signal smoothing utilities for motion capture landmark & quaternion tracks.

Implements:
- One-Euro Filter (Casiez et al., CHI 2012) for adaptive low-latency jitter removal
  without lagging fast signing motions.
- Robust local quadratic fitting, which removes landmark shake without flattening the peaks
  of a handshape or palm turn the way a low-pass filter does.
- Quaternion hemisphere continuity enforcement so SLERP always takes the shortest arc.
"""

from __future__ import annotations

import math

import numpy as np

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


def _smooth_vec3_one_pass(
    points: list[Vec3],
    timestamps_ms: list[int],
    *,
    min_cutoff: float,
    beta: float,
) -> list[Vec3]:
    fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
    fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
    fz = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
    return [
        (fx.filter(x, t_ms / 1000.0), fy.filter(y, t_ms / 1000.0), fz.filter(z, t_ms / 1000.0))
        for (x, y, z), t_ms in zip(points, timestamps_ms, strict=True)
    ]


def smooth_vec3_sequence(
    points: list[Vec3],
    timestamps_ms: list[int],
    *,
    min_cutoff: float = 1.5,
    beta: float = 0.04,
    zero_phase: bool = True,
) -> list[Vec3]:
    """Smooth a 3D trajectory with One-Euro filtering (zero-phase forward+backward by default)."""
    if len(points) != len(timestamps_ms):
        raise ValueError("points and timestamps_ms must have equal length")
    if len(points) <= 1:
        return list(points)

    fwd = _smooth_vec3_one_pass(points, timestamps_ms, min_cutoff=min_cutoff, beta=beta)
    if not zero_phase or len(points) <= 2:
        return fwd

    t_end = timestamps_ms[-1]
    rev_ts = [t_end - t for t in reversed(timestamps_ms)]
    bwd = list(
        reversed(
            _smooth_vec3_one_pass(
                list(reversed(points)),
                rev_ts,
                min_cutoff=min_cutoff,
                beta=beta,
            )
        )
    )
    return [
        (
            0.5 * (f[0] + b[0]),
            0.5 * (f[1] + b[1]),
            0.5 * (f[2] + b[2]),
        )
        for f, b in zip(fwd, bwd, strict=True)
    ]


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


def _smooth_quat_one_pass(
    aligned: list[Quat],
    timestamps_ms: list[int],
    *,
    min_cutoff: float,
    beta: float,
) -> list[Quat]:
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


def smooth_quaternion_track(
    quats: list[Quat],
    timestamps_ms: list[int],
    *,
    min_cutoff: float = 2.0,
    beta: float = 0.06,
    zero_phase: bool = True,
) -> list[Quat]:
    """Smooth a quaternion track via hemisphere-aligned zero-phase One-Euro filtering."""
    if len(quats) != len(timestamps_ms):
        raise ValueError("quats and timestamps_ms must have equal length")
    if len(quats) <= 1:
        return list(quats)

    aligned = enforce_quaternion_continuity(quats)
    fwd = _smooth_quat_one_pass(aligned, timestamps_ms, min_cutoff=min_cutoff, beta=beta)
    if not zero_phase or len(quats) <= 2:
        return fwd

    t_end = timestamps_ms[-1]
    rev_ts = [t_end - t for t in reversed(timestamps_ms)]
    rev_aligned = enforce_quaternion_continuity(list(reversed(aligned)))
    bwd = list(
        reversed(_smooth_quat_one_pass(rev_aligned, rev_ts, min_cutoff=min_cutoff, beta=beta))
    )
    blended = [_slerp_quat(f, b, 0.5) for f, b in zip(fwd, bwd, strict=True)]
    return enforce_quaternion_continuity(blended)


def _slerp_quat(q0: Quat, q1: Quat, t: float) -> Quat:
    """Spherical linear interpolation between two unit quaternions along the shortest arc."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
    if dot < 0.0:
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        rx = x0 + t * (x1 - x0)
        ry = y0 + t * (y1 - y0)
        rz = z0 + t * (z1 - z0)
        rw = w0 + t * (w1 - w0)
    else:
        theta_0 = math.acos(dot)
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * t
        s0 = math.sin(theta_0 - theta) / sin_theta_0
        s1 = math.sin(theta) / sin_theta_0
        rx = s0 * x0 + s1 * x1
        ry = s0 * y0 + s1 * y1
        rz = s0 * z0 + s1 * z1
        rw = s0 * w0 + s1 * w1

    norm = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
    if norm < 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (
        round(rx / norm, 6),
        round(ry / norm, 6),
        round(rz / norm, 6),
        round(rw / norm, 6),
    )


def clamp_quaternion_track_velocity(
    quats: list[Quat],
    timestamps_ms: list[int],
    *,
    max_rad_per_sec: float = 14.0,
) -> list[Quat]:
    """Rate-limit frame-to-frame quaternion angular speed along exact SLERP geodesics.

    Suppresses single-frame MediaPipe wrist-normal flips while preserving overall pose trajectory.
    """
    if len(quats) != len(timestamps_ms):
        raise ValueError("quats and timestamps_ms must have equal length")
    if len(quats) <= 1:
        return list(quats)

    aligned = enforce_quaternion_continuity(quats)
    out: list[Quat] = [aligned[0]]

    for i in range(1, len(aligned)):
        prev = out[-1]
        target = aligned[i]
        dt_s = max((timestamps_ms[i] - timestamps_ms[i - 1]) / 1000.0, 1e-3)
        dot = abs(prev[0] * target[0] + prev[1] * target[1] + prev[2] * target[2] + prev[3] * target[3])
        angle = 2.0 * math.acos(max(-1.0, min(1.0, dot)))
        max_step = max_rad_per_sec * dt_s
        if angle > max_step and angle > 1e-6:
            out.append(_slerp_quat(prev, target, max_step / angle))
        else:
            out.append(target)

    return enforce_quaternion_continuity(out)


def _fit_local_quadratic(
    values: np.ndarray,
    timestamps_ms: list[int],
    *,
    window_ms: float,
    robust_passes: int = 1,
) -> np.ndarray:
    """Fit a Gaussian-weighted quadratic in time around every sample and return its centre value.

    A quadratic follows the top of a fast movement, so extended or closed fingers reach the pose
    the signer reached. Samples far from the fit (single-frame tracking flips) lose their weight
    in the second pass. More passes would also start to reject the tips of quick movements.
    """
    n = len(timestamps_ms)
    if n < 4:
        return values
    t = np.asarray(timestamps_ms, dtype=np.float64)
    u = (t[None, :] - t[:, None]) / window_ms
    basis = np.stack([np.ones_like(u), u, u * u], axis=-1)  # (n, n, 3)
    near = np.exp(-0.5 * u * u)
    trust = np.ones(n)
    # A light ridge keeps the slope and curvature finite next to gaps and at both ends.
    ridge = np.diag([1e-6, 1e-3, 3e-2])
    fitted = values
    for _ in range(robust_passes + 1):
        weighted = basis * (near * trust[None, :])[:, :, None]
        gram = np.einsum("nti,ntj->nij", weighted, basis) + ridge
        rhs = np.einsum("nti,tc->nic", weighted, values)
        fitted = np.linalg.solve(gram, rhs)[:, 0, :]
        error = np.linalg.norm(values - fitted, axis=1)
        scale = max(3.0 * 1.48 * float(np.median(error)), 1e-3)
        trust = 1.0 / (1.0 + (error / scale) ** 4)
    return fitted


def fit_vec3_sequence(
    points: list[Vec3],
    timestamps_ms: list[int],
    *,
    window_ms: float = 60.0,
) -> list[Vec3]:
    """Remove shake from a 3D trajectory while keeping the extent of fast movements."""
    if len(points) != len(timestamps_ms):
        raise ValueError("points and timestamps_ms must have equal length")
    if len(points) < 4:
        return list(points)
    fitted = _fit_local_quadratic(
        np.asarray(points, dtype=np.float64), timestamps_ms, window_ms=window_ms
    )
    return [(float(x), float(y), float(z)) for x, y, z in fitted]


def fit_quaternion_track(
    quats: list[Quat],
    timestamps_ms: list[int],
    *,
    window_ms: float = 60.0,
) -> list[Quat]:
    """Remove shake from a quaternion track while keeping the extent of fast rotations."""
    if len(quats) != len(timestamps_ms):
        raise ValueError("quats and timestamps_ms must have equal length")
    aligned = enforce_quaternion_continuity(quats)
    if len(aligned) < 4:
        return aligned
    fitted = _fit_local_quadratic(
        np.asarray(aligned, dtype=np.float64), timestamps_ms, window_ms=window_ms
    )
    out: list[Quat] = []
    for raw, q in zip(aligned, fitted, strict=True):
        norm = float(np.linalg.norm(q))
        if norm < 1e-8:
            out.append(raw)
        else:
            x, y, z, w = (round(float(c) / norm, 6) for c in q)
            out.append((x, y, z, w))
    return enforce_quaternion_continuity(out)
