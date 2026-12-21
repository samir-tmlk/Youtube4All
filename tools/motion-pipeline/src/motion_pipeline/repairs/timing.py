"""Too fast preparation or return (QC HIGH_ANGULAR_VELOCITY outside the stroke).

The lexical stroke is left alone. When a joint turns faster than the limit before the stroke
starts or after it ends, that part of the clip is slowed down uniformly until its fastest joint
is at `velocity_target_ratio` of the limit; the keys after it move later.
"""

from __future__ import annotations

from itertools import pairwise

from sign_dsl import SignClip

from .config import RepairConfig
from .quat import angle_between

MAX_DURATION_MS = 10_000


def transition_peaks(clip: SignClip) -> dict[str, float]:
    """Fastest joint (rad/s) between consecutive keys that start before the stroke or end after it."""
    s0 = clip.stroke.start_ms if clip.stroke else 0
    s1 = clip.stroke.end_ms if clip.stroke else clip.duration_ms
    peaks = {"preparation": 0.0, "return": 0.0}
    for track in clip.bone_tracks.values():
        for a, b in pairwise(track):
            dt = b.t_ms - a.t_ms
            if dt <= 0:
                continue
            speed = angle_between(a.q, b.q) * 1000 / dt
            if a.t_ms < s0:
                peaks["preparation"] = max(peaks["preparation"], speed)
            if b.t_ms > s1:
                peaks["return"] = max(peaks["return"], speed)
    return peaks


def _retime(clip: SignClip, prep: float, ret: float) -> SignClip:
    s0 = clip.stroke.start_ms if clip.stroke else 0
    s1 = clip.stroke.end_ms if clip.stroke else clip.duration_ms
    new_s0 = round(s0 * prep)
    new_s1 = new_s0 + (s1 - s0)

    def at(t: int) -> int:
        if t <= s0:
            return round(t * prep)
        if t <= s1:
            return new_s0 + (t - s0)
        return new_s1 + round((t - s1) * ret)

    data = clip.model_dump(mode="json", exclude_none=True)
    for tracks in (data["bone_tracks"], data.get("expression_tracks", {})):
        for track in tracks.values():
            for key in track:
                key["t_ms"] = at(key["t_ms"])
    data["duration_ms"] = at(clip.duration_ms)
    if clip.stroke:
        data["stroke"] = {"start_ms": new_s0, "end_ms": new_s1}
    return SignClip.model_validate(data)


def ease_fast_transitions(
    clip: SignClip, cfg: RepairConfig
) -> tuple[SignClip, dict[str, object] | None]:
    """Slow down a too fast preparation or return. Returns the clip and the stretch factors (None: not needed)."""
    if clip.stroke is None:
        return clip, None
    peaks = transition_peaks(clip)
    limit = cfg.max_angular_velocity_rad_s
    if max(peaks.values()) <= limit:
        return clip, None
    target = limit * cfg.velocity_target_ratio
    prep = max(1.0, peaks["preparation"] / target) if peaks["preparation"] > limit else 1.0
    ret = max(1.0, peaks["return"] / target) if peaks["return"] > limit else 1.0
    out = _retime(clip, prep, ret)
    # Keys straddling the stroke edge only stretch in part: stretch more until both sides pass.
    for _ in range(5):
        now = transition_peaks(out)
        if max(now.values()) <= limit:
            break
        if now["preparation"] > limit:
            prep *= now["preparation"] / target
        if now["return"] > limit:
            ret *= now["return"] / target
        out = _retime(clip, prep, ret)
    if out.duration_ms > MAX_DURATION_MS:
        return clip, {"applied": False, "reason": "too long", "peaks_rad_s": peaks}
    return out, {
        "applied": True,
        "preparation_factor": round(prep, 4),
        "return_factor": round(ret, 4),
        "peaks_rad_s": {k: round(v, 3) for k, v in peaks.items()},
    }
