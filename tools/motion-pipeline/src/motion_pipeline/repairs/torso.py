"""Torso clearance: a palm inside the canonical torso box (QC TORSO_COLLISION_RISK).

The upper arm of that side gets one small rotation, at full weight between the first and last
flagged times and fading out over `torso_falloff_ms` around them, so the rest of the sign is left
as recorded. The smallest angle from a fixed list, tried over a fixed list of axes, that clears the
side (also on the arms resampled as they play) without adding any other QC issue is kept.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from sign_dsl import SignClip

from ..biomechanical_qc import QcReport, _check_arm_torso_collisions, validate_sign_clip
from .config import RepairConfig
from .quat import from_axis_angle, multiply, normalize, sample_track, smoothstep

_TIME_RE = re.compile(r"t=(\d+)ms")
ARM_BONES = ("UpperArm", "LowerArm", "Hand")


def dense_arms(clip: SignClip, step_ms: int) -> SignClip:
    """The arm tracks resampled every `step_ms`, as the player interpolates them between keys."""
    data = clip.model_dump(mode="json", exclude_none=True)
    grid = list(range(0, clip.duration_ms + 1, step_ms))
    for name, track in clip.bone_tracks.items():
        if not name.endswith(ARM_BONES) or not track:
            continue
        times = [k.t_ms for k in track]
        quats = [tuple(k.q) for k in track]
        data["bone_tracks"][name] = [
            {"t_ms": t, "q": list(sample_track(times, quats, t))} for t in grid
        ]
    return SignClip.model_validate(data)


def torso_collision_times(clip: SignClip, cfg: RepairConfig) -> dict[str, list[int]]:
    """Flagged times per side, on the keys and on the resampled arms."""
    found: dict[str, set[int]] = {}
    for version in (clip, dense_arms(clip, cfg.dense_step_ms)):
        report = QcReport(clip.sign_id)
        _check_arm_torso_collisions(version, report)
        for issue in report.issues:
            if issue.code != "TORSO_COLLISION_RISK" or not issue.bone_or_track:
                continue
            side = "right" if issue.bone_or_track.startswith("right") else "left"
            match = _TIME_RE.search(issue.message)
            if match:
                found.setdefault(side, set()).add(int(match.group(1)))
    return {side: sorted(times) for side, times in sorted(found.items())}


def rotate_upper_arm(
    clip: SignClip,
    side: str,
    axis: tuple[float, float, float],
    deg: float,
    window: tuple[int, int],
    falloff_ms: int,
) -> SignClip:
    data = clip.model_dump(mode="json", exclude_none=True)
    for key in data["bone_tracks"].get(f"{side}UpperArm", []):
        t = key["t_ms"]
        outside = window[0] - t if t < window[0] else t - window[1] if t > window[1] else 0
        w = 1.0 if outside == 0 else smoothstep(1 - outside / falloff_ms)
        if w > 0:
            key["q"] = list(
                normalize(multiply(from_axis_angle(axis, math.radians(deg) * w), key["q"]))
            )
    return SignClip.model_validate(data)


def _issue_codes(clip: SignClip) -> Counter[str]:
    return Counter(
        i.code for i in validate_sign_clip(clip).issues if i.code != "TORSO_COLLISION_RISK"
    )


def clear_torso(clip: SignClip, cfg: RepairConfig) -> tuple[SignClip, dict[str, object] | None]:
    """Clear each flagged side. Returns the clip and a record of the rotations (None when nothing was flagged)."""
    flagged = torso_collision_times(clip, cfg)
    if not flagged:
        return clip, None
    before = _issue_codes(clip)
    record: dict[str, object] = {}
    for side, times in flagged.items():
        window = (times[0], times[-1])
        chosen = None
        for deg in cfg.torso_angles_deg:
            for axis in cfg.torso_axes:
                candidate = rotate_upper_arm(clip, side, axis, deg, window, cfg.torso_falloff_ms)
                if side in torso_collision_times(candidate, cfg):
                    continue
                if _issue_codes(candidate) - before:
                    continue
                chosen = (candidate, axis, deg)
                break
            if chosen:
                break
        if chosen is None:
            record[side] = {"cleared": False, "window_ms": list(window)}
            continue
        clip, axis, deg = chosen
        record[side] = {"cleared": True, "axis": list(axis), "deg": deg, "window_ms": list(window)}
    return clip, record
