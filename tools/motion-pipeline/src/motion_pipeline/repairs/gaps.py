"""Reconstruction of hand-tracking gaps inside the stroke.

When MediaPipe loses a hand, the retargeted clip has no hand or finger keys for a while and the
avatar's hand freezes or snaps. The measured keys are kept as they are; each gap gets keys at the
times the upper arm was measured (or at the clip's frame rate where it was not):
- inside the clip, a shortest-arc blend between the keys on either side, shaped like a cubic
  Hermite curve whose end speeds follow the neighbouring measured keys (capped);
- at an edge with no observation on one side, an ease from or to the rest pose (identity).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from sign_dsl import SignClip

from .config import RepairConfig
from .quat import IDENTITY, Quat, align_hemispheres, angle_between, sample_track, slerp, smoothstep

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")


@dataclass(frozen=True)
class Gap:
    side: str
    lo: int | None
    """Last observed key before the gap; None when the hand is never seen before it."""
    hi: int | None
    """First observed key after the gap; None when the hand is never seen after it."""

    def to_dict(self) -> dict[str, object]:
        return {"side": self.side, "lo_ms": self.lo, "hi_ms": self.hi}


def active_sides(clip: SignClip) -> list[str]:
    """The sides whose gaps count, chosen as in `measure_max_hand_gap_ms`."""
    if clip.anchor_hand == "right" and "rightUpperArm" in clip.bone_tracks:
        return ["right"]
    if clip.anchor_hand == "left" and "leftUpperArm" in clip.bone_tracks:
        return ["left"]
    return [
        s
        for s in ("right", "left")
        if f"{s}UpperArm" in clip.bone_tracks and f"{s}Hand" in clip.bone_tracks
    ]


def hand_track_names(clip: SignClip, side: str) -> list[str]:
    """The wrist and finger tracks of one side, in a fixed order."""
    names = [f"{side}Hand"] if f"{side}Hand" in clip.bone_tracks else []
    names += sorted(
        n for n in clip.bone_tracks if n.startswith(side) and any(f in n for f in FINGERS)
    )
    return names


def _reference_times(clip: SignClip, side: str) -> list[int]:
    track = (
        clip.bone_tracks.get(f"{side}Hand") or clip.bone_tracks.get(f"{side}IndexProximal") or []
    )
    return sorted(k.t_ms for k in track)


def find_hand_gaps(clip: SignClip, side: str, min_gap_ms: int) -> list[Gap]:
    """Gaps of at least `min_gap_ms` in one hand's keys within the stroke, measured like the QC gap metric."""
    s0 = clip.stroke.start_ms if clip.stroke else 0
    s1 = clip.stroke.end_ms if clip.stroke else clip.duration_ms
    times = _reference_times(clip, side)
    before = [t for t in times if t < s0]
    after = [t for t in times if t > s1]
    inside = [t for t in times if s0 <= t <= s1]
    if not inside:
        return [Gap(side, before[-1] if before else None, after[0] if after else None)]
    gaps: list[Gap] = []
    if inside[0] - s0 >= min_gap_ms:
        gaps.append(Gap(side, before[-1] if before else None, inside[0]))
    gaps += [Gap(side, a, b) for a, b in pairwise(inside) if b - a >= min_gap_ms]
    if s1 - inside[-1] >= min_gap_ms:
        gaps.append(Gap(side, inside[-1], after[0] if after else None))
    return gaps


def _fill_times(clip: SignClip, side: str, lo: int | None, hi: int | None) -> list[int]:
    start = -1 if lo is None else lo
    end = clip.duration_ms + 1 if hi is None else hi
    arm = sorted(
        k.t_ms for k in clip.bone_tracks.get(f"{side}UpperArm", []) if start < k.t_ms < end
    )
    step = max(1, round(1000 / clip.fps))
    grid = list(range(max(0, start + 1), min(clip.duration_ms, end - 1) + 1, step))
    # Where the arm was not measured either, the frame rate fills in.
    times = set(arm)
    for t in grid:
        if not any(abs(t - a) < step for a in arm):
            times.add(t)
    return sorted(times)


def hermite_shape(x: float, m: float, n: float) -> float:
    """0 at x=0 and 1 at x=1, leaving with relative speed m and arriving with relative speed n."""
    return x * x * (3 - 2 * x) + m * x * (1 - x) ** 2 - n * x * x * (1 - x)


def _end_speed(times: list[int], quats: list[Quat], at: int, toward: int) -> float:
    """Angular speed (rad/ms) of the measured keys just outside the gap, on the side of `at`."""
    if toward < at:  # the key after the gap: look at the next key
        later = [i for i, t in enumerate(times) if t > at]
        if not later:
            return 0.0
        j = later[0]
        return angle_between(sample_track(times, quats, at), quats[j]) / (times[j] - at)
    earlier = [i for i, t in enumerate(times) if t < at]
    if not earlier:
        return 0.0
    j = earlier[-1]
    return angle_between(quats[j], sample_track(times, quats, at)) / (at - times[j])


def _fill_track(
    times: list[int],
    quats: list[Quat],
    gap: Gap,
    fill: list[int],
    cfg: RepairConfig,
    duration_ms: int,
) -> dict[int, Quat]:
    added: dict[int, Quat] = {}
    if gap.lo is None and gap.hi is not None:
        target = sample_track(times, quats, gap.hi)
        ease = max(1, min(gap.hi, cfg.edge_ease_ms))
        for t in fill:
            added[t] = slerp(IDENTITY, target, smoothstep(1 - (gap.hi - t) / ease))
    elif gap.hi is None and gap.lo is not None:
        source = sample_track(times, quats, gap.lo)
        ease = max(1, min(duration_ms - gap.lo, cfg.edge_ease_ms))
        for t in fill:
            added[t] = slerp(IDENTITY, source, smoothstep(1 - (t - gap.lo) / ease))
    elif gap.lo is not None and gap.hi is not None:
        a = sample_track(times, quats, gap.lo)
        b = sample_track(times, quats, gap.hi)
        span = gap.hi - gap.lo
        arc = angle_between(a, b)
        m = n = 0.0
        if arc > 1e-6:
            m = min(cfg.max_tangent, _end_speed(times, quats, gap.lo, gap.hi) * span / arc)
            n = min(cfg.max_tangent, _end_speed(times, quats, gap.hi, gap.lo) * span / arc)
        for t in fill:
            added[t] = slerp(a, b, hermite_shape((t - gap.lo) / span, m, n))
    return added


def reconstruct_gaps(clip: SignClip, cfg: RepairConfig) -> tuple[SignClip, list[Gap]]:
    """Fill every gap of at least `cfg.gap_warning_ms` on the active sides. Returns the clip and the gaps filled."""
    if clip.source == "procedural":
        return clip, []
    data = clip.model_dump(mode="json", exclude_none=True)
    filled: list[Gap] = []
    for side in active_sides(clip):
        for gap in find_hand_gaps(clip, side, cfg.gap_warning_ms):
            if gap.lo is None and gap.hi is None:
                continue  # never seen: nothing to reconstruct from
            fill = _fill_times(clip, side, gap.lo, gap.hi)
            if not fill:
                continue
            for name in hand_track_names(clip, side):
                track = data["bone_tracks"][name]
                times = [k["t_ms"] for k in track]
                quats = [tuple(k["q"]) for k in track]
                added = _fill_track(times, quats, gap, fill, cfg, clip.duration_ms)
                have = set(times)
                track += [{"t_ms": t, "q": list(q)} for t, q in added.items() if t not in have]
                track.sort(key=lambda k: k["t_ms"])
            filled.append(gap)
    if not filled:
        return clip, []
    for side in active_sides(clip):
        for name in hand_track_names(clip, side):
            track = sorted(data["bone_tracks"][name], key=lambda k: k["t_ms"])
            aligned = align_hemispheres([tuple(k["q"]) for k in track])
            data["bone_tracks"][name] = [
                {"t_ms": k["t_ms"], "q": list(q)} for k, q in zip(track, aligned, strict=True)
            ]
    return SignClip.model_validate(data), filled
