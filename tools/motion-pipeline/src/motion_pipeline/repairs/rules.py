"""The decisions that used to be judgement calls, as rules.

Contact: a geometric repair (arm offsets, torso clearance, gap reconstruction, timing) must not take
away a contact the clip had, nor push a hand into the body or the other arm. When it does, the
contact is solved back (see `contact_targets`).

Reverts: a repaired clip is kept only if it fixes what it was repaired for and does not lose
recognition: it is reverted when a recognizer that knows the sign recognized the clip before the
repair (top-1 or top-5) and no longer does, unless another recognizer gains it.
"""

from __future__ import annotations

from typing import Any

from .config import RepairConfig

CHANNELS = (
    "right_head",
    "left_head",
    "right_torso",
    "left_torso",
    "hands",
    "right_on_left_forearm",
    "left_on_right_forearm",
)


def channel_bones(channel: str) -> list[str]:
    """The arm bones a contact solve may move: the hand's own arm for head and torso, both otherwise."""
    if channel.endswith(("_head", "_torso")):
        side = channel.split("_")[0]
        return [f"{side}UpperArm", f"{side}LowerArm"]
    return ["rightUpperArm", "rightLowerArm", "leftUpperArm", "leftLowerArm"]


def contact_targets(
    before: dict[str, float | None], after: dict[str, float | None], cfg: RepairConfig
) -> list[dict[str, Any]]:
    """Channels a repair moved too far from, or too deep into, with the band to solve each back to.

    `before` and `after` are stroke minima per channel (m) from the engine probe. A restored channel
    ends between touching (0) and the original distance, or `contact_touch_m` if that is smaller.
    """
    targets = []
    for channel in CHANNELS:
        b = before.get(channel)
        a = after.get(channel)
        if b is None or a is None:
            continue
        reason = None
        if b <= cfg.contact_near_m and a > b + cfg.contact_lost_m:
            reason = "lost"
        elif a < -cfg.contact_inside_m and a < b - 0.005:
            reason = "inside"
        if reason:
            targets.append(
                {
                    "channel": channel,
                    "lo": 0.0,
                    "hi": max(cfg.contact_touch_m, b),
                    "reason": reason,
                    "before_m": round(b, 4),
                    "after_m": round(a, 4),
                }
            )
    return targets


def solve_bones(targets: list[dict[str, Any]]) -> list[str]:
    bones: list[str] = []
    for target in targets:
        for bone in channel_bones(target["channel"]):
            if bone not in bones:
                bones.append(bone)
    order = ["rightUpperArm", "rightLowerArm", "leftUpperArm", "leftLowerArm"]
    return sorted(bones, key=order.index)


def recognition_change(
    before: dict[str, dict[str, Any] | None], after: dict[str, dict[str, Any] | None]
) -> tuple[list[str], list[str]]:
    """What each recognizer lost and gained between two versions of a clip.

    Values are `evaluate_videos` records (`top1_hit`, `top5_hit`), None when the recognizer does not
    know the sign or the video could not be scored.
    """
    lost: list[str] = []
    gained: list[str] = []
    for model in sorted(before):
        b = before.get(model)
        a = after.get(model)
        if not b or not a or "top1_hit" not in b or "top1_hit" not in a:
            continue
        for level in ("top1", "top5"):
            key = f"{level}_hit"
            if b[key] and not a[key]:
                lost.append(f"{model} {level}")
                break
            if a[key] and not b[key]:
                gained.append(f"{model} {level}")
                break
    return lost, gained


def keep_repair(fixed: bool, lost: list[str], gained: list[str]) -> bool:
    """Keep a repair that fixes its flag unless it loses recognition without gaining any elsewhere."""
    return fixed and not (lost and not gained)
