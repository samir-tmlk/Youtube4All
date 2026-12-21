"""Every threshold the pack repairs use, in one place, so a build is described by one record."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RepairConfig:
    # Hand-tracking gaps (biomechanical QC flags HAND_TRACKING_GAP from 200 ms).
    gap_warning_ms: int = 200
    """Gaps this long inside the stroke are repaired."""
    alternate_gap_ms: int = 350
    """From this gap, another recording of the sign is tried before the gap is reconstructed."""
    edge_ease_ms: int = 360
    """A hand missing at the start or end of the stroke eases from or to rest over this long."""
    max_tangent: float = 1.3
    """Cap on the relative speed with which a reconstructed gap leaves and joins the measured keys."""

    # Alternate recordings (ASL Citizen training takes).
    reserved_takes: int = 3
    """Only the first N training takes of a gloss are used for the pack (the recognizer may train on the rest)."""
    alternate_max_width: int = 480
    """Video width for extracting alternate takes."""
    stroke_ratio: tuple[float, float] = (0.65, 1.55)
    """An alternate's stroke must last within this ratio of the original's."""
    min_coverage: float = 0.7
    max_palm_speed_m_s: float = 4.0

    # Fast preparation and return (biomechanical QC flags HIGH_ANGULAR_VELOCITY).
    max_angular_velocity_rad_s: float = 18.0
    velocity_target_ratio: float = 0.9
    """A too fast preparation or return is slowed down to this share of the limit."""

    # Palm inside the canonical torso box (biomechanical QC flags TORSO_COLLISION_RISK).
    torso_falloff_ms: int = 240
    torso_angles_deg: tuple[float, ...] = (
        0.35,
        0.7,
        1,
        1.5,
        2,
        2.5,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        12,
        14,
        16,
        18,
    )
    torso_axes: tuple[tuple[float, float, float], ...] = (
        (1, 0, 0),
        (-1, 0, 0),
        (0, 0, 1),
        (0, 0, -1),
        (0, 1, 0),
        (0, -1, 0),
        (0.7071, 0, 0.7071),
        (0.7071, 0, -0.7071),
        (-0.7071, 0, 0.7071),
        (-0.7071, 0, -0.7071),
    )
    dense_step_ms: int = 10
    """The torso check is also run on the arms resampled this often, as they play."""

    # Engine checks on the realistic avatar (packages/extension/scripts/pack-engine.mjs).
    visible_m: float = 0.01
    """Overlaps deeper than this look like a collision (the extension's sign check)."""
    solve_cap_m: float = 0.009
    solve_max_deg: float = 10.0
    retry_max_deg: float = 20.0
    """A collision the first solve cannot clear is solved again with both arms and this limit."""
    solve_falloff_ms: int = 240
    solve_penalty: float = 20000.0
    solve_iterations: int = 300
    solve_step_ms: int = 10
    contact_band_m: float = 0.01
    """A frame is a contact frame when the channel is within this of its stroke minimum."""

    # Contact kept through a repair (channels: a hand to the head, torso, other hand, other forearm).
    contact_near_m: float = 0.05
    """A channel this close in the clip before a repair counts as a contact of the sign."""
    contact_lost_m: float = 0.02
    """A repair that moves a contact this much farther away loses it."""
    contact_inside_m: float = 0.01
    """A repair that puts a hand this deep into the body or the other arm penetrates."""
    contact_touch_m: float = 0.008
    """A restored contact ends between touching and this distance (or the original distance if larger)."""

    engine_workers: int = 4
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
