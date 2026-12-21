"""Deterministic repairs of a rebuilt sign pack: the rules that replaced the hand-made repair rounds.

Each repair is a pure function of its input clip and `RepairConfig`; the build command
(`youtube4all-build-full-pack`) decides which repairs a sign needs from measurements, applies them
in a fixed order and records every decision in a local report.
"""

from .config import RepairConfig

__all__ = ["RepairConfig"]
