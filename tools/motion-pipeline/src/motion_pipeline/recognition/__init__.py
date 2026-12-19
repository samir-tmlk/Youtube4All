"""VRM 1.0 skeleton sign recognition & evaluation package for Youtube4All."""

from __future__ import annotations

from motion_pipeline.recognition.fk_features import (
    JOINT_NAMES,
    NUM_CHANNELS,
    NUM_FRAMES,
    NUM_HAND_JOINTS,
    NUM_JOINTS,
    NUM_UPPER_BODY_JOINTS,
    FkFeatureTensor,
    clip_to_fk_tensor,
    load_clip_to_fk_tensor,
)

__all__ = [
    "JOINT_NAMES",
    "NUM_CHANNELS",
    "NUM_FRAMES",
    "NUM_HAND_JOINTS",
    "NUM_JOINTS",
    "NUM_UPPER_BODY_JOINTS",
    "FkFeatureTensor",
    "clip_to_fk_tensor",
    "load_clip_to_fk_tensor",
]
