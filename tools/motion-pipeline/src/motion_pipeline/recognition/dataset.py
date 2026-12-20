"""Strict signer-disjoint dataset loader and 3D skeleton augmentations for VRM FK tensors.

Guarantees zero signer leakage across train/val/test by partitioning strictly on
`participant_id` (e.g., 17 train / 2 val / 2 test signers on GISLR).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FkSampleRecord:
    """Metadata for a single cached VRM FK tensor."""

    sign_id: str
    label_idx: int
    participant_id: str
    sequence_id: str
    tensor_path: str
    packed_idx: int | None = None
    split: str | None = None


@dataclass(frozen=True)
class SignerDisjointSplit:
    """Strict signer-disjoint train/val/test split of cached samples."""

    train: list[FkSampleRecord]
    val: list[FkSampleRecord]
    test: list[FkSampleRecord]
    train_participants: tuple[str, ...]
    val_participants: tuple[str, ...]
    test_participants: tuple[str, ...]


@dataclass(frozen=True)
class SkeletonAugmentConfig:
    """3D skeleton data augmentation hyperparameters (applied to training split only).

    Note: Chirality mirroring (left <-> right flip) is intentionally excluded because
    many ASL signs are asymmetric with distinct handedness semantics.
    """

    max_rotation_deg: float = 10.0
    scale_jitter: float = 0.10
    noise_std: float = 0.005
    speed_range: tuple[float, float] = (0.80, 1.25)
    span_mask_prob: float = 0.35
    span_mask_min_frames: int = 4
    span_mask_max_frames: int = 12


def load_fk_index(cache_dir: Path) -> tuple[list[str], list[FkSampleRecord]]:
    """Load `index.json` from a prepared GISLR FK cache directory."""
    index_path = cache_dir / "index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    labels: list[str] = list(payload["labels"])
    samples = [
        FkSampleRecord(
            sign_id=str(item["sign_id"]),
            label_idx=int(item["label_idx"]),
            participant_id=str(item["participant_id"]),
            sequence_id=str(item["sequence_id"]),
            tensor_path=str(item["tensor_path"]),
            packed_idx=int(item["packed_idx"]) if item.get("packed_idx") is not None else None,
            split=str(item["split"]) if item.get("split") is not None else None,
        )
        for item in payload["samples"]
    ]
    return labels, samples


def split_by_participant(
    samples: list[FkSampleRecord],
    *,
    val_signers: int = 2,
    test_signers: int = 2,
    seed: int = 42,
) -> SignerDisjointSplit:
    """Partition samples strictly by `participant_id` with zero signer overlap.

    Assigns deterministic participant groups (default 17 train / 2 val / 2 test on the
    21 GISLR signers) after shuffling participant IDs with `seed`.
    """
    unique_pids = sorted({s.participant_id for s in samples})
    n_pids = len(unique_pids)
    if n_pids < 3:
        raise ValueError(
            f"Need at least 3 distinct participants for train/val/test split; got {n_pids}"
        )

    eff_test = min(test_signers, max(1, n_pids - 2))
    eff_val = min(val_signers, max(1, n_pids - eff_test - 1))

    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(unique_pids))
    test_pids = tuple(sorted(str(p) for p in perm[:eff_test]))
    val_pids = tuple(sorted(str(p) for p in perm[eff_test : eff_test + eff_val]))
    train_pids = tuple(sorted(str(p) for p in perm[eff_test + eff_val :]))

    test_set = set(test_pids)
    val_set = set(val_pids)
    train_set = set(train_pids)
    assert train_set.isdisjoint(val_set), "Signer leakage between train and val!"
    assert train_set.isdisjoint(test_set), "Signer leakage between train and test!"
    assert val_set.isdisjoint(test_set), "Signer leakage between val and test!"

    train_samples = [s for s in samples if s.participant_id in train_set]
    val_samples = [s for s in samples if s.participant_id in val_set]
    test_samples = [s for s in samples if s.participant_id in test_set]

    return SignerDisjointSplit(
        train=train_samples,
        val=val_samples,
        test=test_samples,
        train_participants=train_pids,
        val_participants=val_pids,
        test_participants=test_pids,
    )


def _rotation_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Construct a 3x3 proper 3D rotation matrix R = Rz @ Ry @ Rx."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (rz_m @ ry_m @ rx_m).astype(np.float32)


def _temporal_speed_warp(
    pos: np.ndarray,
    hand_mask: np.ndarray,
    speed: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample `(T, J, 3)` positions and `(T, 2)` mask with temporal speed factor."""
    num_t = pos.shape[0]
    if num_t <= 1 or abs(speed - 1.0) < 1e-4:
        return pos, hand_mask

    span = (num_t - 1) / speed
    if span < num_t - 1:
        max_start = (num_t - 1) - span
        start = float(rng.uniform(0.0, max(max_start, 0.0)))
        src_t = np.linspace(start, start + span, num_t, dtype=np.float32)
    else:
        # Slower than 1.0x: zoom out symmetrically around center, clamping boundaries
        center = 0.5 * (num_t - 1)
        half = 0.5 * span
        src_t = np.clip(np.linspace(center - half, center + half, num_t), 0.0, num_t - 1).astype(
            np.float32
        )

    lo = np.floor(src_t).astype(np.int64)
    hi = np.minimum(lo + 1, num_t - 1)
    alpha = (src_t - lo).astype(np.float32)

    warped_pos = (1.0 - alpha[:, None, None]) * pos[lo] + alpha[:, None, None] * pos[hi]
    warped_mask = (
        ((1.0 - alpha[:, None]) * hand_mask[lo] + alpha[:, None] * hand_mask[hi]) >= 0.5
    ).astype(np.float32)
    return warped_pos.astype(np.float32), warped_mask


def augment_fk_sample(
    features: np.ndarray,
    hand_mask: np.ndarray,
    rng: np.random.Generator,
    config: SkeletonAugmentConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply realistic 3D skeleton augmentations to a single `(T, 49, 6)` training sample.

    Augmentations:
      1. Global 3D yaw/pitch/roll jitter (`±max_rotation_deg`)
      2. Uniform spatial scale jitter (`1 ± scale_jitter`)
      3. Temporal speed warping (`speed_range`, default 0.8x-1.25x)
      4. Additive Gaussian joint noise (`sigma = noise_std`)
      5. Consistent frame-to-frame velocity recomputation
      6. Random temporal span masking
    """
    cfg = config or SkeletonAugmentConfig()
    pos = features[:, :, :3].astype(np.float32, copy=True)
    mask = hand_mask.astype(np.float32, copy=True)

    # 1. Global 3D yaw/pitch/roll jitter
    if cfg.max_rotation_deg > 0.0:
        max_rad = math.radians(cfg.max_rotation_deg)
        rx, ry, rz = rng.uniform(-max_rad, max_rad, size=3)
        rot = _rotation_matrix_xyz(float(rx), float(ry), float(rz))
        pos = pos @ rot.T

    # 2. Uniform spatial scale jitter
    if cfg.scale_jitter > 0.0:
        scale = float(rng.uniform(1.0 - cfg.scale_jitter, 1.0 + cfg.scale_jitter))
        pos *= scale

    # 3. Temporal speed warping
    lo_spd, hi_spd = cfg.speed_range
    if hi_spd > lo_spd:
        speed = float(rng.uniform(lo_spd, hi_spd))
        pos, mask = _temporal_speed_warp(pos, mask, speed, rng)

    # 4. Additive Gaussian joint noise
    if cfg.noise_std > 0.0:
        pos += rng.normal(0.0, cfg.noise_std, size=pos.shape).astype(np.float32)

    # 5. Recompute consistent velocities from augmented positions
    vel = np.zeros_like(pos)
    if pos.shape[0] > 1:
        vel[1:] = pos[1:] - pos[:-1]
    aug_features = np.concatenate([pos, vel], axis=-1).astype(np.float32)

    # 6. Random temporal span masking
    num_t = aug_features.shape[0]
    if (
        cfg.span_mask_prob > 0.0
        and num_t > cfg.span_mask_max_frames
        and float(rng.random()) < cfg.span_mask_prob
    ):
        span_len = int(rng.integers(cfg.span_mask_min_frames, cfg.span_mask_max_frames + 1))
        start = int(rng.integers(0, num_t - span_len + 1))
        aug_features[start : start + span_len] = 0.0
        mask[start : start + span_len] = 0.0

    return aug_features, mask


def apply_temporal_cutmix_numpy(
    features_batch: np.ndarray,
    mask_batch: np.ndarray,
    labels_batch: np.ndarray,
    *,
    num_classes: int,
    rng: np.random.Generator,
    alpha: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply temporal CutMix across a batch `(B, T, J, C)` returning soft target distributions."""
    batch_size, num_t = features_batch.shape[0], features_batch.shape[1]
    targets = np.zeros((batch_size, num_classes), dtype=np.float32)
    targets[np.arange(batch_size), labels_batch] = 1.0
    if batch_size < 2 or num_t < 4:
        return features_batch, mask_batch, targets

    perm = rng.permutation(batch_size)
    lam = float(rng.beta(alpha, alpha))
    cut_len = max(1, min(num_t - 1, round(num_t * (1.0 - lam))))
    start = int(rng.integers(0, num_t - cut_len + 1))
    end = start + cut_len
    actual_lam = 1.0 - (cut_len / float(num_t))

    mixed_x = features_batch.copy()
    mixed_m = mask_batch.copy()
    mixed_x[:, start:end] = features_batch[perm, start:end]
    mixed_m[:, start:end] = mask_batch[perm, start:end]

    # Recompute velocity boundary at splice points to avoid artificial impulse spikes
    if start > 0:
        mixed_x[:, start, :, 3:] = mixed_x[:, start, :, :3] - mixed_x[:, start - 1, :, :3]
    if end < num_t:
        mixed_x[:, end, :, 3:] = mixed_x[:, end, :, :3] - mixed_x[:, end - 1, :, :3]

    mixed_targets = actual_lam * targets + (1.0 - actual_lam) * targets[perm]
    return mixed_x, mixed_m, mixed_targets


class SignFkDataset:
    """Framework-agnostic dataset of cached VRM 1.0 FK tensors (compatible with PyTorch DataLoader).

    When `preload_in_memory=True`, caches compact `float16` tensors in RAM for fast GPU/MPS
    training without repeated `.npz` disk reads.
    """

    def __init__(
        self,
        cache_dir: Path,
        samples: list[FkSampleRecord],
        *,
        augment: bool = False,
        augment_config: SkeletonAugmentConfig | None = None,
        preload_in_memory: bool = False,
        seed: int = 42,
    ) -> None:
        self.cache_dir = cache_dir
        self.samples = list(samples)
        self.augment = augment
        self.augment_config = augment_config or SkeletonAugmentConfig()
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        self._mem_features: np.ndarray | list[np.ndarray] | None = None
        self._mem_masks: np.ndarray | list[np.ndarray] | None = None
        self._packed_mmap_features: np.ndarray | None = None
        self._packed_mmap_masks: np.ndarray | None = None

        packed_feat_path = self.cache_dir / "packed_features.npy"
        packed_mask_path = self.cache_dir / "packed_masks.npy"
        use_packed = (
            bool(self.samples)
            and self.samples[0].packed_idx is not None
            and packed_feat_path.is_file()
            and packed_mask_path.is_file()
        )
        if use_packed:
            mmap_f = np.load(packed_feat_path, mmap_mode="r")
            mmap_m = np.load(packed_mask_path, mmap_mode="r")
            if preload_in_memory:
                indices = np.asarray([int(rec.packed_idx or 0) for rec in self.samples], dtype=np.int64)
                self._mem_features = np.asarray(mmap_f[indices], dtype=np.float16)
                self._mem_masks = np.asarray(mmap_m[indices], dtype=np.uint8)
            else:
                self._packed_mmap_features = mmap_f
                self._packed_mmap_masks = mmap_m
        elif preload_in_memory and self.samples:
            self._mem_features = []
            self._mem_masks = []
            for rec in self.samples:
                with np.load(self.cache_dir / rec.tensor_path) as data:
                    self._mem_features.append(np.asarray(data["features"], dtype=np.float16))
                    self._mem_masks.append(np.asarray(data["hand_mask"], dtype=np.uint8))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, int]:
        rec = self.samples[index]
        if self._mem_features is not None and self._mem_masks is not None:
            feats = self._mem_features[index].astype(np.float32)
            mask = self._mem_masks[index].astype(np.float32)
        elif (
            self._packed_mmap_features is not None
            and self._packed_mmap_masks is not None
            and rec.packed_idx is not None
        ):
            feats = np.asarray(self._packed_mmap_features[rec.packed_idx], dtype=np.float32)
            mask = np.asarray(self._packed_mmap_masks[rec.packed_idx], dtype=np.float32)
        else:
            with np.load(self.cache_dir / rec.tensor_path) as data:
                feats = np.asarray(data["features"], dtype=np.float32)
                mask = np.asarray(data["hand_mask"], dtype=np.float32)

        if self.augment:
            feats, mask = augment_fk_sample(feats, mask, self._rng, self.augment_config)
        return feats, mask, rec.label_idx


def create_torch_dataloaders(
    cache_dir: Path,
    split: SignerDisjointSplit,
    *,
    batch_size: int = 64,
    num_workers: int = 0,
    preload_in_memory: bool = True,
    augment_config: SkeletonAugmentConfig | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Create PyTorch DataLoaders for train/val/test splits (imports `torch` lazily)."""
    import torch
    from torch.utils.data import DataLoader

    def _collate(batch: list[tuple[np.ndarray, np.ndarray, int]]) -> tuple[Any, Any, Any]:
        xs = np.stack([b[0] for b in batch], axis=0)
        ms = np.stack([b[1] for b in batch], axis=0)
        ys = np.asarray([b[2] for b in batch], dtype=np.int64)
        return torch.from_numpy(xs), torch.from_numpy(ms), torch.from_numpy(ys)

    train_ds = SignFkDataset(
        cache_dir,
        split.train,
        augment=True,
        augment_config=augment_config,
        preload_in_memory=preload_in_memory,
        seed=seed,
    )
    val_ds = SignFkDataset(
        cache_dir,
        split.val,
        augment=False,
        preload_in_memory=preload_in_memory,
        seed=seed + 1,
    )
    test_ds = SignFkDataset(
        cache_dir,
        split.test,
        augment=False,
        preload_in_memory=preload_in_memory,
        seed=seed + 2,
    )

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=_collate,
            drop_last=len(train_ds) >= batch_size,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate,
        ),
    }
