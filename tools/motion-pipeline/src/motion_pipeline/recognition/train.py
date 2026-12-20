"""Training, unseen-signer evaluation, and automatic ONNX export for the VRM Sign Recognizer.

Supports automatic device detection:
  - CUDA (SSPCloud NVIDIA T4 / ROCm RX 7800 XT)
  - Apple Silicon MPS
  - CPU (smoke tests & debugging)

Outputs (under gitignored `datasets/models/` by default):
  - `sign_recognizer_vrm.onnx` (< 15 MB, < 5 ms CPU inference via onnxruntime)
  - `sign_recognizer_labels.json` (ordered class labels + unseen-signer test metrics)
  - `sign_recognizer_best.pt` (PyTorch checkpoint)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from motion_pipeline.recognition.dataset import (
    SignerDisjointSplit,
    SkeletonAugmentConfig,
    create_torch_dataloaders,
    load_fk_index,
    split_by_participant,
)
from motion_pipeline.recognition.model import (
    RecognizerConfig,
    SignSkeletonTransformer,
    count_parameters,
    export_recognizer_to_onnx,
)


def _detect_git_commit() -> str:
    """Return current git HEAD short SHA (or 'unknown' if unavailable)."""
    try:
        repo_root = Path(__file__).resolve().parents[5]
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def select_device(requested: str = "auto") -> torch.device:
    """Auto-detect best available compute device (CUDA/ROCm -> MPS -> CPU)."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def soft_cross_entropy_loss(
    logits: Tensor,
    soft_targets: Tensor,
    *,
    label_smoothing: float = 0.1,
) -> Tensor:
    """Cross-entropy loss supporting soft Mixup/CutMix targets with label smoothing."""
    num_classes = logits.shape[-1]
    if label_smoothing > 0.0:
        soft_targets = (1.0 - label_smoothing) * soft_targets + (label_smoothing / num_classes)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def _augment_batch_gpu(
    features: Tensor,
    hand_mask: Tensor,
    cfg: SkeletonAugmentConfig,
) -> tuple[Tensor, Tensor]:
    """Vectorized GPU 3D skeleton augmentation matching `SkeletonAugmentConfig`."""
    bsz, num_t = features.shape[0], features.shape[1]
    device = features.device
    pos = features[:, :, :, :3].float()
    mask = hand_mask.float()

    # 1. Per-sample global 3D yaw/pitch/roll jitter (±max_rotation_deg)
    if cfg.max_rotation_deg > 0.0:
        max_rad = math.radians(cfg.max_rotation_deg)
        angles = (torch.rand((bsz, 3), device=device) * 2.0 - 1.0) * max_rad
        cx, sx = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
        cy, sy = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
        cz, sz = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])

        # R = Rz @ Ry @ Rx, shape (B, 3, 3)
        r00 = cz * cy
        r01 = cz * sy * sx - sz * cx
        r02 = cz * sy * cx + sz * sx
        r10 = sz * cy
        r11 = sz * sy * sx + cz * cx
        r12 = sz * sy * cx - cz * sx
        r20 = -sy
        r21 = cy * sx
        r22 = cy * cx
        rot = torch.stack(
            [
                torch.stack([r00, r01, r02], dim=-1),
                torch.stack([r10, r11, r12], dim=-1),
                torch.stack([r20, r21, r22], dim=-1),
            ],
            dim=1,
        )  # (B, 3, 3)
        pos = torch.einsum("btjc,bdc->btjd", pos, rot)

    # 2. Per-sample uniform spatial scale jitter
    if cfg.scale_jitter > 0.0:
        scales = 1.0 + (torch.rand((bsz, 1, 1, 1), device=device) * 2.0 - 1.0) * cfg.scale_jitter
        pos = pos * scales

    # 3. Per-sample temporal speed warping (linear interpolation on GPU)
    lo_spd, hi_spd = cfg.speed_range
    if num_t > 1 and hi_spd > lo_spd:
        speeds = lo_spd + torch.rand((bsz,), device=device) * (hi_spd - lo_spd)
        span = (num_t - 1.0) / speeds  # (B,)
        t_unit = torch.linspace(0.0, 1.0, num_t, device=device).unsqueeze(0)  # (1, T)

        fast_mask = span < (num_t - 1.0)
        max_start = torch.clamp((num_t - 1.0) - span, min=0.0)
        fast_start = torch.rand((bsz,), device=device) * max_start
        fast_t = fast_start.unsqueeze(1) + t_unit * span.unsqueeze(1)

        center = 0.5 * (num_t - 1.0)
        half = 0.5 * span
        slow_t = torch.clamp(
            (center - half).unsqueeze(1) + t_unit * span.unsqueeze(1),
            0.0,
            float(num_t - 1),
        )
        src_t = torch.where(fast_mask.unsqueeze(1), fast_t, slow_t)  # (B, T)

        lo = torch.floor(src_t).long()
        hi = torch.clamp(lo + 1, max=num_t - 1)
        alpha = (src_t - lo.float()).unsqueeze(-1)  # (B, T, 1)

        batch_idx = torch.arange(bsz, device=device).unsqueeze(1)  # (B, 1)
        pos = (1.0 - alpha.unsqueeze(-1)) * pos[batch_idx, lo] + alpha.unsqueeze(-1) * pos[batch_idx, hi]
        mask = (((1.0 - alpha) * mask[batch_idx, lo] + alpha * mask[batch_idx, hi]) >= 0.5).float()

    # 4. Domain-bridge jitter (head-Z nose-vs-skull offset + mild depth scale) & joint noise
    head_z_shift = (torch.rand((bsz, 1), device=device) * 2.0 - 1.0) * 0.12
    pos[:, :, 0, 2] = pos[:, :, 0, 2] + head_z_shift
    z_scale = 0.85 + torch.rand((bsz, 1, 1), device=device) * 0.30
    pos[:, :, :, 2] = pos[:, :, :, 2] * z_scale
    if cfg.noise_std > 0.0:
        pos = pos + torch.randn_like(pos) * cfg.noise_std

    # 5. Consistent frame-to-frame velocity recomputation
    vel = torch.zeros_like(pos)
    if num_t > 1:
        vel[:, 1:] = pos[:, 1:] - pos[:, :-1]
    aug_features = torch.cat([pos, vel], dim=-1)

    # 6. Per-sample random temporal span masking
    if cfg.span_mask_prob > 0.0 and num_t > cfg.span_mask_max_frames:
        do_mask = torch.rand((bsz,), device=device) < cfg.span_mask_prob
        span_lens = torch.randint(
            cfg.span_mask_min_frames,
            cfg.span_mask_max_frames + 1,
            (bsz,),
            device=device,
        )
        max_starts = (num_t - span_lens).clamp(min=0)
        starts = (torch.rand((bsz,), device=device) * (max_starts.float() + 1.0)).long()
        starts = torch.minimum(starts, max_starts)
        ends = starts + span_lens

        t_grid = torch.arange(num_t, device=device).unsqueeze(0)  # (1, T)
        drop_t = do_mask.unsqueeze(1) & (t_grid >= starts.unsqueeze(1)) & (t_grid < ends.unsqueeze(1))
        keep_t = (~drop_t).float()
        aug_features = aug_features * keep_t.unsqueeze(-1).unsqueeze(-1)
        mask = mask * keep_t.unsqueeze(-1)

    return aug_features, mask


class _GpuTensorBatchLoader:
    """Zero-copy VRAM-resident batch iterator for high-throughput GPU training."""

    def __init__(
        self,
        features_f16: np.ndarray,
        masks_u8: np.ndarray,
        labels: np.ndarray,
        *,
        device: torch.device,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        augment_config: SkeletonAugmentConfig | None = None,
    ) -> None:
        self.features = torch.from_numpy(np.ascontiguousarray(features_f16)).to(device)
        self.masks = torch.from_numpy(np.ascontiguousarray(masks_u8)).to(device)
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64)).to(device)
        self.device = device
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.augment_config = augment_config

    def __iter__(self) -> Any:
        n = self.labels.shape[0]
        if self.shuffle:
            perm = torch.randperm(n, device=self.device)
        else:
            perm = torch.arange(n, device=self.device)

        limit = (n // self.batch_size) * self.batch_size if (self.drop_last and n >= self.batch_size) else n
        for start in range(0, limit, self.batch_size):
            idx = perm[start : start + self.batch_size]
            xb = self.features[idx].float()
            mb = self.masks[idx].float()
            yb = self.labels[idx]
            if self.augment_config is not None:
                xb, mb = _augment_batch_gpu(xb, mb, self.augment_config)
            yield xb, mb, yb


class _ModelEma:
    """Exponential Moving Average of model weights for smoother unseen-signer generalization."""

    def __init__(self, model: SignSkeletonTransformer, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: SignSkeletonTransformer) -> None:
        self.updates += 1
        eff_decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for ema_p, src_p in zip(self.module.parameters(), model.parameters(), strict=True):
            ema_p.lerp_(src_p.detach(), 1.0 - eff_decay)
        for ema_b, src_b in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_b.copy_(src_b)


def _resolve_amp_dtype(requested: str, device: torch.device) -> torch.dtype | None:
    """Resolve AMP dtype (`auto` picks bfloat16 on supported CUDA/ROCm devices)."""
    if requested == "none" or device.type != "cuda":
        return None
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    # auto
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _apply_batch_mixup_or_cutmix(
    features: Tensor,
    hand_mask: Tensor,
    labels: Tensor,
    *,
    num_classes: int,
    mixup_alpha: float = 0.3,
    cutmix_alpha: float = 0.4,
    mixup_prob: float = 0.5,
    cutmix_prob: float = 0.25,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply Mixup or Temporal CutMix on a GPU/CPU batch and return soft targets."""
    batch_size, num_t = features.shape[0], features.shape[1]
    targets = F.one_hot(labels, num_classes=num_classes).float()
    if batch_size < 2:
        return features, hand_mask, targets

    draw = float(torch.rand(1).item())
    if draw < mixup_prob and mixup_alpha > 0.0:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        perm = torch.randperm(batch_size, device=features.device)
        mixed_x = lam * features + (1.0 - lam) * features[perm]
        mixed_m = torch.clamp(lam * hand_mask + (1.0 - lam) * hand_mask[perm], 0.0, 1.0)
        mixed_y = lam * targets + (1.0 - lam) * targets[perm]
        return mixed_x, mixed_m, mixed_y

    if draw < mixup_prob + cutmix_prob and cutmix_alpha > 0.0 and num_t >= 4:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        cut_len = max(1, min(num_t - 1, round(num_t * (1.0 - lam))))
        start = int(torch.randint(0, num_t - cut_len + 1, (1,)).item())
        end = start + cut_len
        actual_lam = 1.0 - (cut_len / float(num_t))

        perm = torch.randperm(batch_size, device=features.device)
        mixed_x = features.clone()
        mixed_m = hand_mask.clone()
        mixed_x[:, start:end] = features[perm, start:end]
        mixed_m[:, start:end] = hand_mask[perm, start:end]
        mixed_y = actual_lam * targets + (1.0 - actual_lam) * targets[perm]
        return mixed_x, mixed_m, mixed_y

    return features, hand_mask, targets


@dataclass(frozen=True)
class EvalMetrics:
    loss: float
    top1: float
    top5: float
    num_samples: int


@torch.no_grad()
def evaluate_loader(
    model: SignSkeletonTransformer,
    loader: Any,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None = None,
) -> EvalMetrics:
    """Compute loss, Top-1, and Top-5 accuracy on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_n = 0

    for features, hand_mask, labels in loader:
        if features.device != device:
            features = features.to(device, non_blocking=True)
            hand_mask = hand_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(features, hand_mask)
        logits_f32 = logits.float()
        loss = F.cross_entropy(logits_f32, labels)
        bsz = labels.shape[0]
        total_loss += float(loss.item()) * bsz

        k = min(5, logits_f32.shape[-1])
        topk_preds = torch.topk(logits_f32, k=k, dim=-1).indices
        total_top1 += int((topk_preds[:, 0] == labels).sum().item())
        total_top5 += int((topk_preds == labels.unsqueeze(1)).any(dim=1).sum().item())
        total_n += bsz

    denom = max(1, total_n)
    return EvalMetrics(
        loss=total_loss / denom,
        top1=total_top1 / denom,
        top5=total_top5 / denom,
        num_samples=total_n,
    )


def _verify_onnx_export(
    model: SignSkeletonTransformer,
    onnx_path: Path,
) -> dict[str, float]:
    """Verify ONNX numerical parity against PyTorch and benchmark CPU inference latency."""
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    stats: dict[str, float] = {"onnx_size_mb": round(size_mb, 3)}
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return stats

    rng = np.random.default_rng(0)
    x_np = rng.standard_normal(
        (1, model.config.num_frames, model.config.num_joints, model.config.num_channels)
    ).astype(np.float32)
    m_np = np.ones((1, model.config.num_frames, 2), dtype=np.float32)

    model_cpu = model.to("cpu").eval()
    with torch.no_grad():
        pt_logits = model_cpu(torch.from_numpy(x_np), torch.from_numpy(m_np)).numpy()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_logits = sess.run(["logits"], {"features": x_np, "hand_mask": m_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))

    # Warmup + latency benchmark
    for _ in range(5):
        sess.run(["logits"], {"features": x_np, "hand_mask": m_np})
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        sess.run(["logits"], {"features": x_np, "hand_mask": m_np})
    avg_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    stats["onnx_max_abs_diff"] = round(max_abs_diff, 6)
    stats["onnx_cpu_latency_ms"] = round(avg_ms, 3)
    return stats


def train_sign_recognizer(
    *,
    cache_dir: Path,
    output_dir: Path,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    warmup_epochs: int = 5,
    label_smoothing: float = 0.1,
    mixup_alpha: float = 0.3,
    val_signers: int = 2,
    test_signers: int = 2,
    val_participants: tuple[str, ...] | None = None,
    test_participants: tuple[str, ...] | None = None,
    use_official_splits: bool = False,
    seed: int = 42,
    device_name: str = "auto",
    preload_in_memory: bool = True,
    num_workers: int = 0,
    d_model: int = 256,
    num_layers: int = 4,
    dropout: float = 0.25,
    drop_path_rate: float = 0.15,
    ema_decay: float = 0.995,
    patience: int = 12,
    checkpoint_every: int = 5,
    resume: bool = False,
    lr_override: float | None = None,
    amp_mode: str = "auto",
    gpu_resident: bool | None = None,
    model_stem: str = "sign_recognizer_vrm",
) -> dict[str, Any]:
    """Full signer-disjoint training, validation, optional test evaluation, and ONNX export."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    git_commit = _detect_git_commit()

    raw_index_meta = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    extraction_settings: dict[str, Any] = {
        k: raw_index_meta[k]
        for k in (
            "source",
            "domain",
            "license",
            "splits_included",
            "excluded_pack_candidates",
            "frame_stride",
            "max_width",
            "trimming_policy",
            "gloss_merging_policy",
            "num_frames",
            "num_joints",
            "num_channels",
        )
        if k in raw_index_meta
    }

    labels, samples = load_fk_index(cache_dir)
    if use_official_splits:
        train_s = [s for s in samples if s.split == "train"]
        val_s = [s for s in samples if s.split == "val"]
        if not train_s or not val_s:
            raise ValueError(
                f"--use-official-splits requires 'train' and 'val' samples in {cache_dir / 'index.json'}"
            )
        train_pids = tuple(sorted({s.participant_id for s in train_s}))
        val_pids = tuple(sorted({s.participant_id for s in val_s}))
        assert set(train_pids).isdisjoint(set(val_pids)), "Signer leakage between official train and val!"
        # Strictly exclude any test split clips from training/model selection
        split = SignerDisjointSplit(
            train=train_s,
            val=val_s,
            test=[],
            train_participants=train_pids,
            val_participants=val_pids,
            test_participants=(),
        )
    elif val_participants or test_participants:
        val_set = set(val_participants or ())
        test_set = set(test_participants or ())
        if not val_set.isdisjoint(test_set):
            raise ValueError("val_participants and test_participants must be disjoint")
        all_pids = sorted({s.participant_id for s in samples})
        train_set = set(all_pids) - val_set - test_set
        split = SignerDisjointSplit(
            train=[s for s in samples if s.participant_id in train_set],
            val=[s for s in samples if s.participant_id in val_set],
            test=[s for s in samples if s.participant_id in test_set],
            train_participants=tuple(sorted(train_set)),
            val_participants=tuple(sorted(val_set)),
            test_participants=tuple(sorted(test_set)),
        )
    else:
        split = split_by_participant(
            samples,
            val_signers=val_signers,
            test_signers=test_signers,
            seed=seed,
        )
    print(
        f"[train] Loaded {len(samples)} samples across {len(labels)} classes | "
        f"train={len(split.train)} ({len(split.train_participants)} signers), "
        f"val={len(split.val)} ({len(split.val_participants)} signers), "
        f"test={len(split.test)} ({len(split.test_participants)} signers)",
        flush=True,
    )

    device = select_device(device_name)
    if device.type == "cuda" and getattr(torch.version, "hip", None) and sys.platform == "win32":
        # Native Windows ROCm (gfx110x) can stall inside MIOpen Conv1d kernel search;
        # disabling cuDNN/MIOpen routes Conv1d through fast native HIP kernels instead.
        torch.backends.cudnn.enabled = False

    amp_dtype = _resolve_amp_dtype(amp_mode, device)
    use_gpu_resident = gpu_resident
    packed_feat_path = cache_dir / "packed_features.npy"
    packed_mask_path = cache_dir / "packed_masks.npy"
    has_packed = (
        bool(samples)
        and samples[0].packed_idx is not None
        and packed_feat_path.is_file()
        and packed_mask_path.is_file()
    )
    if use_gpu_resident is None:
        if device.type == "cuda" and preload_in_memory and has_packed:
            total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
            use_gpu_resident = total_vram_gb >= 8.0
        else:
            use_gpu_resident = False

    aug_cfg = SkeletonAugmentConfig()
    if use_gpu_resident and device.type == "cuda" and has_packed:
        # Sequential read into RAM is dramatically faster than random mmap page faults on Windows
        full_f = np.load(packed_feat_path)
        full_m = np.load(packed_mask_path)

        def _make_gpu_loader(
            split_samples: list[Any], *, shuffle: bool, drop_last: bool, augment: bool
        ) -> _GpuTensorBatchLoader:
            idxs = np.asarray([int(rec.packed_idx or 0) for rec in split_samples], dtype=np.int64)
            ys = np.asarray([rec.label_idx for rec in split_samples], dtype=np.int64)
            return _GpuTensorBatchLoader(
                np.asarray(full_f[idxs], dtype=np.float16),
                np.asarray(full_m[idxs], dtype=np.uint8),
                ys,
                device=device,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=drop_last,
                augment_config=aug_cfg if augment else None,
            )

        loaders: dict[str, Any] = {
            "train": _make_gpu_loader(split.train, shuffle=True, drop_last=True, augment=True),
            "val": _make_gpu_loader(split.val, shuffle=False, drop_last=False, augment=False),
            "test": (
                _make_gpu_loader(split.test, shuffle=False, drop_last=False, augment=False)
                if split.test
                else None
            ),
        }
        del full_f, full_m
    else:
        loaders = create_torch_dataloaders(
            cache_dir,
            split,
            batch_size=batch_size,
            num_workers=num_workers,
            preload_in_memory=preload_in_memory,
            augment_config=aug_cfg,
            seed=seed,
        )

    cfg = RecognizerConfig(
        num_classes=len(labels),
        d_model=d_model,
        num_transformer_layers=num_layers,
        dim_feedforward=d_model * 2,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    )
    model = SignSkeletonTransformer(cfg).to(device)
    ema = _ModelEma(model, decay=ema_decay) if (ema_decay > 0.0 and epochs >= 5) else None
    n_params = count_parameters(model)
    print(
        f"[train] Device={device} | amp={amp_dtype or 'fp32'} | "
        f"gpu_resident={bool(use_gpu_resident and has_packed and device.type == 'cuda')} | "
        f"ema={ema_decay if ema is not None else 0.0} | batch_size={batch_size} | "
        f"SignSkeletonTransformer params={n_params:,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    eff_warmup = min(warmup_epochs, max(1, epochs // 5))

    def _lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < eff_warmup:
            return float(epoch_idx + 1) / float(max(1, eff_warmup))
        progress = float(epoch_idx - eff_warmup) / float(max(1, epochs - eff_warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / f"{model_stem}_best.pt"
    last_ckpt_path = output_dir / f"{model_stem}_last.pt"
    best_val_top1 = -1.0
    best_val_metrics: EvalMetrics | None = None
    no_improve_epochs = 0
    history: list[dict[str, float]] = []
    start_epoch = 1

    split_meta: dict[str, Any] = {
        "train_participants": list(split.train_participants),
        "val_participants": list(split.val_participants),
        "test_participants": list(split.test_participants),
        "train_samples": len(split.train),
        "val_samples": len(split.val),
        "test_samples": len(split.test),
    }
    training_args_meta: dict[str, Any] = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_epochs": warmup_epochs,
        "label_smoothing": label_smoothing,
        "mixup_alpha": mixup_alpha,
        "ema_decay": ema_decay,
        "patience": patience,
        "amp_mode": amp_mode,
        "use_official_splits": use_official_splits,
    }

    if resume and last_ckpt_path.is_file():
        resume_ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if ema is not None and resume_ckpt.get("ema_state_dict") is not None:
            ema.module.load_state_dict(resume_ckpt["ema_state_dict"])
            ema.updates = int(resume_ckpt.get("ema_updates", 0))
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if lr_override is not None and lr_override > 0.0:
            for pg in optimizer.param_groups:
                pg["lr"] = lr_override
                pg["initial_lr"] = lr_override
            scheduler.base_lrs = [lr_override for _ in scheduler.base_lrs]
        if scaler.is_enabled() and resume_ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_val_top1 = float(resume_ckpt.get("best_val_top1", -1.0))
        bvm = resume_ckpt.get("best_val_metrics")
        if isinstance(bvm, dict):
            best_val_metrics = EvalMetrics(
                loss=float(bvm["loss"]),
                top1=float(bvm["top1"]),
                top5=float(bvm["top5"]),
                num_samples=int(bvm["num_samples"]),
            )
        no_improve_epochs = int(resume_ckpt.get("no_improve_epochs", 0))
        history = list(resume_ckpt.get("history", []))
        print(
            f"[train] Resumed from {last_ckpt_path} at epoch {start_epoch}/{epochs} "
            f"(best_val_top1={best_val_top1 * 100:.2f}%)",
            flush=True,
        )

    def _save_resume_checkpoint(ep: int) -> None:
        torch.save(
            {
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.module.state_dict() if ema is not None else None,
                "ema_updates": ema.updates if ema is not None else 0,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                "best_val_top1": best_val_top1,
                "best_val_metrics": (
                    {
                        "loss": best_val_metrics.loss,
                        "top1": best_val_metrics.top1,
                        "top5": best_val_metrics.top5,
                        "num_samples": best_val_metrics.num_samples,
                    }
                    if best_val_metrics is not None
                    else None
                ),
                "no_improve_epochs": no_improve_epochs,
                "history": history,
                "seed": seed,
                "git_commit": git_commit,
                "training_args": training_args_meta,
                "config": cfg.to_dict(),
                "labels": labels,
                "split": split_meta,
                "extraction_settings": extraction_settings,
            },
            last_ckpt_path,
        )

    t_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        ep_t0 = time.perf_counter()

        for features, hand_mask, target_labels in loaders["train"]:
            if features.device != device:
                features = features.to(device, non_blocking=True)
                hand_mask = hand_mask.to(device, non_blocking=True)
                target_labels = target_labels.to(device, non_blocking=True)

            mixed_x, mixed_m, soft_y = _apply_batch_mixup_or_cutmix(
                features,
                hand_mask,
                target_labels,
                num_classes=len(labels),
                mixup_alpha=mixup_alpha,
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(mixed_x, mixed_m)
            loss = soft_cross_entropy_loss(
                logits.float(), soft_y, label_smoothing=label_smoothing
            )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"Non-finite training loss ({loss_val}) at epoch {epoch}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            if ema is not None:
                ema.update(model)

            bsz = features.shape[0]
            running_loss += float(loss.item()) * bsz
            seen += bsz

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        eval_model = ema.module if ema is not None else model
        val_metrics = evaluate_loader(eval_model, loaders["val"], device, amp_dtype=amp_dtype)
        ep_s = time.perf_counter() - ep_t0
        cur_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": float(epoch),
                "lr": round(cur_lr, 6),
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_metrics.loss, 4),
                "val_top1": round(val_metrics.top1, 4),
                "val_top5": round(val_metrics.top5, 4),
                "epoch_s": round(ep_s, 2),
            }
        )
        print(
            f"[epoch {epoch:02d}/{epochs}] lr={cur_lr:.2e} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics.loss:.4f} val_top1={val_metrics.top1 * 100:.2f}% "
            f"val_top5={val_metrics.top5 * 100:.2f}% ({ep_s:.1f}s)",
            flush=True,
        )

        if val_metrics.top1 > best_val_top1:
            best_val_top1 = val_metrics.top1
            best_val_metrics = val_metrics
            no_improve_epochs = 0
            torch.save(
                {
                    "model_state_dict": eval_model.state_dict(),
                    "seed": seed,
                    "git_commit": git_commit,
                    "training_args": training_args_meta,
                    "config": cfg.to_dict(),
                    "labels": labels,
                    "split": split_meta,
                    "extraction_settings": extraction_settings,
                    "epoch": epoch,
                    "val_top1": val_metrics.top1,
                    "val_top5": val_metrics.top5,
                },
                best_ckpt_path,
            )
            _save_resume_checkpoint(epoch)
        else:
            no_improve_epochs += 1
            if checkpoint_every > 0 and (epoch % checkpoint_every == 0 or epoch == epochs):
                _save_resume_checkpoint(epoch)
            if patience > 0 and epoch >= eff_warmup + patience and no_improve_epochs >= patience:
                _save_resume_checkpoint(epoch)
                print(
                    f"[train] Early stopping at epoch {epoch}/{epochs} "
                    f"(no val_top1 improvement for {no_improve_epochs} epochs; best={best_val_top1 * 100:.2f}%)",
                    flush=True,
                )
                break

    total_time_s = time.perf_counter() - t_start

    # Load best val checkpoint; evaluate test ONLY if a test split exists in cache_dir
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics: EvalMetrics | None = None
    if split.test and loaders.get("test") is not None:
        test_metrics = evaluate_loader(model, loaders["test"], device, amp_dtype=amp_dtype)

    onnx_path = output_dir / f"{model_stem}.onnx"
    export_recognizer_to_onnx(model, onnx_path)
    onnx_stats = _verify_onnx_export(model, onnx_path)

    metrics_payload: dict[str, Any] = {
        "best_val_top1": round(best_val_metrics.top1, 4) if best_val_metrics else 0.0,
        "best_val_top5": round(best_val_metrics.top5, 4) if best_val_metrics else 0.0,
        "train_elapsed_s": round(total_time_s, 1),
        **onnx_stats,
    }
    if test_metrics is not None:
        metrics_payload["test_top1"] = round(test_metrics.top1, 4)
        metrics_payload["test_top5"] = round(test_metrics.top5, 4)
        metrics_payload["test_loss"] = round(test_metrics.loss, 4)

    labels_meta: dict[str, Any] = {
        "version": "2.0",
        "architecture": "SignSkeletonTransformer-Conformer",
        "seed": seed,
        "git_commit": git_commit,
        "num_classes": len(labels),
        "num_params": n_params,
        "labels": labels,
        "config": cfg.to_dict(),
        "training_args": training_args_meta,
        "extraction_settings": extraction_settings,
        "split": split_meta,
        "metrics": metrics_payload,
        "history": history,
    }
    labels_filename = (
        "sign_recognizer_labels.json"
        if model_stem == "sign_recognizer_vrm"
        else f"{model_stem}_labels.json"
    )
    labels_path = output_dir / labels_filename
    labels_path.write_text(json.dumps(labels_meta, indent=2) + "\n", encoding="utf-8")

    if test_metrics is not None:
        print(
            f"[train] DONE in {total_time_s:.1f}s | Unseen-Signer TEST Top-1={test_metrics.top1 * 100:.2f}%, "
            f"Top-5={test_metrics.top5 * 100:.2f}% | ONNX={onnx_path} ({onnx_stats})",
            flush=True,
        )
    else:
        print(
            f"[train] DONE in {total_time_s:.1f}s | Best VAL Top-1={metrics_payload['best_val_top1'] * 100:.2f}%, "
            f"Top-5={metrics_payload['best_val_top5'] * 100:.2f}% (test split untouched) | ONNX={onnx_path} ({onnx_stats})",
            flush=True,
        )
    return labels_meta


def _default_datasets_root() -> Path:
    repo_root = Path(__file__).resolve().parents[5]
    candidate = repo_root / "datasets"
    if candidate.is_dir():
        return candidate
    parent_candidate = repo_root.parent.parent / "datasets"
    if parent_candidate.is_dir():
        return parent_candidate
    return candidate


def main(argv: list[str] | None = None) -> int:
    datasets_root = _default_datasets_root()
    parser = argparse.ArgumentParser(
        description="Train VRM 1.0 SignSkeletonTransformer on PopSign/GISLR FK cache and export ONNX."
    )
    parser.add_argument("--cache-dir", type=Path, default=datasets_root / "gislr_fk_cache")
    parser.add_argument("--output-dir", type=Path, default=datasets_root / "models")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup-alpha", type=float, default=0.3)
    parser.add_argument("--val-signers", type=int, default=2)
    parser.add_argument("--test-signers", type=int, default=2)
    parser.add_argument("--val-participants", default="", help="Optional comma-separated participant IDs for val.")
    parser.add_argument("--test-participants", default="", help="Optional comma-separated participant IDs for test.")
    parser.add_argument(
        "--use-official-splits",
        action="store_true",
        help="Use 'train'/'val' split labels from index.json directly (keeps test completely untouched).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    parser.add_argument("--no-preload", action="store_true", help="Stream tensors from disk instead of RAM.")
    parser.add_argument("--no-gpu-resident", action="store_true", help="Keep tensors in host RAM instead of GPU VRAM.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--drop-path", type=float, default=0.15)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--patience", type=int, default=12, help="Early-stopping patience epochs (0 disables).")
    parser.add_argument("--checkpoint-every", type=int, default=5, help="Save resumable *_last.pt every N epochs.")
    parser.add_argument("--resume", action="store_true", help="Resume training from *_last.pt if it exists.")
    parser.add_argument("--lr-override", type=float, default=None, help="Optional LR override when resuming.")
    parser.add_argument("--model-stem", default="sign_recognizer_vrm")
    args = parser.parse_args(argv)

    train_sign_recognizer(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        val_signers=args.val_signers,
        test_signers=args.test_signers,
        val_participants=tuple(p.strip() for p in args.val_participants.split(",") if p.strip()) or None,
        test_participants=tuple(p.strip() for p in args.test_participants.split(",") if p.strip()) or None,
        use_official_splits=args.use_official_splits,
        seed=args.seed,
        device_name=args.device,
        preload_in_memory=not args.no_preload,
        num_workers=args.num_workers,
        d_model=args.d_model,
        num_layers=args.num_layers,
        dropout=args.dropout,
        drop_path_rate=args.drop_path,
        ema_decay=args.ema_decay,
        patience=args.patience,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
        lr_override=args.lr_override,
        amp_mode=args.amp,
        gpu_resident=False if args.no_gpu_resident else None,
        model_stem=args.model_stem,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
