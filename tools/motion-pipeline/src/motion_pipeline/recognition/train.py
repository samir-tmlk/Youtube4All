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
import json
import math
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
) -> EvalMetrics:
    """Compute loss, Top-1, and Top-5 accuracy on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_n = 0

    for features, hand_mask, labels in loader:
        features = features.to(device)
        hand_mask = hand_mask.to(device)
        labels = labels.to(device)

        logits = model(features, hand_mask)
        loss = F.cross_entropy(logits, labels)
        bsz = labels.shape[0]
        total_loss += float(loss.item()) * bsz

        k = min(5, logits.shape[-1])
        topk_preds = torch.topk(logits, k=k, dim=-1).indices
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
    seed: int = 42,
    device_name: str = "auto",
    preload_in_memory: bool = True,
    num_workers: int = 0,
    d_model: int = 256,
    num_layers: int = 3,
    dropout: float = 0.2,
) -> dict[str, Any]:
    """Full signer-disjoint training, validation, test evaluation, and ONNX export."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    labels, samples = load_fk_index(cache_dir)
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

    loaders = create_torch_dataloaders(
        cache_dir,
        split,
        batch_size=batch_size,
        num_workers=num_workers,
        preload_in_memory=preload_in_memory,
        augment_config=SkeletonAugmentConfig(),
        seed=seed,
    )

    device = select_device(device_name)
    cfg = RecognizerConfig(
        num_classes=len(labels),
        d_model=d_model,
        num_transformer_layers=num_layers,
        dim_feedforward=d_model * 2,
        dropout=dropout,
    )
    model = SignSkeletonTransformer(cfg).to(device)
    n_params = count_parameters(model)
    print(f"[train] Device={device} | SignSkeletonTransformer params={n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    eff_warmup = min(warmup_epochs, max(1, epochs // 5))

    def _lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < eff_warmup:
            return float(epoch_idx + 1) / float(max(1, eff_warmup))
        progress = float(epoch_idx - eff_warmup) / float(max(1, epochs - eff_warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "sign_recognizer_best.pt"
    best_val_top1 = -1.0
    best_val_metrics: EvalMetrics | None = None
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        ep_t0 = time.perf_counter()

        for features, hand_mask, target_labels in loaders["train"]:
            features = features.to(device)
            hand_mask = hand_mask.to(device)
            target_labels = target_labels.to(device)

            mixed_x, mixed_m, soft_y = _apply_batch_mixup_or_cutmix(
                features,
                hand_mask,
                target_labels,
                num_classes=len(labels),
                mixup_alpha=mixup_alpha,
            )

            optimizer.zero_grad(set_to_none=True)
            logits = model(mixed_x, mixed_m)
            loss = soft_cross_entropy_loss(logits, soft_y, label_smoothing=label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bsz = features.shape[0]
            running_loss += float(loss.item()) * bsz
            seen += bsz

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_metrics = evaluate_loader(model, loaders["val"], device)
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
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.to_dict(),
                    "labels": labels,
                    "epoch": epoch,
                    "val_top1": val_metrics.top1,
                    "val_top5": val_metrics.top5,
                },
                best_ckpt_path,
            )

    total_time_s = time.perf_counter() - t_start

    # Load best checkpoint and evaluate on strictly held-out test signers
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate_loader(model, loaders["test"], device)

    onnx_path = output_dir / "sign_recognizer_vrm.onnx"
    export_recognizer_to_onnx(model, onnx_path)
    onnx_stats = _verify_onnx_export(model, onnx_path)

    labels_meta: dict[str, Any] = {
        "version": "1.0",
        "architecture": "SignSkeletonTransformer",
        "num_classes": len(labels),
        "num_params": n_params,
        "labels": labels,
        "config": cfg.to_dict(),
        "split": {
            "train_participants": list(split.train_participants),
            "val_participants": list(split.val_participants),
            "test_participants": list(split.test_participants),
            "train_samples": len(split.train),
            "val_samples": len(split.val),
            "test_samples": len(split.test),
        },
        "metrics": {
            "best_val_top1": round(best_val_metrics.top1, 4) if best_val_metrics else 0.0,
            "best_val_top5": round(best_val_metrics.top5, 4) if best_val_metrics else 0.0,
            "test_top1": round(test_metrics.top1, 4),
            "test_top5": round(test_metrics.top5, 4),
            "test_loss": round(test_metrics.loss, 4),
            "train_elapsed_s": round(total_time_s, 1),
            **onnx_stats,
        },
        "history": history,
    }
    labels_path = output_dir / "sign_recognizer_labels.json"
    labels_path.write_text(json.dumps(labels_meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[train] DONE in {total_time_s:.1f}s | Unseen-Signer TEST Top-1={test_metrics.top1 * 100:.2f}%, "
        f"Top-5={test_metrics.top5 * 100:.2f}% | ONNX={onnx_path} ({onnx_stats})",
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--no-preload", action="store_true", help="Stream tensors from disk instead of RAM.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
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
        seed=args.seed,
        device_name=args.device,
        preload_in_memory=not args.no_preload,
        num_workers=args.num_workers,
        d_model=args.d_model,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
