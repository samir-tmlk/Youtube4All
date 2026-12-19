"""Compact Multi-Scale Conv1D + Temporal Transformer VRM 1.0 Sign Recognizer (~2.1M params).

Consumes zero-domain-gap VRM 1.0 FK tensors `(B, T=64, J=49, C=6)` and binary
hand-presence masks `(B, T=64, 2)` and outputs logits over `num_classes` ASL signs.
"""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from motion_pipeline.recognition.fk_features import (
    NUM_CHANNELS,
    NUM_FRAMES,
    NUM_HAND_JOINTS,
    NUM_JOINTS,
    NUM_UPPER_BODY_JOINTS,
)


@dataclass(frozen=True)
class RecognizerConfig:
    """Architecture hyperparameters for `SignSkeletonTransformer`."""

    num_classes: int = 250
    num_frames: int = NUM_FRAMES
    num_joints: int = NUM_JOINTS
    num_channels: int = NUM_CHANNELS
    d_body: int = 64
    d_hand: int = 96
    d_model: int = 256
    nhead: int = 8
    num_transformer_layers: int = 3
    dim_feedforward: int = 512
    num_conv_blocks: int = 2
    dropout: float = 0.2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiScaleDSConv1dBlock(nn.Module):
    """Depthwise-separable multi-scale 1D convolution block (kernels 3, 5, 7) with residual."""

    def __init__(self, d_model: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.dw7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.pw = nn.Conv1d(d_model * 3, d_model, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, D)
        h = self.norm(x).transpose(1, 2)  # (B, D, T)
        h = torch.cat([self.dw3(h), self.dw5(h), self.dw7(h)], dim=1)  # (B, 3D, T)
        h = self.pw(h).transpose(1, 2)  # (B, T, D)
        h = self.drop(self.act(h))
        return x + h


class MultiHeadSelfAttention(nn.Module):
    """Explicit ONNX-friendly multi-head self-attention (no opaque fused C++ ops)."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.2) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = float(self.head_dim) ** -0.5

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(weights, v)  # (B, H, T, Dh)
        out = out.transpose(1, 2).reshape(bsz, seq_len, d_model)
        return self.proj_drop(self.proj(out))


class PreNormTransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer encoder block with explicit attention & GELU FFN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, nhead, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class AttentiveTemporalPool(nn.Module):
    """Learned soft-attention pooling across the temporal dimension `(B, T, D) -> (B, D)`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        weights = torch.softmax(self.score(x), dim=1)  # (B, T, 1)
        return torch.sum(x * weights, dim=1)  # (B, D)


class SignSkeletonTransformer(nn.Module):
    """Anatomical-group Multi-Scale Conv1D + Temporal Transformer sign recognizer."""

    def __init__(self, config: RecognizerConfig | None = None) -> None:
        super().__init__()
        cfg = config or RecognizerConfig()
        self.config = cfg

        body_in = NUM_UPPER_BODY_JOINTS * cfg.num_channels  # 7 * 6 = 42
        hand_in = NUM_HAND_JOINTS * cfg.num_channels  # 21 * 6 = 126

        self.body_proj = nn.Sequential(
            nn.Linear(body_in, cfg.d_body),
            nn.LayerNorm(cfg.d_body),
            nn.GELU(),
        )
        self.rhand_proj = nn.Sequential(
            nn.Linear(hand_in, cfg.d_hand),
            nn.LayerNorm(cfg.d_hand),
            nn.GELU(),
        )
        self.lhand_proj = nn.Sequential(
            nn.Linear(hand_in, cfg.d_hand),
            nn.LayerNorm(cfg.d_hand),
            nn.GELU(),
        )

        fused_in = cfg.d_body + 2 * cfg.d_hand + 2
        self.fuse_proj = nn.Sequential(
            nn.Linear(fused_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.5),
        )

        self.conv_blocks = nn.ModuleList(
            [MultiScaleDSConv1dBlock(cfg.d_model, dropout=cfg.dropout) for _ in range(cfg.num_conv_blocks)]
        )

        self.pos_embedding = nn.Parameter(torch.zeros(1, cfg.num_frames, cfg.d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.transformer_blocks = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    d_model=cfg.d_model,
                    nhead=cfg.nhead,
                    dim_feedforward=cfg.dim_feedforward,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_transformer_layers)
            ]
        )

        self.pool = AttentiveTemporalPool(cfg.d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

    @staticmethod
    def _wrist_relative_hand(hand: Tensor) -> Tensor:
        """Express fingers (joints 1..20) relative to wrist (joint 0) for handshape invariance."""
        wrist_pos = hand[:, :, 0:1, :3]  # (B, T, 1, 3)
        finger_pos = hand[:, :, 1:, :3] - wrist_pos  # (B, T, 20, 3)
        pos = torch.cat([wrist_pos, finger_pos], dim=2)  # (B, T, 21, 3)
        vel = hand[:, :, :, 3:]  # (B, T, 21, 3)
        return torch.cat([pos, vel], dim=-1)

    def forward(self, features: Tensor, hand_mask: Tensor) -> Tensor:
        """Forward pass.

        Args:
            features: `(B, T, 49, 6)` float32 VRM FK features.
            hand_mask: `(B, T, 2)` float32 binary hand-presence mask `[right, left]`.

        Returns:
            `(B, num_classes)` classification logits.
        """
        batch_size, seq_len = features.shape[0], features.shape[1]

        upper = features[:, :, :7, :].reshape(batch_size, seq_len, -1)
        rhand = self._wrist_relative_hand(features[:, :, 7:28, :]).reshape(batch_size, seq_len, -1)
        lhand = self._wrist_relative_hand(features[:, :, 28:49, :]).reshape(batch_size, seq_len, -1)

        r_gate = hand_mask[:, :, 0:1]
        l_gate = hand_mask[:, :, 1:2]

        body_emb = self.body_proj(upper)
        rhand_emb = self.rhand_proj(rhand) * r_gate
        lhand_emb = self.lhand_proj(lhand) * l_gate

        x = self.fuse_proj(torch.cat([body_emb, rhand_emb, lhand_emb, hand_mask], dim=-1))

        for block in self.conv_blocks:
            x = block(x)

        x = x + self.pos_embedding[:, :seq_len, :]
        for block in self.transformer_blocks:
            x = block(x)
        pooled = self.pool(x)
        return self.head(pooled)


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_recognizer_to_onnx(
    model: SignSkeletonTransformer,
    output_path: Path,
    *,
    opset_version: int = 17,
) -> Path:
    """Export a trained `SignSkeletonTransformer` to a single self-contained ONNX file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    orig_device = next(model.parameters()).device

    model_cpu = model.to("cpu")
    model_cpu.eval()

    dummy_features = torch.zeros(
        (1, model.config.num_frames, model.config.num_joints, model.config.num_channels),
        dtype=torch.float32,
    )
    dummy_mask = torch.ones((1, model.config.num_frames, 2), dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "input_names": ["features", "hand_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "features": {0: "batch_size"},
            "hand_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    # Prefer legacy TorchScript ONNX exporter when available so output is always a single file
    # without external weight shards or extra onnxscript runtime dependencies.
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            (dummy_features, dummy_mask),
            str(output_path),
            **export_kwargs,
        )

    model.to(orig_device)
    model.train(was_training)
    return output_path
