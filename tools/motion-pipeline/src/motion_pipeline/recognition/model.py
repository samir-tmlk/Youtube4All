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
    d_body: int = 96
    d_hand: int = 128
    d_model: int = 256
    nhead: int = 8
    num_transformer_layers: int = 4
    dim_feedforward: int = 512
    num_conv_blocks: int = 1
    dropout: float = 0.25
    drop_path_rate: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DropPath(nn.Module):
    """Stochastic depth per sample during training (exact identity at eval / ONNX export)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.drop_prob <= 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask / keep_prob


class MultiScaleDSConv1dBlock(nn.Module):
    """Depthwise-separable multi-scale 1D convolution block (kernels 3, 5, 7) with residual."""

    def __init__(self, d_model: int, dropout: float = 0.2, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.dw7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.pw = nn.Conv1d(d_model * 3, d_model, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, D)
        h = self.norm(x).transpose(1, 2)  # (B, D, T)
        h = torch.cat([self.dw3(h), self.dw5(h), self.dw7(h)], dim=1)  # (B, 3D, T)
        h = self.pw(h).transpose(1, 2)  # (B, T, D)
        h = self.drop(self.act(h))
        return x + self.drop_path(h)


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
    """Conformer-style Pre-LayerNorm block: Attention -> Multi-Scale DSConv1D -> GELU FFN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.2,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, nhead, dropout=dropout)
        self.dp1 = DropPath(drop_path)
        self.conv = MultiScaleDSConv1dBlock(d_model, dropout=dropout, drop_path=drop_path)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.dp2 = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dp1(self.attn(self.norm1(x)))
        x = self.conv(x)
        x = x + self.dp2(self.ffn(self.norm2(x)))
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
    """Canonical-invariant Conformer sign recognizer bridging raw human 3D poses and VRM 1.0 FK."""

    # Body: 7 joints * (pos 3 + vel 3) + 2 wrist accs (6) + 5 contact vecs (15) + 5 contact dists (5) = 68
    _BODY_FEATURE_DIM = NUM_UPPER_BODY_JOINTS * 6 + 6 + 15 + 5
    # Hand: wrist (pos 3 + vel 3 + acc 3) + 20 palm-norm fingers (pos 60 + vel 60) + 13 pairwise dists = 142
    _HAND_FEATURE_DIM = 9 + (NUM_HAND_JOINTS - 1) * 6 + 13

    def __init__(self, config: RecognizerConfig | None = None) -> None:
        super().__init__()
        cfg = config or RecognizerConfig()
        self.config = cfg

        self.body_proj = nn.Sequential(
            nn.Linear(self._BODY_FEATURE_DIM, cfg.d_body),
            nn.LayerNorm(cfg.d_body),
            nn.GELU(),
        )
        self.rhand_proj = nn.Sequential(
            nn.Linear(self._HAND_FEATURE_DIM, cfg.d_hand),
            nn.LayerNorm(cfg.d_hand),
            nn.GELU(),
        )
        self.lhand_proj = nn.Sequential(
            nn.Linear(self._HAND_FEATURE_DIM, cfg.d_hand),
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
            [
                MultiScaleDSConv1dBlock(cfg.d_model, dropout=cfg.dropout, drop_path=0.0)
                for _ in range(cfg.num_conv_blocks)
            ]
        )

        self.pos_embedding = nn.Parameter(torch.zeros(1, cfg.num_frames, cfg.d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        n_layers = max(1, cfg.num_transformer_layers)
        dp_rates = [
            cfg.drop_path_rate * (i / float(max(1, n_layers - 1)))
            for i in range(cfg.num_transformer_layers)
        ]
        self.transformer_blocks = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    d_model=cfg.d_model,
                    nhead=cfg.nhead,
                    dim_feedforward=cfg.dim_feedforward,
                    dropout=cfg.dropout,
                    drop_path=dp_rates[i],
                )
                for i in range(cfg.num_transformer_layers)
            ]
        )

        self.pool = AttentiveTemporalPool(cfg.d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

    @staticmethod
    def _temporal_diff(x: Tensor) -> Tensor:
        """First-order temporal difference along dim=1 with zero-padded first frame."""
        zeros = torch.zeros_like(x[:, :1])
        return torch.cat([zeros, x[:, 1:] - x[:, :-1]], dim=1)

    @classmethod
    def _extract_hand_features(cls, hand_pos: Tensor) -> Tensor:
        """Build palm-scale-invariant 142-d hand features `(B, T, 142)` from `(B, T, 21, 3)`."""
        bsz, seq_len = hand_pos.shape[0], hand_pos.shape[1]
        wrist = hand_pos[:, :, 0:1, :]  # (B, T, 1, 3)
        wrist_3 = wrist[:, :, 0, :]  # (B, T, 3)
        wrist_vel = cls._temporal_diff(wrist_3)
        wrist_acc = cls._temporal_diff(wrist_vel)

        # Normalize fingers by palm length ||middle_mcp - wrist|| so human & VRM hands share exact scale
        rel_fingers = hand_pos[:, :, 1:, :] - wrist  # (B, T, 20, 3)
        palm_vec = hand_pos[:, :, 9:10, :] - wrist  # (B, T, 1, 3)
        palm_len = torch.sqrt(torch.sum(palm_vec * palm_vec, dim=-1, keepdim=True) + 1e-6).clamp(min=0.05)
        fingers_norm = torch.clamp(rel_fingers / palm_len, min=-4.0, max=4.0)  # (B, T, 20, 3)
        fingers_vel = cls._temporal_diff(fingers_norm)

        # 13 rotation-invariant handshape distances on palm-normalized fingertips:
        # indices in `fingers_norm` (0..19): ThumbTip=3, IndexTip=7, MiddleTip=11, RingTip=15, LittleTip=19
        t_tip = fingers_norm[:, :, 3, :]
        i_tip = fingers_norm[:, :, 7, :]
        m_tip = fingers_norm[:, :, 11, :]
        r_tip = fingers_norm[:, :, 15, :]
        l_tip = fingers_norm[:, :, 19, :]

        def _dist(a: Tensor, b: Tensor) -> Tensor:
            d = a - b
            return torch.sqrt(torch.sum(d * d, dim=-1, keepdim=True) + 1e-6)

        def _len(a: Tensor) -> Tensor:
            return torch.sqrt(torch.sum(a * a, dim=-1, keepdim=True) + 1e-6)

        hand_dists = torch.cat(
            [
                # Thumb-to-fingertip pinch distances (4)
                _dist(t_tip, i_tip),
                _dist(t_tip, m_tip),
                _dist(t_tip, r_tip),
                _dist(t_tip, l_tip),
                # Wrist-to-fingertip curl/extension lengths (5)
                _len(t_tip),
                _len(i_tip),
                _len(m_tip),
                _len(r_tip),
                _len(l_tip),
                # Adjacent fingertip spreads (4)
                _dist(t_tip, i_tip),
                _dist(i_tip, m_tip),
                _dist(m_tip, r_tip),
                _dist(r_tip, l_tip),
            ],
            dim=-1,
        )  # (B, T, 13)

        return torch.cat(
            [
                wrist_3,
                wrist_vel,
                wrist_acc,
                fingers_norm.reshape(bsz, seq_len, -1),
                fingers_vel.reshape(bsz, seq_len, -1),
                hand_dists,
            ],
            dim=-1,
        )

    def forward(self, features: Tensor, hand_mask: Tensor) -> Tensor:
        """Forward pass.

        Args:
            features: `(B, T, 49, 6)` float32 skeleton features (raw human pose OR VRM 1.0 FK).
            hand_mask: `(B, T, 2)` float32 binary hand-presence mask `[right, left]`.

        Returns:
            `(B, num_classes)` classification logits.
        """
        bsz, seq_len = features.shape[0], features.shape[1]
        pos = features[:, :, :, :3]

        # Canonical shoulder-midpoint re-centering & inter-shoulder width normalization
        # Ensures zero origin/scale offset between raw human poses and VRM 1.0 FK clips.
        l_sh = pos[:, :, 1:2, :]
        r_sh = pos[:, :, 4:5, :]
        sh_mid = 0.5 * (l_sh + r_sh)
        sh_diff = l_sh - r_sh
        sh_w = torch.sqrt(torch.sum(sh_diff * sh_diff, dim=-1, keepdim=True) + 1e-6).clamp(min=0.2)
        pos_c = (pos - sh_mid) / sh_w

        upper_pos = pos_c[:, :, :7, :]  # (B, T, 7, 3)
        upper_vel = self._temporal_diff(upper_pos)

        head_p = upper_pos[:, :, 0, :]
        l_sh_p = upper_pos[:, :, 1, :]
        l_wr_p = upper_pos[:, :, 3, :]
        r_sh_p = upper_pos[:, :, 4, :]
        r_wr_p = upper_pos[:, :, 6, :]

        r_wr_acc = self._temporal_diff(upper_vel[:, :, 6, :])
        l_wr_acc = self._temporal_diff(upper_vel[:, :, 3, :])

        # Signer-invariant contact vectors & scalar distances
        v_rh_head = r_wr_p - head_p
        v_lh_head = l_wr_p - head_p
        v_rh_lh = r_wr_p - l_wr_p
        v_rh_rsh = r_wr_p - r_sh_p
        v_lh_lsh = l_wr_p - l_sh_p

        def _norm3(v: Tensor) -> Tensor:
            return torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-6)

        body_feats = torch.cat(
            [
                upper_pos.reshape(bsz, seq_len, -1),
                upper_vel.reshape(bsz, seq_len, -1),
                r_wr_acc,
                l_wr_acc,
                v_rh_head,
                v_lh_head,
                v_rh_lh,
                v_rh_rsh,
                v_lh_lsh,
                _norm3(v_rh_head),
                _norm3(v_lh_head),
                _norm3(v_rh_lh),
                _norm3(v_rh_rsh),
                _norm3(v_lh_lsh),
            ],
            dim=-1,
        )

        rhand_feats = self._extract_hand_features(pos_c[:, :, 7:28, :])
        lhand_feats = self._extract_hand_features(pos_c[:, :, 28:49, :])

        r_gate = hand_mask[:, :, 0:1]
        l_gate = hand_mask[:, :, 1:2]

        body_emb = self.body_proj(body_feats)
        rhand_emb = self.rhand_proj(rhand_feats) * r_gate
        lhand_emb = self.lhand_proj(lhand_feats) * l_gate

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
