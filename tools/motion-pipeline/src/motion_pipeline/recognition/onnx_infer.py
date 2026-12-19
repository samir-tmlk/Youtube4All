"""Lightweight CPU ONNX Runtime inference wrapper (zero PyTorch required).

Loads `sign_recognizer_vrm.onnx` + `sign_recognizer_labels.json` and classifies
any VRM 1.0 `SignClip` or pre-extracted `FkFeatureTensor` in < 5 ms on CPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sign_dsl import SignClip

from motion_pipeline.recognition.fk_features import (
    FkFeatureTensor,
    clip_to_fk_tensor,
    load_clip_to_fk_tensor,
)


@dataclass(frozen=True)
class SignPrediction:
    """Top-K recognition result for a single sign clip."""

    top1_label: str
    top1_confidence: float
    topk: tuple[tuple[str, float], ...]
    probabilities: np.ndarray  # shape (num_classes,), float32


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


class OnnxSignRecognizer:
    """Pure NumPy + ONNX Runtime VRM sign recognizer (no PyTorch dependency)."""

    def __init__(
        self,
        model_path: Path,
        labels_path: Path,
        *,
        intra_op_num_threads: int = 1,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "ONNX inference requires onnxruntime. Install with: uv pip install onnxruntime"
            ) from exc

        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        if not labels_path.is_file():
            raise FileNotFoundError(f"Recognizer labels JSON not found: {labels_path}")

        meta: dict[str, Any] = json.loads(labels_path.read_text(encoding="utf-8"))
        self.labels: list[str] = list(meta["labels"])
        self.label_to_idx: dict[str, int] = {lbl: i for i, lbl in enumerate(self.labels)}
        self.metadata: dict[str, Any] = meta

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_op_num_threads
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def predict_batch_logits(
        self,
        features: np.ndarray,
        hand_mask: np.ndarray,
    ) -> np.ndarray:
        """Run batched ONNX inference on `(B, 64, 49, 6)` and `(B, 64, 2)` float32 arrays."""
        outputs = self._session.run(
            ["logits"],
            {
                "features": np.ascontiguousarray(features, dtype=np.float32),
                "hand_mask": np.ascontiguousarray(hand_mask, dtype=np.float32),
            },
        )
        return np.asarray(outputs[0], dtype=np.float32)

    def predict_fk(self, fk: FkFeatureTensor, *, top_k: int = 5) -> SignPrediction:
        """Predict top-K sign classes for a single `FkFeatureTensor`."""
        logits = self.predict_batch_logits(
            fk.features[None, ...],
            fk.hand_mask[None, ...],
        )[0]
        probs = _softmax(logits)
        k = min(top_k, len(self.labels))
        top_indices = np.argsort(-probs)[:k]
        topk = tuple((self.labels[int(idx)], float(probs[int(idx)])) for idx in top_indices)
        return SignPrediction(
            top1_label=topk[0][0],
            top1_confidence=topk[0][1],
            topk=topk,
            probabilities=probs,
        )

    def predict_clip(self, clip: SignClip, *, top_k: int = 5) -> SignPrediction:
        """Extract VRM 1.0 FK features from a `SignClip` and run ONNX classification."""
        fk = clip_to_fk_tensor(clip)
        return self.predict_fk(fk, top_k=top_k)

    def predict_clip_file(self, clip_path: Path, *, top_k: int = 5) -> SignPrediction:
        """Load a `.signclip.json` file and run ONNX classification."""
        fk = load_clip_to_fk_tensor(clip_path)
        return self.predict_fk(fk, top_k=top_k)
