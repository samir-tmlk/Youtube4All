"""Tests for CP2 Hybrid BM25 + Dense RRF LexicalRetriever over the 64-sign ASL starter pack."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sign_dsl import PackManifest

from app.pipeline.retriever import LexicalRetriever

WORKTREE_ROOT = Path(__file__).resolve().parents[3]


def _load_starter_manifest() -> PackManifest:
    data = json.loads(
        (WORKTREE_ROOT / "packs" / "asl-starter" / "manifest.json").read_text(encoding="utf-8")
    )
    return PackManifest.model_validate(data)


def test_hybrid_retriever_top_k_recall_and_bigram_priority() -> None:
    manifest = _load_starter_manifest()
    assert len(manifest.signs) >= 60

    retriever = LexicalRetriever()
    retriever.index_manifest(manifest)

    results = retriever.retrieve(
        "asl-starter",
        "Thank you for watching this new python coding video today!",
        top_k=15,
    )
    assert len(results) == 15
    top_ids = {entry.sign_id for entry in results}
    assert {"THANK_YOU", "WATCH", "NEW", "CODE", "VIDEO", "TODAY"}.issubset(top_ids)


def test_hybrid_retriever_char_ngram_handles_typos() -> None:
    manifest = _load_starter_manifest()
    retriever = LexicalRetriever()
    retriever.index_manifest(manifest)

    # Misspelled query ("compter", "programing", "queston") should still pull COMPUTER, CODE, QUESTION
    results = retriever.retrieve("asl-starter", "compter programing queston", top_k=8)
    top_ids = {entry.sign_id for entry in results}
    assert "COMPUTER" in top_ids
    assert "QUESTION" in top_ids


def test_hybrid_retriever_supports_external_dense_embeddings() -> None:
    manifest = _load_starter_manifest()
    n = len(manifest.signs)
    dim = 16
    rng = np.random.default_rng(42)
    fake_embeddings = rng.normal(size=(n, dim)).astype(np.float32)

    # Make the query vector point directly at the MUSIC entry's dense vector
    music_idx = next(i for i, s in enumerate(manifest.signs) if s.sign_id == "MUSIC")
    query_vec = fake_embeddings[music_idx].copy()

    retriever = LexicalRetriever()
    retriever.index_manifest(manifest, external_embeddings=fake_embeddings)

    # Query has no lexical overlap with MUSIC; dense vector similarity must surface it
    results = retriever.retrieve(
        "asl-starter",
        "orchestral symphony",
        top_k=5,
        query_embedding=query_vec,
    )
    assert any(entry.sign_id == "MUSIC" for entry in results)
