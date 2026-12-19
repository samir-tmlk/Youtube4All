"""Hybrid lexical + dense semantic retriever (BM25 + RRF vector similarity).

Combines three complementary signals for high-recall candidate selection before LLM prompting:
1. Sparse BM25 over glosses, aliases, and tags.
2. Exact token, bigram, and lightweight stem alias boosts.
3. Dense semantic vector similarity fused via Reciprocal Rank Fusion (RRF):
   - Always-on zero-dependency L2-normalized character 3-gram hashing vector space (handles
     morphology, typos, and subword stems in <1ms).
   - Optional pluggable external dense embeddings (e.g., `bge-m3` via Ollama / SSPCloud T4
     or OpenAI `/v1/embeddings` loaded into numpy arrays).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sign_dsl import LexiconEntry, PackManifest

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_HASH_DIM = 256
_RRF_K = 60.0


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _simple_stem(word: str) -> str:
    """Lightweight English inflection normalizer for high-recall alias matching."""
    if len(word) <= 3:
        return word
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def char_ngram_embedding(text: str, dim: int = _HASH_DIM) -> np.ndarray:
    """Deterministic L2-normalized character 3-gram hashed embedding for fast fuzzy recall."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        return vec

    for tok in tokens:
        padded = f"^{tok}$"
        grams = [padded[i : i + 3] for i in range(max(1, len(padded) - 2))]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(digest, "little") % dim
            vec[bucket] += 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


@dataclass
class _IndexedPack:
    entries: list[LexiconEntry]
    bm25: BM25Okapi | None
    alias_to_indices: dict[str, list[int]]
    stem_to_indices: dict[str, list[int]]
    ngram_matrix: np.ndarray  # shape: (N, _HASH_DIM)
    primary_ngram_matrix: np.ndarray  # shape: (N, _HASH_DIM) for primary gloss
    external_embeddings: np.ndarray | None = None  # optional shape: (N, D) from bge-m3 / API


class LexicalRetriever:
    """Hybrid BM25 + dense RRF candidate retriever for modular Sign Language packs."""

    def __init__(self) -> None:
        self._indices: dict[str, _IndexedPack] = {}

    def index_manifest(
        self,
        manifest: PackManifest,
        *,
        external_embeddings: np.ndarray | None = None,
    ) -> None:
        entries = list(manifest.signs)
        corpus: list[list[str]] = []
        alias_to_indices: dict[str, list[int]] = {}
        stem_to_indices: dict[str, list[int]] = {}
        ngram_rows: list[np.ndarray] = []
        primary_ngram_rows: list[np.ndarray] = []

        for idx, entry in enumerate(entries):
            doc_tokens: list[str] = []
            doc_tokens.extend(_tokenize(entry.gloss))
            for alias in entry.aliases:
                toks = _tokenize(alias)
                doc_tokens.extend(toks)
                normalized_alias = " ".join(toks)
                if normalized_alias:
                    alias_to_indices.setdefault(normalized_alias, []).append(idx)
                # Only single-word aliases belong in single-word stem lookup (avoid mapping
                # function words like "to" from "next to" -> BESIDE or "this" from "this place" -> HERE).
                if len(toks) == 1:
                    stem_to_indices.setdefault(_simple_stem(toks[0]), []).append(idx)
            for tag in entry.tags:
                doc_tokens.extend(_tokenize(tag))
            corpus.append(doc_tokens or [entry.sign_id.lower()])

            rich_text = " ".join([entry.gloss, *entry.aliases, *entry.tags])
            ngram_rows.append(char_ngram_embedding(rich_text))
            primary_ngram_rows.append(char_ngram_embedding(entry.gloss))

        bm25 = BM25Okapi(corpus) if corpus else None
        ngram_matrix = (
            np.vstack(ngram_rows) if ngram_rows else np.zeros((0, _HASH_DIM), dtype=np.float32)
        )
        primary_ngram_matrix = (
            np.vstack(primary_ngram_rows)
            if primary_ngram_rows
            else np.zeros((0, _HASH_DIM), dtype=np.float32)
        )

        norm_ext: np.ndarray | None = None
        if external_embeddings is not None:
            if external_embeddings.shape[0] != len(entries):
                raise ValueError("external_embeddings row count must match manifest signs length")
            norms = np.linalg.norm(external_embeddings, axis=1, keepdims=True)
            norm_ext = np.divide(
                external_embeddings.astype(np.float32),
                np.maximum(norms, 1e-8),
            )

        self._indices[manifest.pack_id] = _IndexedPack(
            entries=entries,
            bm25=bm25,
            alias_to_indices=alias_to_indices,
            stem_to_indices=stem_to_indices,
            ngram_matrix=ngram_matrix,
            primary_ngram_matrix=primary_ngram_matrix,
            external_embeddings=norm_ext,
        )

    def retrieve(
        self,
        pack_id: str,
        query_text: str,
        *,
        top_k: int = 40,
        query_embedding: np.ndarray | None = None,
    ) -> list[LexiconEntry]:
        """Return up to top_k relevant LexiconEntry candidates using Hybrid BM25 + Dense RRF."""
        indexed = self._indices.get(pack_id)
        if indexed is None or not indexed.entries:
            return []

        n = len(indexed.entries)
        if n <= top_k:
            return list(indexed.entries)

        tokens = _tokenize(query_text)
        if not tokens:
            return indexed.entries[:top_k]

        # 1. Sparse BM25 + exact/bigram/stem alias boosts
        sparse_scores = np.zeros(n, dtype=np.float64)
        if indexed.bm25 is not None:
            sparse_scores += np.asarray(indexed.bm25.get_scores(tokens), dtype=np.float64)

        for i, tok in enumerate(tokens):
            for idx in indexed.alias_to_indices.get(tok, ()):
                sparse_scores[idx] += 6.0
            for idx in indexed.stem_to_indices.get(_simple_stem(tok), ()):
                sparse_scores[idx] += 2.5
            if i + 1 < len(tokens):
                bigram = f"{tok} {tokens[i + 1]}"
                for idx in indexed.alias_to_indices.get(bigram, ()):
                    sparse_scores[idx] += 9.0

        # 2. Dense vector similarity (external bge-m3/API if supplied, else char 3-gram cosine)
        if query_embedding is not None and indexed.external_embeddings is not None:
            q_norm = float(np.linalg.norm(query_embedding))
            q_vec = query_embedding.astype(np.float32) / max(q_norm, 1e-8)
            dense_scores = indexed.external_embeddings @ q_vec
        else:
            q_vec = char_ngram_embedding(query_text)
            dense_scores = np.maximum(
                indexed.primary_ngram_matrix @ q_vec,
                indexed.ngram_matrix @ q_vec,
            )

        # 3. Vectorized Reciprocal Rank Fusion (RRF) — sub-millisecond even at 2,500+ signs
        sparse_order = np.argsort(-sparse_scores, kind="stable")
        dense_order = np.argsort(-dense_scores, kind="stable")
        ranks = np.arange(1, n + 1, dtype=np.float64)

        rrf_scores = np.zeros(n, dtype=np.float64)
        sparse_pos = sparse_scores[sparse_order] > 0.0
        if np.any(sparse_pos):
            rrf_scores[sparse_order[sparse_pos]] += 1.6 / (_RRF_K + ranks[sparse_pos])
        dense_pos = dense_scores[dense_order] > 0.05
        if np.any(dense_pos):
            rrf_scores[dense_order[dense_pos]] += 1.2 / (_RRF_K + ranks[dense_pos])

        # Guarantee exact alias & stem hits stay strongly prioritized above background matches
        rrf_scores += np.where(sparse_scores >= 6.0, 0.18, np.where(sparse_scores >= 2.5, 0.08, 0.0))

        # Select top_k via argpartition when n >> top_k, then deterministic tie-break by sign_id
        if n > top_k * 2:
            pool_k = min(n, max(top_k * 2, top_k + 32))
            candidate_idx = np.argpartition(-rrf_scores, pool_k - 1)[:pool_k].tolist()
        else:
            candidate_idx = list(range(n))

        candidate_idx.sort(key=lambda i: (-float(rrf_scores[i]), indexed.entries[i].sign_id))
        return [indexed.entries[i] for i in candidate_idx[:top_k]]

    def lookup_exact_word(self, pack_id: str, phrase: str) -> LexiconEntry | None:
        """Direct alias/stem lookup used by the deterministic fallback translator."""
        indexed = self._indices.get(pack_id)
        if indexed is None:
            return None
        norm = " ".join(_tokenize(phrase))
        if not norm:
            return None
        exact = indexed.alias_to_indices.get(norm)
        if exact:
            return indexed.entries[exact[0]]
        if " " not in norm:
            stemmed = indexed.stem_to_indices.get(_simple_stem(norm))
            if stemmed:
                return indexed.entries[stemmed[0]]
        return None
