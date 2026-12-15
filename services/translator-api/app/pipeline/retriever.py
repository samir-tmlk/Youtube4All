"""Hybrid lexical candidate retriever (BM25 + alias matching, dense-ready for CP2)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sign_dsl import LexiconEntry, PackManifest

_TOKEN_RE = re.compile(r"[a-z0-9']+")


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


@dataclass
class _IndexedPack:
    entries: list[LexiconEntry]
    bm25: BM25Okapi | None
    alias_to_indices: dict[str, list[int]]
    stem_to_indices: dict[str, list[int]]


class LexicalRetriever:
    """Pre-filters candidate signs from a PackManifest before LLM prompting."""

    def __init__(self) -> None:
        self._indices: dict[str, _IndexedPack] = {}

    def index_manifest(self, manifest: PackManifest) -> None:
        entries = list(manifest.signs)
        corpus: list[list[str]] = []
        alias_to_indices: dict[str, list[int]] = {}
        stem_to_indices: dict[str, list[int]] = {}

        for idx, entry in enumerate(entries):
            doc_tokens: list[str] = []
            doc_tokens.extend(_tokenize(entry.gloss))
            for alias in entry.aliases:
                toks = _tokenize(alias)
                doc_tokens.extend(toks)
                normalized_alias = " ".join(toks)
                if normalized_alias:
                    alias_to_indices.setdefault(normalized_alias, []).append(idx)
                for t in toks:
                    stem_to_indices.setdefault(_simple_stem(t), []).append(idx)
            for tag in entry.tags:
                doc_tokens.extend(_tokenize(tag))
            corpus.append(doc_tokens or [entry.sign_id.lower()])

        bm25 = BM25Okapi(corpus) if corpus else None
        self._indices[manifest.pack_id] = _IndexedPack(
            entries=entries,
            bm25=bm25,
            alias_to_indices=alias_to_indices,
            stem_to_indices=stem_to_indices,
        )

    def retrieve(
        self,
        pack_id: str,
        query_text: str,
        *,
        top_k: int = 40,
    ) -> list[LexiconEntry]:
        """Return up to top_k relevant LexiconEntry candidates for query_text."""
        indexed = self._indices.get(pack_id)
        if indexed is None or not indexed.entries:
            return []

        # For small packs (<= top_k), pass the full lexicon so the LLM has 100% recall
        if len(indexed.entries) <= top_k:
            return list(indexed.entries)

        tokens = _tokenize(query_text)
        if not tokens:
            return indexed.entries[:top_k]

        scores = [0.0] * len(indexed.entries)

        if indexed.bm25 is not None:
            bm25_scores = indexed.bm25.get_scores(tokens)
            for i, s in enumerate(bm25_scores):
                scores[i] += float(s)

        # Boost exact token, bigram, and stem matches against aliases
        for i, tok in enumerate(tokens):
            for idx in indexed.alias_to_indices.get(tok, ()):
                scores[idx] += 5.0
            for idx in indexed.stem_to_indices.get(_simple_stem(tok), ()):
                scores[idx] += 2.0
            if i + 1 < len(tokens):
                bigram = f"{tok} {tokens[i + 1]}"
                for idx in indexed.alias_to_indices.get(bigram, ()):
                    scores[idx] += 8.0

        ranked_indices = sorted(
            range(len(indexed.entries)),
            key=lambda i: (-scores[i], indexed.entries[i].sign_id),
        )
        return [indexed.entries[i] for i in ranked_indices[:top_k]]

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
