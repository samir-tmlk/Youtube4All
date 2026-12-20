"""Clause-level grammatical segmentation for YouTube caption cues."""

from __future__ import annotations

import re

_WHITESPACE_RE = re.compile(r"\s+")
# Split on terminal punctuation while keeping the punctuation attached to the clause
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# Clean YouTube auto-caption noise such as [Music], (Applause), ♪
_CAPTION_NOISE_RE = re.compile(r"(\[[^\]]+\]|\([^)]+\)|♪[^♪]*♪|♪)")
# Drop spoken hesitation fillers ("um", "uh", "hmm") inside sentences so they are never fingerspelled (X-26)
_VOCAL_FILLER_RE = re.compile(r"\b(?:um+|uh+|hmm+)\b(?:,\s*|\s*-\s*)?", re.IGNORECASE)
_ORPHAN_COMMA_RE = re.compile(r"(?:^\s*[,;:\-]+\s*|\s+,(?=\s|$)|,\s*(?=[.!?]))")


def clean_caption_text(text: str) -> str:
    """Remove non-speech caption annotations, drop vocal fillers, and collapse whitespace."""
    cleaned = _CAPTION_NOISE_RE.sub(" ", text)
    cleaned = _VOCAL_FILLER_RE.sub(" ", cleaned)
    cleaned = _ORPHAN_COMMA_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not any(ch.isalnum() for ch in cleaned):
        return ""
    return cleaned


def segment_into_clauses(text: str) -> list[str]:
    """Split caption text into grammatical clauses suitable for non-manual scoping."""
    cleaned = clean_caption_text(text)
    if not cleaned:
        return []

    raw_parts = _SENTENCE_SPLIT_RE.split(cleaned)
    clauses: list[str] = []
    for part in raw_parts:
        stripped = part.strip()
        if not stripped:
            continue
        # Further split long clauses around strong coordinating conjunctions if > 10 words
        words = stripped.split()
        if len(words) > 10:
            subparts = re.split(r",\s+(?=(?:but|because|however|although|so)\b)", stripped, flags=re.IGNORECASE)
            clauses.extend(s.strip() for s in subparts if s.strip())
        else:
            clauses.append(stripped)

    return clauses
