"""End-to-end SignScore translation orchestrator with deterministic lexical fallback."""

from __future__ import annotations

import logging
import re

from sign_dsl import (
    CaptionCue,
    NonManualMarkers,
    SignLanguageCode,
    SignScore,
)

from app.config import ResolvedLlmConfig, Settings
from app.packs.registry import LoadedPack
from app.pipeline.retriever import LexicalRetriever
from app.pipeline.segmenter import clean_caption_text, segment_into_clauses
from app.pipeline.timing import align_draft_to_cue, sanitize_fingerspell_text
from app.providers.embeddings_client import OpenAICompatEmbeddingClient
from app.providers.llm_client import (
    LlmClauseDraft,
    LlmProviderError,
    LlmScoreDraft,
    LlmTokenDraft,
    OpenAICompatLlmClient,
)

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "this",
        "that",
        "it",
        "and",
        "or",
        "so",
        "very",
        "just",
    }
)
_WH_WORDS = frozenset({"what", "why", "how", "who", "where", "when", "which"})
_NEGATION_WORDS = frozenset({"no", "not", "never", "dont", "don't", "cant", "can't", "cannot", "won't", "none"})


def _infer_non_manual(clause_text: str) -> NonManualMarkers:
    lower = clause_text.lower().strip()
    words = _WORD_RE.findall(lower)
    has_negation = any(w in _NEGATION_WORDS for w in words)

    if lower.endswith("?"):
        if any(w in _WH_WORDS for w in words):
            return NonManualMarkers(
                sentence_type="wh_question",
                eyebrows="furrowed",
                head_motion="shake" if has_negation else "tilt_forward",
                negation=has_negation,
                intensity=0.75,
            )
        return NonManualMarkers(
            sentence_type="polar_question",
            eyebrows="raised",
            head_motion="shake" if has_negation else "tilt_forward",
            negation=has_negation,
            intensity=0.75,
        )

    if lower.endswith("!"):
        return NonManualMarkers(
            sentence_type="exclamation",
            eyebrows="raised",
            head_motion="shake" if has_negation else "nod",
            negation=has_negation,
            intensity=0.8,
        )

    return NonManualMarkers(
        sentence_type="statement",
        eyebrows="furrowed" if has_negation else "neutral",
        head_motion="shake" if has_negation else "neutral",
        negation=has_negation,
        intensity=0.55 if has_negation else 0.5,
    )


def heuristic_translate_draft(
    *,
    clauses_hint: list[str],
    pack_id: str,
    retriever: LexicalRetriever,
) -> LlmScoreDraft:
    """Deterministic lexical + fingerspelling translator used as resilient offline fallback."""
    clauses: list[LlmClauseDraft] = []

    for clause_text in clauses_hint:
        words = _WORD_RE.findall(clause_text)
        tokens: list[LlmTokenDraft] = []
        i = 0
        while i < len(words):
            # Try bigram match first (e.g., "thank you", "see you")
            if i + 1 < len(words):
                bigram_entry = retriever.lookup_exact_word(pack_id, f"{words[i]} {words[i + 1]}")
                if bigram_entry is not None:
                    tokens.append(
                        LlmTokenDraft(
                            kind="sign",
                            sign_id=bigram_entry.sign_id,
                            locus="center",
                            dominant_hand="right",
                        )
                    )
                    i += 2
                    continue

            word = words[i]
            lower = word.lower()
            entry = retriever.lookup_exact_word(pack_id, lower)
            if entry is not None:
                locus = "addressee" if entry.sign_id in ("YOU", "HELLO") else (
                    "signer_self" if entry.sign_id == "I" else "center"
                )
                tokens.append(
                    LlmTokenDraft(
                        kind="sign",
                        sign_id=entry.sign_id,
                        locus=locus,
                        dominant_hand="right",
                    )
                )
            elif lower not in _ENGLISH_STOPWORDS:
                cleaned = sanitize_fingerspell_text(word)
                if cleaned:
                    tokens.append(
                        LlmTokenDraft(
                            kind="fingerspell",
                            text=cleaned[:16],
                            locus="right_near",
                            dominant_hand="right",
                        )
                    )
            i += 1

        if not tokens:
            tokens.append(LlmTokenDraft(kind="pause", locus="center"))

        clauses.append(
            LlmClauseDraft(
                non_manual=_infer_non_manual(clause_text),
                tokens=tokens,
            )
        )

    if not clauses:
        clauses.append(
            LlmClauseDraft(
                non_manual=NonManualMarkers(),
                tokens=[LlmTokenDraft(kind="pause", locus="center")],
            )
        )

    return LlmScoreDraft(clauses=clauses)


class TranslationPipeline:
    """Orchestrates segmentation, retrieval, LLM planning, and timing alignment."""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: LexicalRetriever,
        llm_client: OpenAICompatLlmClient,
        embedding_client: OpenAICompatEmbeddingClient | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._llm_client = llm_client
        self._embedding_client = embedding_client

    async def translate_cue(
        self,
        *,
        cue: CaptionCue,
        pack: LoadedPack,
        source_language: str,
        target_language: SignLanguageCode,
        llm_config: ResolvedLlmConfig,
        next_cue_start_ms: int | None = None,
    ) -> SignScore:
        cleaned = clean_caption_text(cue.text)
        if not cleaned:
            pause_draft = LlmScoreDraft(
                clauses=[
                    LlmClauseDraft(
                        non_manual=NonManualMarkers(),
                        tokens=[LlmTokenDraft(kind="pause", locus="center")],
                    )
                ]
            )
            return align_draft_to_cue(
                draft=pause_draft,
                cue=cue,
                target_language=target_language,
                entries_by_id=pack.entries_by_id,
                next_cue_start_ms=next_cue_start_ms,
            )

        clauses_hint = segment_into_clauses(cleaned)
        query_embedding = None
        emb_cfg = self._settings.resolve_embedding_config()
        if emb_cfg.enabled and self._embedding_client is not None:
            query_embedding = await self._embedding_client.embed_query(
                config=emb_cfg,
                text=cleaned,
            )
        candidates = self._retriever.retrieve(
            pack.manifest.pack_id,
            cleaned,
            top_k=40,
            query_embedding=query_embedding,
        )

        try:
            draft = await self._llm_client.generate_score_draft(
                config=llm_config,
                source_text=cleaned,
                clauses_hint=clauses_hint,
                source_language=source_language,
                target_language=target_language,
                candidates=candidates,
            )
        except LlmProviderError as exc:
            # Never mask explicit missing API key configuration errors in online mode
            if exc.code == "MISSING_API_KEY" or not self._settings.enable_heuristic_fallback:
                raise
            logger.warning(
                "LLM failed for cue '%s' (%s: %s); falling back to deterministic lexicon translator",
                cue.cue_id,
                exc.code,
                exc.message,
            )
            draft = heuristic_translate_draft(
                clauses_hint=clauses_hint,
                pack_id=pack.manifest.pack_id,
                retriever=self._retriever,
            )

        return align_draft_to_cue(
            draft=draft,
            cue=cue,
            target_language=target_language,
            entries_by_id=pack.entries_by_id,
            next_cue_start_ms=next_cue_start_ms,
        )
