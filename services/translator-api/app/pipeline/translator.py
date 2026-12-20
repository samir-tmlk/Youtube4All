"""End-to-end SignScore translation orchestrator with deterministic lexical fallback."""

from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict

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
_SECRET_RE = re.compile(
    r"(?i)(bearer\s+[a-z0-9._\-]+|sk-[a-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{12,}|api[_-]?key[=:]\s*\S+)"
)


def sanitize_error_message(message: str, max_length: int = 220) -> str:
    """Strip credentials/secrets and collapse whitespace before exposing upstream errors over SSE."""
    redacted = _SECRET_RE.sub("[REDACTED]", message)
    compact = " ".join(redacted.split())
    if len(compact) > max_length:
        return compact[: max_length - 1].rstrip() + "…"
    return compact
_CONTRACTION_MAP: dict[str, str] = {
    "i'm": "i",
    "i've": "i",
    "i'll": "i",
    "i'd": "i",
    "you're": "you",
    "you've": "you",
    "you'll": "you",
    "we're": "we",
    "we've": "we",
    "we'll": "we",
    "they're": "they",
    "they've": "they",
    "they'll": "they",
    "he's": "he",
    "she's": "she",
    "don't": "not",
    "doesn't": "not",
    "didn't": "not",
    "can't": "not",
    "cannot": "not",
    "won't": "not",
    "isn't": "not",
    "aren't": "not",
    "wasn't": "not",
    "weren't": "not",
    "haven't": "not",
    "hasn't": "not",
    "hadn't": "not",
    "wouldn't": "not",
    "couldn't": "not",
    "shouldn't": "not",
    "wanna": "want",
    "gonna": "go",
}
# Spoken filler/function words dropped in deterministic fallback ONLY if no exact ASL sign exists
_ENGLISH_STOPWORDS = frozenset(
    {
        "a", "an", "the", "to", "of", "in", "on", "at", "for", "by", "as", "if",
        "is", "am", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "doing", "done",
        "has", "had", "having", "will", "would", "could", "should", "might", "must", "shall",
        "this", "that", "these", "those", "it", "its", "it's", "that's", "there's", "here's",
        "what's", "who's", "let's", "and", "or", "but", "nor", "yet", "so", "than", "then",
        "with", "from", "into", "onto", "over", "under", "through", "between", "among", "during",
        "about", "around", "against", "within", "without", "across", "toward", "towards",
        "their", "them", "our", "your", "his", "her", "me", "us", "him",
        "very", "just", "really", "actually", "basically", "literally", "honestly", "obviously",
        "probably", "maybe", "perhaps", "almost", "already", "still", "also", "even", "only",
        "quite", "rather", "pretty", "well", "okay", "ok", "yeah", "yep", "nope", "um", "uh",
        "uhh", "hmm", "gotta", "kind", "sort", "stuff", "thing", "things", "much", "many",
        "any", "every", "other", "another", "though", "although", "while", "which", "ever",
        "too", "off", "gets", "getting", "got",
    }
)
_WH_WORDS = frozenset({"what", "why", "how", "who", "where", "when", "which"})
_NEGATION_WORDS = frozenset({"no", "not", "never", "dont", "don't", "cant", "can't", "cannot", "won't", "none"})


def _lookup_with_stem(retriever: LexicalRetriever, pack_id: str, word: str):
    """Try exact lexicon lookup, contractions, and lightweight English morphological stems."""
    lower = word.lower().strip("'")
    if not lower:
        return None

    direct = retriever.lookup_exact_word(pack_id, lower)
    if direct is not None:
        return direct

    mapped = _CONTRACTION_MAP.get(lower)
    if mapped is not None:
        hit = retriever.lookup_exact_word(pack_id, mapped)
        if hit is not None:
            return hit

    if lower.endswith("'s") and len(lower) > 3:
        hit = retriever.lookup_exact_word(pack_id, lower[:-2])
        if hit is not None:
            return hit

    candidates: list[str] = []
    if len(lower) > 4 and lower.endswith("ies"):
        candidates.append(lower[:-3] + "y")
    if len(lower) > 4 and lower.endswith("es"):
        candidates.append(lower[:-2])
    if len(lower) > 3 and lower.endswith("s") and not lower.endswith("ss"):
        candidates.append(lower[:-1])
    if len(lower) > 4 and lower.endswith("ed"):
        candidates.append(lower[:-2])
        candidates.append(lower[:-1])  # liked -> like
    if len(lower) > 5 and lower.endswith("ing"):
        base = lower[:-3]
        candidates.append(base)
        candidates.append(base + "e")  # making -> make
        if len(base) >= 2 and base[-1] == base[-2]:
            candidates.append(base[:-1])  # running -> run

    for stem in candidates:
        hit = retriever.lookup_exact_word(pack_id, stem)
        if hit is not None:
            return hit
    return None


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
    """Deterministic lexical + conservative fingerspelling translator for resilient offline fallback."""
    clauses: list[LlmClauseDraft] = []

    for clause_text in clauses_hint:
        words = _WORD_RE.findall(clause_text)
        sign_tokens: list[LlmTokenDraft] = []
        fingerspell_candidates: list[str] = []
        tokens: list[LlmTokenDraft] = []
        i = 0
        while i < len(words):
            # Try bigram match first (e.g., "thank you", "see you")
            if i + 1 < len(words):
                bigram_entry = retriever.lookup_exact_word(pack_id, f"{words[i]} {words[i + 1]}")
                if bigram_entry is not None:
                    tok = LlmTokenDraft(
                        kind="sign",
                        sign_id=bigram_entry.sign_id,
                        locus="center",
                        dominant_hand="right",
                    )
                    tokens.append(tok)
                    sign_tokens.append(tok)
                    i += 2
                    continue

            word = words[i]
            lower = word.lower()
            entry = _lookup_with_stem(retriever, pack_id, word)
            if entry is not None:
                locus = "addressee" if entry.sign_id in ("YOU", "HELLO") else (
                    "signer_self" if entry.sign_id == "I" else "center"
                )
                tok = LlmTokenDraft(
                    kind="sign",
                    sign_id=entry.sign_id,
                    locus=locus,
                    dominant_hand="right",
                )
                tokens.append(tok)
                sign_tokens.append(tok)
            elif lower not in _ENGLISH_STOPWORDS:
                cleaned = sanitize_fingerspell_text(word)
                if cleaned and len(cleaned) >= 2:
                    fingerspell_candidates.append(cleaned[:10])
            i += 1

        # Keep fingerspelling restrained: if we already have >= 2 real signs, don't clutter the clause
        # with fingerspelled filler words; otherwise keep at most 1 concise fingerspell keyword.
        if not sign_tokens and fingerspell_candidates:
            # Prefer a short/readable keyword over an ultra-long word
            chosen = min(fingerspell_candidates, key=lambda w: (len(w) > 8, len(w)))
            tokens.append(
                LlmTokenDraft(
                    kind="fingerspell",
                    text=chosen[:10],
                    locus="right_near",
                    dominant_hand="right",
                )
            )
        elif len(sign_tokens) == 1 and fingerspell_candidates:
            short = [w for w in fingerspell_candidates if len(w) <= 8]
            if short:
                tokens.append(
                    LlmTokenDraft(
                        kind="fingerspell",
                        text=short[0],
                        locus="right_near",
                        dominant_hand="right",
                    )
                )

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


class LlmCircuitBreaker:
    """Short-circuits repeated LLM failures per endpoint/model with half-open probing."""

    def __init__(self, *, threshold: int = 2, cooldown_seconds: float = 30.0) -> None:
        self._threshold = max(1, threshold)
        self._cooldown_seconds = max(1.0, cooldown_seconds)
        self._consecutive_failures: dict[str, int] = {}
        self._opened_until: dict[str, float] = {}
        self._proven_healthy: set[str] = set()
        self._last_error: dict[str, tuple[str, str]] = {}

    def is_open(self, endpoint_key: str) -> bool:
        until = self._opened_until.get(endpoint_key)
        if until is None:
            return False
        if time.monotonic() >= until:
            # Half-open: allow one probe attempt
            self._opened_until.pop(endpoint_key, None)
            return False
        return True

    def is_proven_healthy(self, endpoint_key: str) -> bool:
        return endpoint_key in self._proven_healthy and not self.is_open(endpoint_key)

    def has_recent_failure(self, endpoint_key: str) -> bool:
        return self.is_open(endpoint_key) or self._consecutive_failures.get(endpoint_key, 0) > 0

    def last_error(self, endpoint_key: str) -> tuple[str, str] | None:
        return self._last_error.get(endpoint_key)

    def record_success(self, endpoint_key: str) -> None:
        self._consecutive_failures.pop(endpoint_key, None)
        self._opened_until.pop(endpoint_key, None)
        self._last_error.pop(endpoint_key, None)
        self._proven_healthy.add(endpoint_key)

    def record_failure(
        self,
        endpoint_key: str,
        *,
        code: str = "LLM_ERROR",
        message: str = "Upstream LLM unavailable",
    ) -> None:
        self._proven_healthy.discard(endpoint_key)
        self._last_error[endpoint_key] = (code, sanitize_error_message(message))
        count = self._consecutive_failures.get(endpoint_key, 0) + 1
        self._consecutive_failures[endpoint_key] = count
        if count >= self._threshold:
            self._opened_until[endpoint_key] = time.monotonic() + self._cooldown_seconds


class _DraftLruCache:
    """Bounded O(1) LRU cache for untimed LLM SignScore drafts (safe across cue timestamps)."""

    def __init__(self, max_size: int = 512) -> None:
        self._max_size = max(0, max_size)
        self._store: OrderedDict[tuple[str, ...], LlmScoreDraft] = OrderedDict()

    def get(self, key: tuple[str, ...]) -> LlmScoreDraft | None:
        if self._max_size == 0:
            return None
        value = self._store.get(key)
        if value is not None:
            self._store.move_to_end(key)
        return value

    def put(self, key: tuple[str, ...], value: LlmScoreDraft) -> None:
        if self._max_size == 0:
            return
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


class TranslationPipeline:
    """Orchestrates segmentation, retrieval, LLM planning, LRU caching, circuit breaking, and timing."""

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
        self._breaker = LlmCircuitBreaker(
            threshold=settings.llm_breaker_threshold,
            cooldown_seconds=settings.llm_breaker_cooldown_seconds,
        )
        self._draft_cache = _DraftLruCache(max_size=settings.translation_cache_size)
        self._probe_cache: dict[str, tuple[bool, float]] = {}

    def is_llm_reachable(self, endpoint_key: str) -> bool:
        if self._breaker.has_recent_failure(endpoint_key):
            return False
        cached = self._probe_cache.get(endpoint_key)
        if cached is not None and time.monotonic() < cached[1]:
            return cached[0]
        return True

    async def check_llm_reachable(
        self,
        llm_config: ResolvedLlmConfig,
        *,
        probe_ttl_seconds: float = 10.0,
    ) -> bool:
        """Check whether the configured LLM endpoint is actually reachable (cached short probe, X-19)."""
        endpoint_key = self.build_endpoint_key(llm_config)
        if self._breaker.has_recent_failure(endpoint_key):
            return False
        if self._breaker.is_proven_healthy(endpoint_key):
            return True

        now = time.monotonic()
        cached = self._probe_cache.get(endpoint_key)
        if cached is not None and now < cached[1]:
            return cached[0]

        reachable = await self._llm_client.probe_endpoint(llm_config)
        expires = now + max(1.0, probe_ttl_seconds)
        self._probe_cache[endpoint_key] = (reachable, expires)
        return reachable

    def is_llm_proven_healthy(self, endpoint_key: str) -> bool:
        return self._breaker.is_proven_healthy(endpoint_key)

    @property
    def cache_size(self) -> int:
        return len(self._draft_cache)

    @staticmethod
    def build_endpoint_key(llm_config: ResolvedLlmConfig) -> str:
        return f"{llm_config.mode}:{llm_config.base_url}:{llm_config.model}"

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
        score, _ = await self.translate_cue_with_warning(
            cue=cue,
            pack=pack,
            source_language=source_language,
            target_language=target_language,
            llm_config=llm_config,
            next_cue_start_ms=next_cue_start_ms,
        )
        return score

    async def translate_cue_with_warning(
        self,
        *,
        cue: CaptionCue,
        pack: LoadedPack,
        source_language: str,
        target_language: SignLanguageCode,
        llm_config: ResolvedLlmConfig,
        next_cue_start_ms: int | None = None,
    ) -> tuple[SignScore, tuple[str, str] | None]:
        """Translate a cue and also return a sanitized non-fatal (code, message) if fallback ran."""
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
            return (
                align_draft_to_cue(
                    draft=pause_draft,
                    cue=cue,
                    target_language=target_language,
                    entries_by_id=pack.entries_by_id,
                    stroke_durations_by_id=pack.stroke_durations_by_id,
                    next_cue_start_ms=next_cue_start_ms,
                ),
                None,
            )

        clauses_hint = segment_into_clauses(cleaned)
        query_embedding = None
        emb_cfg = self._settings.resolve_embedding_config(llm_config.mode)
        # Only the server mode's vector space is indexed at startup. A mode
        # override must use lexical retrieval, even for equal vector dimensions.
        if (
            emb_cfg.enabled
            and emb_cfg.mode == self._settings.llm_mode
            and self._embedding_client is not None
        ):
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

        endpoint_key = self.build_endpoint_key(llm_config)
        cue_duration_ms = max(200, cue.end_ms - cue.start_ms)
        duration_bucket = str(max(1, round(cue_duration_ms / 1000.0)))
        cache_key = (
            pack.manifest.pack_id,
            pack.content_revision,
            source_language.lower(),
            target_language,
            endpoint_key,
            cleaned.lower(),
            duration_bucket,
        )

        fallback_warning: tuple[str, str] | None = None
        cached_draft = self._draft_cache.get(cache_key)
        if cached_draft is not None:
            draft = cached_draft
        elif self._settings.enable_heuristic_fallback and self._breaker.is_open(endpoint_key):
            fallback_warning = self._breaker.last_error(endpoint_key) or (
                "LLM_CONNECTION_ERROR",
                "Upstream LLM circuit breaker is open; using lexicon fallback.",
            )
            draft = heuristic_translate_draft(
                clauses_hint=clauses_hint,
                pack_id=pack.manifest.pack_id,
                retriever=self._retriever,
            )
        else:
            try:
                draft = await self._llm_client.generate_score_draft(
                    config=llm_config,
                    source_text=cleaned,
                    clauses_hint=clauses_hint,
                    source_language=source_language,
                    target_language=target_language,
                    candidates=candidates,
                    cue_duration_ms=cue_duration_ms,
                )
                self._breaker.record_success(endpoint_key)
                self._probe_cache[endpoint_key] = (True, time.monotonic() + 10.0)
                self._draft_cache.put(cache_key, draft)
            except LlmProviderError as exc:
                safe_msg = sanitize_error_message(exc.message)
                if exc.code in ("LLM_CONNECTION_ERROR", "LLM_TIMEOUT", "LLM_API_ERROR"):
                    self._breaker.record_failure(endpoint_key, code=exc.code, message=safe_msg)
                    self._probe_cache[endpoint_key] = (False, time.monotonic() + 10.0)
                # Never mask explicit missing API key configuration errors in online mode
                if exc.code == "MISSING_API_KEY" or not self._settings.enable_heuristic_fallback:
                    raise
                logger.warning(
                    "LLM failed for cue '%s' (%s: %s); falling back to deterministic lexicon translator",
                    cue.cue_id,
                    exc.code,
                    safe_msg,
                )
                fallback_warning = (exc.code, safe_msg)
                draft = heuristic_translate_draft(
                    clauses_hint=clauses_hint,
                    pack_id=pack.manifest.pack_id,
                    retriever=self._retriever,
                )

        score = align_draft_to_cue(
            draft=draft,
            cue=cue,
            target_language=target_language,
            entries_by_id=pack.entries_by_id,
            stroke_durations_by_id=pack.stroke_durations_by_id,
            next_cue_start_ms=next_cue_start_ms,
        )
        return score, fallback_warning
