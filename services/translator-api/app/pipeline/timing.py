"""Deterministic timing aligner and schema-safety sanitizer for SignScore outputs.

Enforces docs/API_CONTRACT.md invariants:
1. Every token with kind == 'sign' MUST reference a sign_id present in the active PackManifest.
   Unknown sign_ids are automatically converted into 'fingerspell' tokens.
2. Every token satisfies cue_start_ms <= start_ms < end_ms <= effective_end_ms
   (where effective_end_ms <= cue_end_ms + 400ms and never overlaps next_cue_start_ms).
3. Tokens across all clauses in a cue are strictly ordered and non-overlapping.
"""

from __future__ import annotations

import re

from sign_dsl import (
    CaptionCue,
    LexiconEntry,
    NonManualMarkers,
    SignClause,
    SignLanguageCode,
    SignScore,
    SignToken,
)

from app.providers.llm_client import LlmScoreDraft, LlmTokenDraft

_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_FILLER_FINGERSPELL_RE = re.compile(r"^(?:UM+|UH+|HMM+)$")
_MIN_TOKEN_MS = 120
_MIN_SIGN_BUDGET_MS = 420
_DEFAULT_GAP_MS = 65
_DEFAULT_PAUSE_MS = 220
_MS_PER_FINGERSPELL_CHAR = 300
_MAX_OVERRUN_MS = 400
# Comfortable signing compression ceiling before pruning redundant/overcrowded tokens
_MAX_COMFORTABLE_SPEED = 1.35
# Slowest stretch allowed on long cues (matches extension pacing.ts MAX_STRETCH = 1.15, X-26)
_MAX_STRETCH_FACTOR = 1.15

# Low-information function/filler signs dropped BEFORE content words when a cue is overcrowded (X-22)
_FUNCTION_SIGN_IDS: frozenset[str] = frozenset(
    {
        "AND", "FOR", "THE", "A", "AN", "TO", "OF", "IN", "ON", "AT", "WITH",
        "THAT", "THIS", "THESE", "THOSE", "IS", "ARE", "WAS", "WERE", "BE",
        "BEEN", "OR", "BUT", "SO", "THEN", "IF", "AS", "BY", "FROM", "ABOUT",
        "ALSO", "VERY", "JUST", "REALLY", "WELL", "OKAY", "MAYBE", "STILL",
        "EVEN", "ONLY", "TOO", "INTO", "OVER",
    }
)


def _prune_overcrowded_clauses(
    clauses: list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]],
    *,
    budget_ms: int,
) -> list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]]:
    """Keep signing readable by pruning excess tokens when a cue is too dense for its time window.

    Priority order (X-22):
    1. Drop excess fingerspell tokens (longest first), preserving a single intentional proper noun.
    2. Drop function/filler signs (`AND`, `FOR`, `THE`, ...) before content words.
    3. Drop duplicate repeated signs within the same cue (keeping the first occurrence).
    4. Last resort: trim from the end of the longest clause only if still overcrowded (>3 tokens).
    5. Always retains at least one token per clause (and at least one clause overall).
    """
    max_natural_ms = int(budget_ms * _MAX_COMFORTABLE_SPEED)

    def _total_dur(items: list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]]) -> int:
        tok_durs = [dur for _, toks in items for _, dur in toks]
        return sum(tok_durs) + _DEFAULT_GAP_MS * max(0, len(tok_durs) - 1)

    def _total_count(items: list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]]) -> int:
        return sum(len(toks) for _, toks in items)

    working = [(nm, list(toks)) for nm, toks in clauses]

    # Pass 1: drop excess fingerspell tokens (longest first) whenever overcrowded AND either
    # multiple fingerspells exist or total tokens > 3 (preserves a single intentional proper noun).
    while _total_dur(working) > max_natural_ms:
        fs_candidates: list[tuple[int, int, int]] = []  # (dur, clause_idx, tok_idx)
        for ci, (_, toks) in enumerate(working):
            for ti, (tok, dur) in enumerate(toks):
                if tok.kind == "fingerspell":
                    fs_candidates.append((dur, ci, ti))
        if not fs_candidates:
            break
        if len(fs_candidates) <= 1 and _total_count(working) <= 3:
            break
        fs_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2]))
        _, ci, ti = fs_candidates[0]
        if len(working[ci][1]) > 1 or len(working) > 1:
            working[ci][1].pop(ti)
            if not working[ci][1]:
                working.pop(ci)
        else:
            break

    # Pass 2 (X-22): drop function/filler signs first so content words (verbs/nouns) survive
    while _total_dur(working) > max_natural_ms and _total_count(working) > 2:
        func_candidates: list[tuple[int, int, int]] = []  # (dur, clause_idx, tok_idx)
        for ci, (_, toks) in enumerate(working):
            if len(toks) <= 1 and len(working) <= 1:
                continue
            for ti, (tok, dur) in enumerate(toks):
                if tok.kind == "sign" and (tok.sign_id or "").upper() in _FUNCTION_SIGN_IDS:
                    func_candidates.append((dur, ci, ti))
        if not func_candidates:
            break
        func_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2]))
        _, ci, ti = func_candidates[0]
        if len(working[ci][1]) > 1 or len(working) > 1:
            working[ci][1].pop(ti)
            if not working[ci][1]:
                working.pop(ci)
        else:
            break

    # Pass 3 (X-22): drop duplicate repeated sign IDs within the cue (keep first occurrence)
    while _total_dur(working) > max_natural_ms and _total_count(working) > 3:
        seen_ids: set[str] = set()
        dup_pos: tuple[int, int] | None = None
        for ci, (_, toks) in enumerate(working):
            for ti, (tok, _) in enumerate(toks):
                if tok.kind == "sign" and tok.sign_id:
                    sid = tok.sign_id.upper()
                    if sid in seen_ids and (len(toks) > 1 or len(working) > 1):
                        dup_pos = (ci, ti)
                    else:
                        seen_ids.add(sid)
        if dup_pos is None:
            break
        ci, ti = dup_pos
        working[ci][1].pop(ti)
        if not working[ci][1]:
            working.pop(ci)

    # Pass 4: if still overcrowded (>3 tokens), trim excess tokens from the end of longest clauses
    while _total_dur(working) > max_natural_ms and _total_count(working) > 3:
        removable_clauses = [ci for ci, (_, toks) in enumerate(working) if len(toks) > 1]
        if removable_clauses:
            ci = max(removable_clauses, key=lambda idx: len(working[idx][1]))
            working[ci][1].pop()
        else:
            break

    return working


def sanitize_fingerspell_text(raw: str) -> str:
    """Normalize fingerspell text to uppercase alphanumeric characters (1..48 chars)."""
    cleaned = _ALNUM_RE.sub("", raw.upper())
    return cleaned[:48]


def _normalize_draft_token(
    tok: LlmTokenDraft,
    entries_by_id: dict[str, LexiconEntry],
    stroke_durations_by_id: dict[str, int] | None = None,
) -> tuple[LlmTokenDraft, int] | None:
    """Sanitize a single draft token and estimate its natural played duration in ms (stroke length, X-22)."""
    if tok.kind == "sign":
        norm_id = (tok.sign_id or "").strip().upper().replace("-", "_").replace(" ", "_")
        if norm_id in entries_by_id:
            entry = entries_by_id[norm_id]
            clean_tok = LlmTokenDraft(
                kind="sign",
                sign_id=entry.sign_id,
                text=None,
                locus=tok.locus,
                dominant_hand=tok.dominant_hand,
            )
            natural_dur = (
                stroke_durations_by_id.get(norm_id, entry.duration_ms)
                if stroke_durations_by_id is not None
                else entry.duration_ms
            )
            return clean_tok, max(_MIN_SIGN_BUDGET_MS, natural_dur)
        # Demote unknown/hallucinated sign_id to fingerspelling (never fingerspell vocal fillers)
        fallback_text = sanitize_fingerspell_text(tok.text or norm_id.replace("_", ""))
        if not fallback_text or _FILLER_FINGERSPELL_RE.match(fallback_text):
            return None
        clean_tok = LlmTokenDraft(
            kind="fingerspell",
            sign_id=None,
            text=fallback_text,
            locus=tok.locus,
            dominant_hand=tok.dominant_hand,
        )
        return clean_tok, max(300, len(fallback_text) * _MS_PER_FINGERSPELL_CHAR)

    if tok.kind == "fingerspell":
        cleaned = sanitize_fingerspell_text(tok.text or tok.sign_id or "")
        if not cleaned or _FILLER_FINGERSPELL_RE.match(cleaned):
            return None
        clean_tok = LlmTokenDraft(
            kind="fingerspell",
            sign_id=None,
            text=cleaned,
            locus=tok.locus,
            dominant_hand=tok.dominant_hand,
        )
        return clean_tok, max(300, len(cleaned) * _MS_PER_FINGERSPELL_CHAR)

    # kind == "pause"
    return (
        LlmTokenDraft(
            kind="pause",
            sign_id=None,
            text=None,
            locus=tok.locus,
            dominant_hand=tok.dominant_hand,
        ),
        _DEFAULT_PAUSE_MS,
    )


def align_draft_to_cue(
    *,
    draft: LlmScoreDraft,
    cue: CaptionCue,
    target_language: SignLanguageCode,
    entries_by_id: dict[str, LexiconEntry],
    stroke_durations_by_id: dict[str, int] | None = None,
    next_cue_start_ms: int | None = None,
) -> SignScore:
    """Convert an untimed LlmScoreDraft into a contract-valid, time-aligned SignScore."""
    cue_start = cue.start_ms
    cue_end = max(cue.end_ms, cue_start + _MIN_TOKEN_MS)

    # Allow slight natural overflow up to +400ms only if it doesn't overlap the next cue
    max_end = cue_end + _MAX_OVERRUN_MS
    if next_cue_start_ms is not None:
        max_end = min(max_end, max(cue_end, next_cue_start_ms))

    # 1. Sanitize tokens across clauses
    sanitized_clauses: list[tuple[NonManualMarkers, list[tuple[LlmTokenDraft, int]]]] = []
    for clause in draft.clauses:
        clean_tokens: list[tuple[LlmTokenDraft, int]] = []
        for raw_tok in clause.tokens:
            norm = _normalize_draft_token(raw_tok, entries_by_id, stroke_durations_by_id)
            if norm is not None:
                clean_tokens.append(norm)
        if clean_tokens:
            sanitized_clauses.append((clause.non_manual, clean_tokens))

    # Ensure at least one valid clause/token even for punctuation-only cues
    if not sanitized_clauses:
        fallback_word = sanitize_fingerspell_text(cue.text)
        if fallback_word:
            fallback_tok = (
                LlmTokenDraft(kind="fingerspell", text=fallback_word[:16], locus="center"),
                max(300, len(fallback_word[:16]) * _MS_PER_FINGERSPELL_CHAR),
            )
        else:
            fallback_tok = (
                LlmTokenDraft(kind="pause", locus="center"),
                cue_end - cue_start,
            )
        sanitized_clauses.append((NonManualMarkers(), [fallback_tok]))

    # 2. Compute comfortable pacing budget & prune overcrowded cues so signing stays readable
    cue_window_ms = cue_end - cue_start
    max_available_ms = max(cue_window_ms, max_end - cue_start)
    sanitized_clauses = _prune_overcrowded_clauses(
        sanitized_clauses,
        budget_ms=max_available_ms,
    )

    flat_durations = [dur for _, toks in sanitized_clauses for _, dur in toks]
    token_count = len(flat_durations)
    total_natural_ms = sum(flat_durations)
    has_non_pause = any(
        tok.kind != "pause" for _, toks in sanitized_clauses for tok, _ in toks
    )
    est_gaps_ms = _DEFAULT_GAP_MS * max(0, token_count - 1)
    max_stretched_ms = round(total_natural_ms * _MAX_STRETCH_FACTOR) + est_gaps_ms

    # Extend up to max_end when speech is tight; on long cues, cap stretch at 1.15x natural length
    # and keep tokens at the start of the cue so the avatar returns calmly to rest (X-26).
    if total_natural_ms > cue_window_ms and max_end > cue_end:
        available_end = min(max_end, cue_start + total_natural_ms)
    elif has_non_pause and cue_window_ms > max_stretched_ms:
        available_end = max(cue_start + token_count, cue_start + max_stretched_ms)
    else:
        available_end = cue_end

    available_ms = max(1, available_end - cue_start)
    gap_ms = _DEFAULT_GAP_MS if available_ms >= token_count * (_MIN_TOKEN_MS + _DEFAULT_GAP_MS) else 0
    total_gaps_ms = gap_ms * max(0, token_count - 1)
    usable_ms = max(token_count, available_ms - total_gaps_ms)

    # 3. Assign non-overlapping proportional intervals + realistic speed_scale
    scale = usable_ms / max(1, total_natural_ms)
    cursor_ms = cue_start
    built_clauses: list[SignClause] = []
    remaining_tokens = token_count

    for non_manual, clause_toks in sanitized_clauses:
        timed_tokens: list[SignToken] = []
        for draft_tok, natural_dur in clause_toks:
            remaining_tokens -= 1
            if remaining_tokens == 0:
                end_ms = max(cursor_ms + 1, available_end)
            else:
                alloc = max(1, round(natural_dur * scale))
                # Guarantee at least 1ms for every remaining token + gaps
                latest_allowed_end = available_end - remaining_tokens * (1 + gap_ms)
                end_ms = min(latest_allowed_end, cursor_ms + alloc)
                end_ms = max(cursor_ms + 1, end_ms)

            actual_dur = end_ms - cursor_ms
            speed_scale = round(min(2.0, max(0.5, natural_dur / max(1, actual_dur))), 2)

            timed_tokens.append(
                SignToken(
                    kind=draft_tok.kind,
                    sign_id=draft_tok.sign_id if draft_tok.kind == "sign" else None,
                    text=draft_tok.text if draft_tok.kind == "fingerspell" else None,
                    start_ms=cursor_ms,
                    end_ms=end_ms,
                    locus=draft_tok.locus,
                    dominant_hand=draft_tok.dominant_hand,
                    speed_scale=speed_scale,
                )
            )
            cursor_ms = min(available_end, end_ms + gap_ms)

        built_clauses.append(SignClause(non_manual=non_manual, tokens=timed_tokens))

    effective_cue_end = max(cue_end, built_clauses[-1].tokens[-1].end_ms)
    return SignScore(
        version="1.0",
        language=target_language,
        cue_id=cue.cue_id,
        cue_start_ms=cue_start,
        cue_end_ms=effective_cue_end,
        source_text=cue.text,
        clauses=built_clauses,
    )
