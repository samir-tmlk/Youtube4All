/**
 * Mock Translator — a backend-free stand-in for `POST /v1/translate/stream`.
 *
 * - The golden request cue returns the golden `SignScore` fixture verbatim.
 * - Any other cue is glossified with simple, deterministic rules against the
 *   fixture pack manifest: articles/copulas are dropped, known aliases become
 *   `sign` tokens, everything else is fingerspelled, punctuation and negation
 *   drive non-manual markers. Output always honors the contract's timing
 *   invariants and validates against `sign_score.schema.json`.
 */

import type {
  CaptionCue,
  NonManualMarkers,
  PackManifest,
  SignClause,
  SignScore,
  SignToken,
  SpatialLocus,
  SseDonePayload,
  TranslateStreamRequest,
} from "@youtube4all/sign-dsl";
import type { TranslateHandlers } from "../api/translatorClient";
import { FIXTURE_MANIFEST, FIXTURE_REQUEST, FIXTURE_SCORE } from "./fixtures";

const STOPWORDS = new Set([
  "a", "an", "the", "to", "of", "is", "are", "am", "be", "been", "being",
  "was", "were", "do", "does", "did", "will", "shall", "uh", "um",
]);
const NEGATIONS = new Set(["not", "no", "never", "cannot", "nobody", "nothing", "none"]);
const WH_WORDS = new Set(["who", "what", "where", "when", "why", "how", "which"]);
const SELF_WORDS = new Set(["i", "me", "my", "mine", "myself"]);
const ADDRESSEE_WORDS = new Set(["you", "your", "yours", "yourself"]);

export const TOKEN_GAP_MS = 50;
const LETTER_MS = 200;
const FINGERSPELL_OVERHEAD_MS = 150;
const MAX_FINGERSPELL_CHARS = 48;

interface Item {
  kind: "sign" | "fingerspell";
  value: string;
  nominal: number;
  locus: SpatialLocus;
}

interface Sentence {
  items: Item[];
  nm: NonManualMarkers;
}

function buildAliasIndex(manifest: PackManifest): Map<string, string> {
  const idx = new Map<string, string>();
  for (const s of manifest.signs) {
    idx.set(s.gloss.toLowerCase(), s.sign_id);
    for (const a of s.aliases) idx.set(a.toLowerCase().trim(), s.sign_id);
  }
  return idx;
}

function nonManualFor(text: string, words: string[], negation: boolean): NonManualMarkers {
  const trimmed = text.trim();
  const base: NonManualMarkers = {
    sentence_type: "statement",
    eyebrows: "neutral",
    head_motion: negation ? "shake" : "neutral",
    negation,
    intensity: 0.7,
    mouth_morpheme: "neutral",
  };
  if (trimmed.endsWith("?")) {
    if (words.length > 0 && WH_WORDS.has(words[0]!)) {
      return { ...base, sentence_type: "wh_question", eyebrows: "furrowed", head_motion: negation ? "shake" : "tilt_side", intensity: 0.8 };
    }
    return { ...base, sentence_type: "polar_question", eyebrows: "raised", head_motion: negation ? "shake" : "tilt_forward", intensity: 0.8 };
  }
  if (trimmed.endsWith("!")) {
    return { ...base, sentence_type: "exclamation", eyebrows: "raised", head_motion: negation ? "shake" : "nod" };
  }
  return base;
}

function splitSentences(text: string): string[] {
  return text
    .replace(/\[[^\]]*\]|\([^)]*\)|♪/g, " ")
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function analyzeSentence(text: string, aliases: Map<string, string>, manifest: PackManifest): Sentence {
  const words = (text.toLowerCase().match(/[\p{L}\p{N}']+/gu) ?? []).map((w) => w.replace(/^'+|'+$/g, ""));
  const items: Item[] = [];
  let negation = false;
  for (let i = 0; i < words.length; ) {
    // Greedy multi-word alias match ("would like").
    let matched = false;
    for (let n = Math.min(3, words.length - i); n >= 1; n--) {
      const phrase = words.slice(i, i + n).join(" ");
      const signId = aliases.get(phrase);
      if (signId) {
        const entry = manifest.signs.find((s) => s.sign_id === signId);
        items.push({
          kind: "sign",
          value: signId,
          nominal: entry?.duration_ms ?? 600,
          locus: ADDRESSEE_WORDS.has(phrase) ? "addressee" : SELF_WORDS.has(phrase) ? "signer_self" : "center",
        });
        i += n;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    const w = words[i]!;
    i++;
    if (NEGATIONS.has(w) || w.endsWith("n't")) {
      negation = true;
      const stem = w.endsWith("n't") ? w.slice(0, -3) : "";
      if (!stem || STOPWORDS.has(stem) || ["ca", "wo", "do", "does", "did"].includes(stem)) continue;
    }
    if (STOPWORDS.has(w)) continue;
    const letters = w.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, MAX_FINGERSPELL_CHARS);
    if (!letters) continue;
    items.push({
      kind: "fingerspell",
      value: letters,
      nominal: letters.length * LETTER_MS + FINGERSPELL_OVERHEAD_MS,
      locus: "right_near",
    });
  }
  return { items, nm: nonManualFor(text, words, negation) };
}

/** Deterministically glossifies one caption cue into a contract-valid SignScore. */
export function glossifyCue(
  cue: CaptionCue,
  manifest: PackManifest = FIXTURE_MANIFEST,
  language: SignScore["language"] = "ASL",
): SignScore {
  const aliases = buildAliasIndex(manifest);
  const sentences = splitSentences(cue.text)
    .map((s) => analyzeSentence(s, aliases, manifest))
    .filter((s) => s.items.length > 0);

  const cueStart = Math.round(cue.start_ms);
  const cueEnd = Math.max(cueStart + 1, Math.round(cue.end_ms));
  const window = cueEnd - cueStart;

  // Drop trailing items until everything fits at <= 2x speed (speed_scale bound).
  const all = sentences.flatMap((s) => s.items);
  const fits = (n: number) => {
    const items = all.slice(0, n);
    const nominal = items.reduce((a, it) => a + it.nominal, 0);
    return nominal / 2 + TOKEN_GAP_MS * Math.max(0, n - 1) <= window;
  };
  let keep = all.length;
  while (keep > 1 && !fits(keep)) keep--;

  const kept = all.slice(0, keep);
  const nominalSum = kept.reduce((a, it) => a + it.nominal, 0);
  const avail = Math.max(1, window - TOKEN_GAP_MS * Math.max(0, kept.length - 1));
  const scale = nominalSum > 0 ? Math.min(1, avail / nominalSum) : 1;

  const clauses: SignClause[] = [];
  let cursor = cueStart;
  let consumed = 0;
  for (const sentence of sentences) {
    const tokens: SignToken[] = [];
    for (const it of sentence.items) {
      if (consumed >= keep || cursor >= cueEnd) break;
      consumed++;
      const isLast = consumed === keep;
      const start = Math.min(cursor, cueEnd - 1);
      let end = Math.round(start + Math.max(1, it.nominal * scale));
      if (isLast || end > cueEnd) end = Math.min(cueEnd, Math.max(end, start + 1));
      end = Math.min(end, cueEnd);
      if (end <= start) continue;
      const speed = Math.min(2, Math.max(0.5, it.nominal / (end - start)));
      const common = {
        start_ms: start,
        end_ms: end,
        locus: it.locus,
        dominant_hand: "right" as const,
        speed_scale: Math.round(speed * 100) / 100,
      };
      tokens.push(it.kind === "sign" ? { kind: "sign", sign_id: it.value, ...common } : { kind: "fingerspell", text: it.value, ...common });
      cursor = end + TOKEN_GAP_MS;
    }
    if (tokens.length > 0) clauses.push({ non_manual: sentence.nm, tokens });
  }

  if (clauses.length === 0) {
    clauses.push({
      non_manual: nonManualFor("", [], false),
      tokens: [{ kind: "pause", start_ms: cueStart, end_ms: cueEnd, locus: "center", dominant_hand: "right" }],
    });
  }

  return {
    version: "1.0",
    language,
    cue_id: cue.cue_id,
    cue_start_ms: cueStart,
    cue_end_ms: cueEnd,
    source_text: cue.text,
    clauses,
  };
}

function isGoldenCue(cue: CaptionCue): boolean {
  const g = FIXTURE_REQUEST.cues[0];
  return !!g && cue.text === g.text && cue.start_ms === g.start_ms && cue.end_ms === g.end_ms;
}

/** Translates one cue the way the mock backend would. */
export function mockTranslateCue(cue: CaptionCue, request: Pick<TranslateStreamRequest, "target_language">): SignScore {
  if (isGoldenCue(cue)) {
    return { ...structuredClone(FIXTURE_SCORE), cue_id: cue.cue_id };
  }
  return glossifyCue(cue, FIXTURE_MANIFEST, request.target_language);
}

export interface MockStreamOptions {
  /** Simulated per-cue latency (ms). */
  latencyMs?: number;
  signal?: AbortSignal;
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException("Aborted", "AbortError"));
    const id = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(id);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true },
    );
  });
}

/** Mock equivalent of `streamTranslate()` with identical handler semantics. */
export async function mockStreamTranslate(
  request: TranslateStreamRequest,
  handlers: TranslateHandlers,
  opts: MockStreamOptions = {},
): Promise<SseDonePayload> {
  const started = Date.now();
  let translated = 0;
  let errors = 0;
  for (const cue of [...request.cues].sort((a, b) => a.start_ms - b.start_ms)) {
    await delay(opts.latencyMs ?? 40, opts.signal);
    if (request.pack_id !== FIXTURE_MANIFEST.pack_id) {
      errors++;
      handlers.onError?.({ cue_id: cue.cue_id, code: "UNKNOWN_PACK", message: `Mock mode only serves '${FIXTURE_MANIFEST.pack_id}'` });
      continue;
    }
    handlers.onScore(mockTranslateCue(cue, request));
    translated++;
  }
  const done: SseDonePayload = { translated_count: translated, error_count: errors, elapsed_ms: Date.now() - started };
  handlers.onDone?.(done);
  return done;
}
