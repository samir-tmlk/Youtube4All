/** Human-readable view of a backend health check (popup + side panel). */

import type { HealthResult, LlmTestResult } from "../messaging";

export type Tone = "ok" | "warn" | "error" | "";

export interface HealthView {
  text: string;
  tone: Tone;
  /** Label/value pairs for detailed displays. */
  details: Array<[string, string]>;
  /** LLM reachability (Sign DSL v1.1, optional): null when the backend does not report it. */
  llmReachable: boolean | null;
}

export function describeHealth(res: HealthResult): HealthView {
  if (!res.ok) {
    return { text: `${res.mode} · offline: ${res.error}`, tone: "error", details: [["Error", res.error]], llmReachable: null };
  }
  const h = res.health;
  if (!h) return { text: `${res.mode} · no health data`, tone: "warn", details: [], llmReachable: null };
  const reachable = typeof h.llm_reachable === "boolean" ? h.llm_reachable : null;
  const details: Array<[string, string]> = [
    ["Source", res.mode],
    ["Status", h.status],
    ["API version", h.version],
    ["LLM mode", h.llm_mode],
    ["Model", h.active_model],
    ["LLM reachable", reachable === null ? "not reported" : reachable ? "yes" : "no — lexicon fallback"],
    ["Default pack", h.default_pack_id],
    ["Packs", h.available_packs.join(", ")],
  ];
  let text = `${res.mode}: ${h.llm_mode} · ${h.active_model}`;
  let tone: Tone = h.status === "ok" ? "ok" : "warn";
  if (reachable === false) {
    text += " · LLM unreachable (lexicon fallback)";
    tone = "warn";
  }
  return { text, tone, details, llmReachable: reachable };
}

/** One-line view of a "Test LLM" probe result. */
export function describeLlmTest(res: LlmTestResult): { text: string; tone: Tone } {
  if (!res.ok) return { text: `Error: ${res.error}`, tone: "error" };
  const r = res.report;
  if (r.ok) return { text: `✓ ${r.summary} (${(r.elapsedMs / 1000).toFixed(1)} s)`, tone: "ok" };
  return { text: `✗ ${r.summary}`, tone: "error" };
}
