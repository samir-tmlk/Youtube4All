/**
 * Quick-fill presets for the BYOK / LLM override settings (OpenAI-compatible
 * endpoints the Translator API can call). A preset only fills the mode, base
 * URL and model; the API key is never touched. Model ids drift (providers
 * retire them), so every field stays editable and the "Test LLM" probe
 * reports a model the provider rejects.
 */

import type { LlmOverrides } from "./api/translatorClient";

export interface LlmPreset {
  id: string;
  label: string;
  mode: "local" | "online";
  baseUrl: string;
  model: string;
  /** Whether the provider needs an API key. */
  needsKey: boolean;
}

export const LLM_PRESETS: readonly LlmPreset[] = [
  {
    id: "gemini",
    label: "Google Gemini (OpenAI-compatible)",
    mode: "online",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    model: "gemini-3.5-flash-lite",
    needsKey: true,
  },
  { id: "openai", label: "OpenAI", mode: "online", baseUrl: "https://api.openai.com/v1", model: "gpt-4.1-mini", needsKey: true },
  {
    id: "groq",
    label: "Groq",
    mode: "online",
    baseUrl: "https://api.groq.com/openai/v1",
    model: "llama-3.3-70b-versatile",
    needsKey: true,
  },
  { id: "ollama", label: "Local Ollama", mode: "local", baseUrl: "http://localhost:11434/v1", model: "qwen3:8b", needsKey: false },
];

/**
 * Model ids providers have retired for new users (seen as upstream 404s).
 * Shown as a warning next to the model field; not a blocker.
 */
export const RETIRED_MODELS: Readonly<Record<string, string>> = {
  "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
};

const norm = (u: string | undefined) => (u ?? "").trim().replace(/\/+$/, "").toLowerCase();

/** The preset matching the current overrides (same mode + base URL), or null for custom. */
export function matchPreset(llm: LlmOverrides): LlmPreset | null {
  return LLM_PRESETS.find((p) => p.mode === llm.mode && norm(p.baseUrl) === norm(llm.baseUrl)) ?? null;
}

/** Applies a preset to the overrides, keeping the user's API key. */
export function applyPreset(llm: LlmOverrides, preset: LlmPreset): LlmOverrides {
  return { ...llm, mode: preset.mode, baseUrl: preset.baseUrl, model: preset.model };
}

/** Human-readable problems with the overrides that would make the LLM fail. */
export function llmConfigWarnings(llm: LlmOverrides): string[] {
  const out: string[] = [];
  const model = (llm.model ?? "").trim();
  const replacement = RETIRED_MODELS[model];
  if (replacement) out.push(`"${model}" is retired for new users; try "${replacement}".`);
  const preset = matchPreset(llm);
  if (preset?.needsKey && !(llm.apiKey ?? "").trim()) out.push(`${preset.label} needs an API key.`);
  if (llm.mode === "online" && !(llm.baseUrl ?? "").trim()) out.push("Online mode without a base URL uses the server's default provider.");
  return out;
}
