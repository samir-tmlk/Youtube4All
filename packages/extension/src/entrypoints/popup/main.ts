/**
 * Popup: translation source (mock / live), LLM mode + BYOK headers, skin
 * picker and engine options. Every change is saved to storage.local
 * immediately and picked up live by open YouTube tabs.
 */

import { browser } from "wxt/browser";
import skinsManifest from "@avatars/skins.json";
import { requestHealth } from "@/core/content/transport";
import { CUSTOM_SKIN_ID, type SkinsManifest } from "@/core/engine/skinRegistry";
import { type ExtensionSettings, loadSettings, saveSettings } from "@/core/settings";

const store = browser.storage.local;
const form = document.getElementById("settings") as HTMLFormElement;
const enabled = document.querySelector<HTMLInputElement>("input[name=enabled]")!;
const healthOut = document.getElementById("health") as HTMLOutputElement;
const savedOut = document.getElementById("saved") as HTMLSpanElement;

function field<T extends HTMLInputElement | HTMLSelectElement>(name: string): T {
  return form.elements.namedItem(name) as T;
}

function populateSkins(current: ExtensionSettings): void {
  const select = field<HTMLSelectElement>("skinId");
  select.replaceChildren();
  for (const skin of (skinsManifest as SkinsManifest).skins) {
    select.append(new Option(`${skin.display_name} — ${skin.license}`, skin.skin_id));
  }
  const custom = new Option("Custom VRM (URL below)", CUSTOM_SKIN_ID);
  custom.disabled = !current.customVrmUrl;
  select.append(custom);
}

function render(s: ExtensionSettings): void {
  populateSkins(s);
  enabled.checked = s.enabled;
  field<HTMLSelectElement>("mode").value = s.mode;
  field<HTMLInputElement>("backendUrl").value = s.backendUrl;
  field<HTMLSelectElement>("llm.mode").value = s.llm.mode;
  field<HTMLInputElement>("llm.baseUrl").value = s.llm.baseUrl ?? "";
  field<HTMLInputElement>("llm.model").value = s.llm.model ?? "";
  field<HTMLInputElement>("llm.apiKey").value = s.llm.apiKey ?? "";
  field<HTMLSelectElement>("skinId").value = s.skinId;
  field<HTMLInputElement>("customVrmUrl").value = s.customVrmUrl;
  field<HTMLSelectElement>("interpolation").value = s.interpolation;
  field<HTMLInputElement>("captionLang").value = s.captionLang;
  for (const el of document.querySelectorAll<HTMLElement>("[data-live-only]")) el.hidden = s.mode !== "live";
}

function readForm(): Partial<ExtensionSettings> {
  return {
    enabled: enabled.checked,
    mode: field<HTMLSelectElement>("mode").value as ExtensionSettings["mode"],
    backendUrl: field<HTMLInputElement>("backendUrl").value.trim(),
    llm: {
      mode: field<HTMLSelectElement>("llm.mode").value as ExtensionSettings["llm"]["mode"],
      baseUrl: field<HTMLInputElement>("llm.baseUrl").value.trim(),
      model: field<HTMLInputElement>("llm.model").value.trim(),
      apiKey: field<HTMLInputElement>("llm.apiKey").value.trim(),
    },
    skinId: field<HTMLSelectElement>("skinId").value,
    customVrmUrl: field<HTMLInputElement>("customVrmUrl").value.trim(),
    interpolation: field<HTMLSelectElement>("interpolation").value as ExtensionSettings["interpolation"],
    captionLang: field<HTMLInputElement>("captionLang").value.trim().toLowerCase() || "en",
  };
}

let savedTimer: ReturnType<typeof setTimeout> | undefined;
async function persist(): Promise<void> {
  const next = await saveSettings(store, readForm());
  render(next);
  savedOut.textContent = "Saved";
  clearTimeout(savedTimer);
  savedTimer = setTimeout(() => (savedOut.textContent = ""), 1200);
}

async function testConnection(): Promise<void> {
  healthOut.textContent = "Checking…";
  healthOut.dataset.tone = "";
  try {
    const res = await requestHealth();
    if (res.ok && res.health) {
      healthOut.textContent = `${res.mode}: ${res.health.llm_mode} · ${res.health.active_model}`;
      healthOut.dataset.tone = "ok";
    } else {
      healthOut.textContent = res.ok ? "No health data" : `Offline: ${res.error}`;
      healthOut.dataset.tone = "error";
    }
  } catch (err) {
    healthOut.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
    healthOut.dataset.tone = "error";
  }
}

form.addEventListener("change", () => void persist());
enabled.addEventListener("change", () => void persist());
document.getElementById("test")!.addEventListener("click", () => void testConnection());
document.getElementById("reset-overlay")!.addEventListener("click", () => {
  void saveSettings(store, { overlayRect: null }).then(render);
});

void loadSettings(store).then(render);
