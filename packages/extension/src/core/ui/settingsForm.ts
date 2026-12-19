/**
 * Settings form shared by the popup and the side panel: translation source
 * (mock / live), LLM mode + BYOK headers, skin picker and engine options.
 * Every change is saved to storage.local immediately and picked up live by
 * open YouTube tabs. Pages that render the form stay in sync through
 * `storage.onChanged`.
 */

import skinsManifest from "@avatars/skins.json";
import { LLM_PRESETS, applyPreset, llmConfigWarnings, matchPreset } from "../llmPresets";
import { CUSTOM_SKIN_ID, type SkinsManifest } from "../engine/skinRegistry";
import { DEFAULT_PARTS, type OverlayParts } from "../overlay/overlay";
import {
  type ExtensionSettings,
  SETTINGS_KEY,
  type StorageAreaLike,
  loadSettings,
  sanitizeSettings,
  saveSettings,
} from "../settings";

const TEMPLATE = `
<fieldset>
  <legend>Translation</legend>
  <label>Source
    <select name="mode">
      <option value="mock">Mock (built-in fixtures, offline)</option>
      <option value="live">Live (Translator API)</option>
    </select>
  </label>
  <div data-live-only>
    <label>Backend URL
      <input name="backendUrl" type="url" placeholder="http://127.0.0.1:8787" />
    </label>
    <label>LLM mode
      <select name="llm.mode">
        <option value="server">Server default</option>
        <option value="local">Local (X-LLM-Mode: local)</option>
        <option value="online">Online (X-LLM-Mode: online)</option>
      </select>
    </label>
    <details data-role="byok">
      <summary>Bring your own key (optional)</summary>
      <p class="hint">Sent only to your backend as <code>X-LLM-*</code> headers; requires
        <code>ALLOW_CLIENT_BYOK_OVERRIDE=true</code>. Stored locally, never synced.</p>
      <label>Provider preset <select name="llm.preset"></select></label>
      <label>Base URL <input name="llm.baseUrl" type="url" placeholder="https://api.openai.com/v1" /></label>
      <label>Model <input name="llm.model" type="text" placeholder="gpt-4.1-mini" /></label>
      <label>API key <input name="llm.apiKey" type="password" placeholder="sk-..." /></label>
      <ul class="hint warn" data-role="llm-warnings" hidden></ul>
    </details>
  </div>
</fieldset>
<fieldset>
  <legend>Avatar</legend>
  <label>Skin <select name="skinId"></select></label>
  <label>Custom VRM URL <input name="customVrmUrl" type="url" placeholder="https://…/avatar.vrm" /></label>
  <label>Motion interpolation
    <select name="interpolation">
      <option value="hermite">Cubic Hermite (smooth)</option>
      <option value="slerp">SLERP (linear)</option>
    </select>
  </label>
  <label>Caption language <input name="captionLang" type="text" maxlength="3" placeholder="en" /></label>
</fieldset>
<fieldset>
  <legend>Show in overlay</legend>
  <div class="checks">
    <label class="check"><input name="parts.titleBar" type="checkbox" /> Title bar</label>
    <label class="check"><input name="parts.status" type="checkbox" /> Status</label>
    <label class="check"><input name="parts.signName" type="checkbox" /> Sign name</label>
    <label class="check"><input name="parts.captionText" type="checkbox" /> Caption text</label>
    <label class="check"><input name="faceCloseUp" type="checkbox" /> Face close-up</label>
    <label class="check"><input name="parts.background" type="checkbox" /> Background</label>
  </div>
  <p class="hint">Without the title bar, point at the avatar to move, resize or close it.</p>
  <button type="button" data-action="reset-overlay">Reset overlay position</button>
</fieldset>`;

const PARTS = Object.keys(DEFAULT_PARTS) as (keyof OverlayParts)[];

export interface SettingsFormHandle {
  form: HTMLFormElement;
  current(): ExtensionSettings | null;
  /** Called after every successful save and on external changes. */
  onChange(listener: (s: ExtensionSettings) => void): void;
}

export interface StorageChangeSource {
  addListener(cb: (changes: Record<string, { newValue?: unknown }>, area: string) => void): void;
}

function option(label: string, value: string): HTMLOptionElement {
  const o = document.createElement("option");
  o.textContent = label;
  o.value = value;
  return o;
}

export function mountSettingsForm(
  container: HTMLElement,
  store: StorageAreaLike,
  changes?: StorageChangeSource,
): SettingsFormHandle {
  const form = document.createElement("form");
  form.autocomplete = "off";
  form.id = "settings";
  form.innerHTML = TEMPLATE;
  container.append(form);

  const listeners: Array<(s: ExtensionSettings) => void> = [];
  let current: ExtensionSettings | null = null;
  const field = <T extends HTMLInputElement | HTMLSelectElement>(name: string) => form.elements.namedItem(name) as T;

  const preset = field<HTMLSelectElement>("llm.preset");
  preset.append(option("Custom", ""), ...LLM_PRESETS.map((p) => option(p.label, p.id)));

  const populateSkins = (s: ExtensionSettings) => {
    const select = field<HTMLSelectElement>("skinId");
    select.replaceChildren();
    for (const skin of (skinsManifest as SkinsManifest).skins) {
      select.append(option(`${skin.display_name} — ${skin.license}`, skin.skin_id));
    }
    const custom = option("Custom VRM (URL below)", CUSTOM_SKIN_ID);
    custom.disabled = !s.customVrmUrl;
    select.append(custom);
  };

  const render = (s: ExtensionSettings) => {
    current = s;
    populateSkins(s);
    field<HTMLSelectElement>("mode").value = s.mode;
    field<HTMLInputElement>("backendUrl").value = s.backendUrl;
    field<HTMLSelectElement>("llm.mode").value = s.llm.mode;
    field<HTMLInputElement>("llm.baseUrl").value = s.llm.baseUrl ?? "";
    field<HTMLInputElement>("llm.model").value = s.llm.model ?? "";
    field<HTMLInputElement>("llm.apiKey").value = s.llm.apiKey ?? "";
    preset.value = matchPreset(s.llm)?.id ?? "";
    const warnings = form.querySelector<HTMLUListElement>("[data-role=llm-warnings]")!;
    warnings.replaceChildren(
      ...llmConfigWarnings(s.llm).map((w) => {
        const li = document.createElement("li");
        li.textContent = w;
        return li;
      }),
    );
    warnings.hidden = warnings.childElementCount === 0;
    if (!warnings.hidden) form.querySelector<HTMLDetailsElement>("[data-role=byok]")!.open = true;
    field<HTMLSelectElement>("skinId").value = s.skinId;
    field<HTMLInputElement>("customVrmUrl").value = s.customVrmUrl;
    field<HTMLSelectElement>("interpolation").value = s.interpolation;
    field<HTMLInputElement>("captionLang").value = s.captionLang;
    field<HTMLInputElement>("faceCloseUp").checked = s.faceCloseUp;
    for (const part of PARTS) field<HTMLInputElement>(`parts.${part}`).checked = s.overlayParts[part];
    for (const el of form.querySelectorAll<HTMLElement>("[data-live-only]")) el.hidden = s.mode !== "live";
    for (const l of listeners) l(s);
  };

  const readForm = (): Partial<ExtensionSettings> => ({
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
    faceCloseUp: field<HTMLInputElement>("faceCloseUp").checked,
    overlayParts: Object.fromEntries(
      PARTS.map((part) => [part, field<HTMLInputElement>(`parts.${part}`).checked]),
    ) as unknown as OverlayParts,
  });

  form.addEventListener("change", (e) => {
    const patch = readForm();
    const chosen = e.target === preset ? LLM_PRESETS.find((p) => p.id === preset.value) : undefined;
    if (chosen && patch.llm) patch.llm = applyPreset(patch.llm, chosen);
    void saveSettings(store, patch).then(render);
  });
  form.addEventListener("submit", (e) => e.preventDefault());
  form.querySelector("[data-action=reset-overlay]")!.addEventListener("click", () => {
    void saveSettings(store, { overlayRect: null }).then(render);
  });
  changes?.addListener((c, area) => {
    if (area === "local" && c[SETTINGS_KEY]) render(sanitizeSettings(c[SETTINGS_KEY].newValue));
  });
  void loadSettings(store).then(render);

  return {
    form,
    current: () => current,
    onChange: (l) => listeners.push(l),
  };
}
