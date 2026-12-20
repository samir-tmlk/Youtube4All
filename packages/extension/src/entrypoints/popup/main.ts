/**
 * Popup: avatar toggle, the shared settings form, a connection test and a
 * shortcut to the side panel (gloss debugger, cache, backend status).
 */

import { browser } from "wxt/browser";
import { requestHealth, requestPacks } from "@/core/content/transport";
import { loadSettings, saveSettings } from "@/core/settings";
import { describeHealth } from "@/core/ui/health";
import { mountSettingsForm } from "@/core/ui/settingsForm";

const store = browser.storage.local;
const enabled = document.querySelector<HTMLInputElement>("input[name=enabled]")!;
const healthOut = document.getElementById("health") as HTMLOutputElement;

const settings = mountSettingsForm(document.getElementById("form-host")!, store, browser.storage.onChanged, requestPacks);
settings.onChange((s) => (enabled.checked = s.enabled));
void loadSettings(store).then((s) => (enabled.checked = s.enabled));
enabled.addEventListener("change", () => void saveSettings(store, { enabled: enabled.checked }));

document.getElementById("test")!.addEventListener("click", () => {
  healthOut.textContent = "Checking…";
  healthOut.dataset.tone = "";
  void requestHealth()
    .then((res) => {
      const view = describeHealth(res);
      healthOut.textContent = view.text;
      healthOut.dataset.tone = view.tone;
    })
    .catch((err: unknown) => {
      healthOut.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
      healthOut.dataset.tone = "error";
    });
});

// sidePanel.open() must be called synchronously within the click gesture, so
// resolve the window id up front.
let windowId: number | undefined;
void browser.windows.getCurrent().then((w) => (windowId = w.id));

document.getElementById("open-panel")!.addEventListener("click", () => {
  if (windowId === undefined) return;
  browser.sidePanel
    .open({ windowId })
    .then(() => window.close())
    .catch((err: unknown) => {
      healthOut.textContent = `Side panel unavailable: ${err instanceof Error ? err.message : String(err)}`;
      healthOut.dataset.tone = "error";
    });
});
