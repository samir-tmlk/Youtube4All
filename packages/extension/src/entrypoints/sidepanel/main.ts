/**
 * Side panel: live gloss debugger for the active YouTube tab, backend health
 * (incl. `llm_reachable`), clip cache management and the shared settings form.
 *
 * The debugger polls the active tab's content script only while the panel is
 * visible, so it costs nothing when closed.
 */

import { browser } from "wxt/browser";
import { requestHealth, requestPacks } from "@/core/content/transport";
import type { DebugSnapshot } from "@/core/debug";
import { type CacheStatsResult, DEBUG_SNAPSHOT_REQUEST, type LlmTestResult } from "@/core/messaging";
import { loadSettings, saveSettings } from "@/core/settings";
import { renderDebugger } from "@/core/ui/glossDebugger";
import { type Tone, describeHealth, describeLlmTest } from "@/core/ui/health";
import { mountSettingsForm } from "@/core/ui/settingsForm";

const POLL_MS = 250;
const HEALTH_REFRESH_MS = 15_000;

const store = browser.storage.local;
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

// --- settings -------------------------------------------------------------------

const enabled = document.querySelector<HTMLInputElement>("input[name=enabled]")!;
const settings = mountSettingsForm($("form-host"), store, browser.storage.onChanged, requestPacks);
settings.onChange((s) => {
  enabled.checked = s.enabled;
  void refreshHealth();
});
void loadSettings(store).then((s) => (enabled.checked = s.enabled));
enabled.addEventListener("change", () => void saveSettings(store, { enabled: enabled.checked }));

// --- backend & cache ------------------------------------------------------------------

function fillDetails(dl: HTMLElement, rows: Array<[string, string, Tone?]>): void {
  dl.replaceChildren(
    ...rows.flatMap(([k, v, tone]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      if (tone) dd.dataset.tone = tone;
      return [dt, dd];
    }),
  );
}

async function refreshHealth(): Promise<void> {
  const out = $<HTMLOutputElement>("health");
  try {
    const view = describeHealth(await requestHealth());
    out.textContent = view.text;
    out.dataset.tone = view.tone;
    fillDetails(
      $("health-details"),
      view.details.map(([k, v]): [string, string, Tone?] => {
        if (k !== "LLM reachable" || view.llmReachable === null) return [k, v];
        return [k, v, view.llmReachable ? "ok" : "warn"];
      }),
    );
  } catch (err) {
    out.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
    out.dataset.tone = "error";
  }
}

async function refreshCache(type: "youtube4all.cacheStats" | "youtube4all.clearCache"): Promise<void> {
  const out = $<HTMLOutputElement>("cache");
  try {
    const res = (await browser.runtime.sendMessage({ type })) as CacheStatsResult;
    if (!res.ok) throw new Error(res.error);
    const versions = Object.entries(res.packVersions).map(([scope, v]): [string, string] => [scope.split("|").pop() ?? scope, `v${v}`]);
    fillDetails($("cache-details"), [
      ["In memory", String(res.memory)],
      ["Persisted (IndexedDB)", String(res.persisted)],
      ...versions,
    ]);
    out.textContent = type === "youtube4all.clearCache" ? "Cleared" : "";
    out.dataset.tone = type === "youtube4all.clearCache" ? "ok" : "";
  } catch (err) {
    out.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
    out.dataset.tone = "error";
  }
}

$("refresh-health").addEventListener("click", () => void refreshHealth());

const testButton = $<HTMLButtonElement>("test-llm");
testButton.addEventListener("click", () => {
  const out = $<HTMLOutputElement>("llm-test");
  testButton.disabled = true;
  out.textContent = "Testing…";
  out.dataset.tone = "";
  void (browser.runtime.sendMessage({ type: "youtube4all.testLlm" }) as Promise<LlmTestResult>)
    .catch((err: unknown): LlmTestResult => ({ ok: false, error: err instanceof Error ? err.message : String(err) }))
    .then((res) => {
      const view = describeLlmTest(res);
      out.textContent = view.text;
      out.dataset.tone = view.tone;
      return refreshHealth();
    })
    .finally(() => (testButton.disabled = false));
});
$("clear-cache").addEventListener("click", () => void refreshCache("youtube4all.clearCache"));

// --- gloss debugger --------------------------------------------------------------------

const ui = {
  container: $("dbg"),
  empty: $("dbg-empty"),
  clock: $("dbg-clock"),
  status: $("dbg-status"),
  gloss: $("dbg-gloss"),
  letter: $("dbg-letter"),
  source: $("dbg-source"),
  nm: $("dbg-nm"),
  timeline: $("dbg-timeline"),
  rows: $("dbg-rows"),
};

async function pollDebugger(): Promise<void> {
  const [tab] = await browser.tabs.query({ active: true, currentWindow: true });
  if (tab?.id === undefined) return renderDebugger(ui, null, "No active tab.");
  try {
    const snap = (await browser.tabs.sendMessage(tab.id, { type: DEBUG_SNAPSHOT_REQUEST })) as DebugSnapshot | null;
    renderDebugger(ui, snap ?? null, "The avatar is not mounted on this tab (enable it, or open a video).");
  } catch {
    renderDebugger(ui, null, "Open a YouTube video to see the live gloss timeline.");
  }
}

let pollTimer: ReturnType<typeof setTimeout> | undefined;
let healthTimer: ReturnType<typeof setInterval> | undefined;

function loop(): void {
  void pollDebugger().finally(() => {
    if (document.visibilityState === "visible") pollTimer = setTimeout(loop, POLL_MS);
  });
}

function onVisibility(): void {
  clearTimeout(pollTimer);
  clearInterval(healthTimer);
  if (document.visibilityState !== "visible") return;
  loop();
  void refreshHealth();
  void refreshCache("youtube4all.cacheStats");
  healthTimer = setInterval(() => {
    void refreshHealth();
    void refreshCache("youtube4all.cacheStats");
  }, HEALTH_REFRESH_MS);
}

document.addEventListener("visibilitychange", onVisibility);
onVisibility();
