/**
 * Playground page: runs the complete pipeline in an extension page against a
 * simulated video clock. Mock mode needs nothing else; Live mode talks to the
 * configured Translator API directly (extension pages have host permissions).
 */

import type { CaptionCue } from "@youtube4all/sign-dsl";
import { browser } from "wxt/browser";
import skinsManifest from "@avatars/skins.json";
import { TranslationService } from "@/core/background/translationService";
import { AvatarStage, createSkinRegistry } from "@/core/content/avatarStage";
import { ClipStore } from "@/core/content/clipStore";
import { TranslationQueue } from "@/core/content/translationQueue";
import { LocalTransport } from "@/core/content/transport";
import { MotionScheduler } from "@/core/engine/motionScheduler";
import type { SkinsManifest } from "@/core/engine/skinRegistry";
import { FIXTURE_REQUEST } from "@/core/mock/fixtures";
import { SignOverlay } from "@/core/overlay/overlay";
import { SimulatedMedia } from "@/core/overlay/simulatedMedia";
import { VideoClock } from "@/core/overlay/videoClock";
import { type ExtensionSettings, loadSettings } from "@/core/settings";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const player = $<HTMLDivElement>("player");
const captionEl = $<HTMLDivElement>("caption");
const playBtn = $<HTMLButtonElement>("play");
const seek = $<HTMLInputElement>("seek");
const timeEl = $<HTMLSpanElement>("time");
const rateSel = $<HTMLSelectElement>("rate");
const cuesEl = $<HTMLTextAreaElement>("cues");
const modeSel = $<HTMLSelectElement>("mode");
const skinSel = $<HTMLSelectElement>("skin");
const interpSel = $<HTMLSelectElement>("interp");
const statusEl = $<HTMLOutputElement>("status");
const timelineEl = $<HTMLOListElement>("timeline");

const GOLDEN_TEXT = FIXTURE_REQUEST.cues.map((c) => `${c.start_ms / 1000}-${c.end_ms / 1000} ${c.text}`).join("\n");
const DEMO_TEXT = [GOLDEN_TEXT, "Hi! I don't want 42 cookies.", "Where is the library?", "Welcome to Youtube4All."].join("\n");

/** Parses the editor: "start-end text" lines (seconds) or plain lines auto-timed. */
function parseCueEditor(text: string): CaptionCue[] {
  const cues: CaptionCue[] = [];
  let cursor = 1000;
  for (const [i, raw] of text.split("\n").entries()) {
    const line = raw.trim();
    if (!line) continue;
    const m = /^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s+(.+)$/.exec(line);
    let start: number;
    let end: number;
    let body: string;
    if (m) {
      start = Math.round(Number(m[1]) * 1000);
      end = Math.round(Number(m[2]) * 1000);
      body = m[3]!;
    } else {
      body = line;
      start = cursor;
      end = start + Math.max(1800, body.split(/\s+/).length * 520);
    }
    if (end <= start) continue;
    cues.push({ cue_id: `pg-${i}-${start}`, start_ms: start, end_ms: end, text: body });
    cursor = end + 400;
  }
  return cues.sort((a, b) => a.start_ms - b.start_ms);
}

async function main(): Promise<void> {
  const stored = await loadSettings(browser.storage.local);
  modeSel.value = stored.mode;
  interpSel.value = stored.interpolation;
  const settings = (): Promise<ExtensionSettings> =>
    Promise.resolve({ ...stored, mode: modeSel.value === "live" ? "live" : "mock" });

  const media = new SimulatedMedia(60_000);
  const clock = new VideoClock(media);
  const transport = new LocalTransport(new TranslationService(settings));
  const clips = new ClipStore((pack, sign) => transport.getClip(pack, sign), stored.packId);
  const scheduler = new MotionScheduler({ clips, interpolation: stored.interpolation === "slerp" ? "slerp" : "hermite" });
  const queue = new TranslationQueue({
    transport,
    scheduler,
    clips,
    packId: stored.packId,
    targetLanguage: "ASL",
    lookaheadMs: 120_000,
    videoNow: () => clock.nowMs(),
    onStatus: (s) => {
      statusEl.textContent =
        s.kind === "error" ? `error: ${s.message}` : s.kind === "translating" ? `translating ${s.pending} cue(s)…` : s.kind === "ready" ? `${s.translated} cue(s) translated` : "idle";
      renderTimeline();
    },
  });

  const overlay = new SignOverlay(player, { initialRect: { x: 0.62, y: 0.05, w: 0.35, h: 0.8 }, title: "Youtube4All · playground" });
  const { registry } = createSkinRegistry((file) => browser.runtime.getURL(`/avatars/${file}` as never), stored.customVrmUrl || undefined);
  for (const s of (skinsManifest as SkinsManifest).skins) skinSel.append(new Option(s.display_name, s.skin_id));
  if (stored.customVrmUrl) skinSel.append(new Option("Custom VRM (URL)", "custom"));
  skinSel.value = registry.has(stored.skinId) ? stored.skinId : (registry.defaultSkin ?? "mannequin");

  let cues: CaptionCue[] = [];
  const stage = new AvatarStage({
    canvas: overlay.canvas,
    scheduler,
    registry,
    now: () => clock.nowMs(),
    isPlaying: () => clock.playing,
    onActive: (info) => {
      overlay.setGloss(info?.label ? (info.letter ? `${info.label} · ${info.letter}` : info.label) : null);
      renderTimeline();
    },
  });
  overlay.onResize((w, h) => stage.resize(w, h));
  overlay.setStatus("mock", "ok");
  await stage.setSkin(skinSel.value);
  stage.start();

  function renderTimeline(): void {
    const t = clock.nowMs();
    timelineEl.replaceChildren(
      ...scheduler.getSegments().map((s) => {
        const li = document.createElement("li");
        li.textContent = `${(s.start / 1000).toFixed(2)}–${(s.end / 1000).toFixed(2)}  ${s.label}  [${s.locus}, ${s.hand}]`;
        if (t >= s.start && t < s.end) li.dataset.active = "";
        if (s.fallback) li.dataset.fallback = "";
        return li;
      }),
    );
  }

  const translate = () => {
    cues = parseCueEditor(cuesEl.value);
    queue.reset("playground", "en");
    queue.setTrack(cues, "en");
    overlay.setStatus(modeSel.value, modeSel.value === "live" ? "warn" : "ok");
    media.currentTime = 0;
    media.play();
  };

  // UI wiring --------------------------------------------------------------------
  cuesEl.value = DEMO_TEXT;
  $<HTMLButtonElement>("golden").addEventListener("click", () => {
    cuesEl.value = GOLDEN_TEXT;
    translate();
  });
  $<HTMLButtonElement>("translate").addEventListener("click", translate);
  playBtn.addEventListener("click", () => (media.paused ? media.play() : media.pause()));
  seek.addEventListener("input", () => (media.currentTime = Number(seek.value) / 1000));
  rateSel.addEventListener("change", () => (media.playbackRate = Number(rateSel.value)));
  skinSel.addEventListener("change", () => void stage.setSkin(skinSel.value));
  interpSel.addEventListener("change", () => scheduler.setInterpolation(interpSel.value === "slerp" ? "slerp" : "hermite"));
  modeSel.addEventListener("change", () => {
    clips.clear();
    translate();
  });
  clock.on(() => {
    playBtn.textContent = media.paused ? "▶" : "❚❚";
    playBtn.setAttribute("aria-label", media.paused ? "Play" : "Pause");
    stage.invalidate();
  });

  const ui = () => {
    const t = clock.nowMs();
    queue.tick(t);
    if (document.activeElement !== seek) seek.value = String(Math.round(t));
    timeEl.textContent = `${(t / 1000).toFixed(2)} s`;
    const cue = cues.find((c) => t >= c.start_ms && t < c.end_ms);
    captionEl.textContent = cue?.text ?? "";
    requestAnimationFrame(ui);
  };
  requestAnimationFrame(ui);
  translate();
}

void main().catch((err: unknown) => {
  statusEl.textContent = `failed to start: ${err instanceof Error ? err.message : String(err)}`;
  console.error(err);
});
