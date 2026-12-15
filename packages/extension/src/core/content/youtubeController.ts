/**
 * YoutubeSignController — the isolated-world content script runtime.
 *
 * Wires: timedtext bridge (MAIN world) + DOM fallback -> TranslationQueue ->
 * MotionScheduler -> AvatarStage inside a Shadow DOM overlay on
 * `#movie_player`, all synchronized to the page's `<video>` element.
 */

import type { CaptionCue } from "@youtube4all/sign-dsl";
import { browser } from "wxt/browser";
import { DomCaptionObserver } from "../captions/domCaptions";
import { isBridgeMessage } from "../captions/mainWorldHook";
import { parseTimedtextBody, parseTimedtextUrl } from "../captions/timedtext";
import { MotionScheduler } from "../engine/motionScheduler";
import { buildDebugSnapshot } from "../debug";
import { isDebugSnapshotRequest } from "../messaging";
import { DEFAULT_RECT, SignOverlay } from "../overlay/overlay";
import { VideoClock } from "../overlay/videoClock";
import { type ExtensionSettings, SETTINGS_KEY, loadSettings, sanitizeSettings, saveSettings } from "../settings";
import { AvatarStage, createSkinRegistry } from "./avatarStage";
import { ClipStore } from "./clipStore";
import { type QueueStatus, TranslationQueue } from "./translationQueue";
import { RuntimePortTransport } from "./transport";

export function currentVideoId(loc: Location = location): string | null {
  try {
    const url = new URL(loc.href);
    if (url.pathname === "/watch") return url.searchParams.get("v");
    const m = /^\/(?:embed|live)\/([\w-]{6,})/.exec(url.pathname);
    return m ? m[1]! : null;
  } catch {
    return null;
  }
}

function waitFor<T>(probe: () => T | null, timeoutMs = 30_000): Promise<T | null> {
  return new Promise((resolve) => {
    const found = probe();
    if (found) return resolve(found);
    const started = Date.now();
    const id = setInterval(() => {
      const v = probe();
      if (v || Date.now() - started > timeoutMs) {
        clearInterval(id);
        resolve(v);
      }
    }, 300);
  });
}

export class YoutubeSignController {
  private settings!: ExtensionSettings;
  private overlay: SignOverlay | null = null;
  private stage: AvatarStage | null = null;
  private clock = new VideoClock();
  private scheduler!: MotionScheduler;
  private clips!: ClipStore;
  private queue!: TranslationQueue;
  private dom: DomCaptionObserver | null = null;
  private tickTimer: ReturnType<typeof setInterval> | null = null;
  private pendingTrack: { videoId: string; lang: string; cues: CaptionCue[] } | null = null;
  private lastStatus = "";
  private readonly transport = new RuntimePortTransport();

  async start(): Promise<void> {
    this.settings = await loadSettings(browser.storage.local);
    browser.storage.onChanged.addListener((changes, area) => {
      if (area === "local" && changes[SETTINGS_KEY]) {
        void this.applySettings(sanitizeSettings(changes[SETTINGS_KEY].newValue));
      }
    });
    window.addEventListener("message", (e) => this.onBridgeMessage(e));
    browser.runtime.onMessage.addListener((raw: unknown, _sender, sendResponse) => {
      if (!isDebugSnapshotRequest(raw)) return undefined;
      sendResponse(this.debugSnapshot());
      return undefined;
    });
    document.addEventListener("yt-navigate-finish", () => void this.onNavigate());
    if (this.settings.enabled) await this.mount();
  }

  /** Gloss debugger view for the side panel (null while the avatar is not mounted). */
  debugSnapshot() {
    if (!this.overlay || !this.scheduler) return null;
    return buildDebugSnapshot({
      scheduler: this.scheduler,
      videoId: this.queue?.videoId ?? currentVideoId(),
      nowMs: this.clock.nowMs(),
      playing: this.clock.playing,
      playbackRate: this.clock.rate,
      mode: this.settings.mode,
      status: this.lastStatus,
    });
  }

  // --- lifecycle --------------------------------------------------------------

  private async mount(): Promise<void> {
    if (this.overlay) return;
    const player = await waitFor(() => document.getElementById("movie_player"));
    const video = await waitFor(() => player?.querySelector("video") ?? null);
    if (!player || !video || this.overlay) return;

    this.clock.attach(video);
    this.clips = new ClipStore((pack, sign) => this.transport.getClip(pack, sign), this.settings.packId);
    this.scheduler = new MotionScheduler({ clips: this.clips, interpolation: this.settings.interpolation });
    this.queue = new TranslationQueue({
      transport: this.transport,
      scheduler: this.scheduler,
      clips: this.clips,
      packId: this.settings.packId,
      targetLanguage: "ASL",
      videoNow: () => this.clock.nowMs(),
      onStatus: (s) => this.showQueueStatus(s),
    });

    this.overlay = new SignOverlay(player, {
      initialRect: this.settings.overlayRect ?? undefined,
      onRectChange: (rect) => void saveSettings(browser.storage.local, { overlayRect: rect }),
      onClose: () => void saveSettings(browser.storage.local, { enabled: false }),
    });
    const { registry } = createSkinRegistry(
      (file) => browser.runtime.getURL(`/avatars/${file}` as never),
      this.settings.customVrmUrl || undefined,
    );
    this.stage = new AvatarStage({
      canvas: this.overlay.canvas,
      scheduler: this.scheduler,
      registry,
      now: () => this.clock.nowMs(),
      isPlaying: () => this.clock.playing,
      onActive: (info) => this.overlay?.setGloss(info?.label ? (info.letter ? `${info.label} · ${info.letter}` : info.label) : null, info?.sourceText),
    });
    this.overlay.onResize((w, h) => this.stage?.resize(w, h));
    this.clock.on((e) => {
      if (e === "seeked" || e === "ratechange") this.stage?.invalidate();
      if (e === "seeked") this.dom?.reset();
    });
    await this.loadSkin();
    this.stage.start();

    this.dom = new DomCaptionObserver(player, {
      now: () => this.clock.nowMs(),
      onCue: (cue) => this.queue.addLiveCue(cue),
    });
    this.dom.start();
    this.tickTimer = setInterval(() => this.tick(), 250);
    await this.onNavigate();
  }

  private unmount(): void {
    if (this.tickTimer) clearInterval(this.tickTimer);
    this.tickTimer = null;
    this.dom?.stop();
    this.dom = null;
    this.queue?.dispose();
    this.stage?.dispose();
    this.stage = null;
    this.overlay?.destroy();
    this.overlay = null;
    this.clock.detach();
  }

  private async applySettings(next: ExtensionSettings): Promise<void> {
    const prev = this.settings;
    this.settings = next;
    if (!next.enabled) {
      this.unmount();
      return;
    }
    if (!this.overlay) {
      await this.mount();
      return;
    }
    if (prev.interpolation !== next.interpolation) this.scheduler.setInterpolation(next.interpolation);
    if (JSON.stringify(prev.overlayRect) !== JSON.stringify(next.overlayRect)) {
      this.overlay.setRect(next.overlayRect ?? DEFAULT_RECT);
    }
    if (prev.customVrmUrl !== next.customVrmUrl || prev.skinId !== next.skinId) {
      const { registry } = createSkinRegistry(
        (file) => browser.runtime.getURL(`/avatars/${file}` as never),
        next.customVrmUrl || undefined,
      );
      // Rebuild the registry so a changed custom URL is picked up.
      this.stage?.setRegistry(registry);
      await this.loadSkin();
    }
    if (prev.mode !== next.mode || prev.backendUrl !== next.backendUrl || prev.packId !== next.packId || JSON.stringify(prev.llm) !== JSON.stringify(next.llm)) {
      // Different translation source: start over for the current video.
      this.clips.setPack(next.packId);
      this.clips.clear();
      await this.onNavigate(true);
    }
  }

  private async loadSkin(): Promise<void> {
    if (!this.stage) return;
    try {
      const res = await this.stage.setSkin(this.settings.skinId);
      if (res.fallbackReason && res.fallbackReason !== "superseded") this.overlay?.setStatus("skin fallback", "warn");
    } catch (err) {
      this.overlay?.setStatus("skin error", "error");
      console.warn("[Youtube4All] skin load failed", err);
    }
  }

  // --- navigation & captions ----------------------------------------------------

  private async onNavigate(force = false): Promise<void> {
    if (!this.overlay) return;
    const id = currentVideoId();
    const player = document.getElementById("movie_player");
    if (player && !this.overlay.isMounted) this.overlay.mount(player);
    const video = player?.querySelector("video");
    if (video) this.clock.attach(video);
    if (!id) {
      this.overlay.setVisible(false);
      return;
    }
    this.overlay.setVisible(true);
    if (!force && id === this.queue.videoId) return;
    this.queue.reset(id, this.settings.captionLang);
    if (this.settings.mode === "live") {
      // Warm the pack manifest (version + sign list) off the critical path.
      void browser.runtime.sendMessage({ type: "youtube4all.prefetchPack", packId: this.settings.packId }).catch(() => undefined);
    }
    this.dom?.reset();
    this.overlay.setGloss(null);
    this.setStatus(this.settings.mode === "mock" ? "mock · waiting for captions" : "live · waiting for captions");
    const pending = this.pendingTrack;
    if (pending && pending.videoId === id) this.installTrack(pending.lang, pending.cues);
  }

  private onBridgeMessage(e: MessageEvent): void {
    if (e.source !== window || !isBridgeMessage(e.data)) return;
    const info = parseTimedtextUrl(e.data.url);
    const videoId = info.videoId ?? currentVideoId();
    if (!videoId) return;
    const lang = (info.tlang ?? info.lang ?? this.settings?.captionLang ?? "en").split("-")[0]!.toLowerCase();
    const cues = parseTimedtextBody(e.data.body, `yt-${lang}`);
    if (cues.length === 0) return;
    this.pendingTrack = { videoId, lang, cues };
    if (this.queue && videoId === this.queue.videoId) this.installTrack(lang, cues);
  }

  private installTrack(lang: string, cues: CaptionCue[]): void {
    this.queue.setTrack(cues, lang);
    this.setStatus(`${this.settings.mode} · ${cues.length} cues`, "ok");
    this.stage?.invalidate();
  }

  private tick(): void {
    // YouTube may swap the <video> element (ads, SPA); follow it.
    const player = document.getElementById("movie_player");
    const video = player?.querySelector("video");
    if (video && video !== this.clock.element) this.clock.attach(video);
    if (player && this.overlay && !this.overlay.isMounted) this.overlay.mount(player);
    this.queue.tick(this.clock.nowMs());
  }

  private showQueueStatus(s: QueueStatus): void {
    if (!this.overlay) return;
    const mode = this.settings.mode;
    let text = `${mode} · idle`;
    let tone: "idle" | "ok" | "warn" | "error" = "idle";
    if (s.kind === "translating") {
      text = `${mode} · translating ${s.pending}`;
      tone = "warn";
    } else if (s.kind === "ready") {
      text = `${mode} · ${s.translated} signed`;
      tone = "ok";
    } else if (s.kind === "error") {
      text = mode === "live" ? "backend offline" : "mock error";
      tone = "error";
      console.warn("[Youtube4All] translation failed:", s.message);
    }
    if (text !== this.lastStatus) this.setStatus(text, tone);
  }

  private setStatus(text: string, tone?: "idle" | "ok" | "warn" | "error"): void {
    this.lastStatus = text;
    this.overlay?.setStatus(text, tone);
  }
}
