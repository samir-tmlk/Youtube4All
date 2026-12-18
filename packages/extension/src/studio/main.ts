/**
 * Sign Studio: a static page for browsing and inspecting every publishable sign
 * of the pack. It needs no extension, backend or API key.
 */

import type { SignClip } from "@youtube4all/sign-dsl";
import skinsManifest from "@avatars/skins.json";
import { createSkinRegistry } from "@/core/content/avatarStage";
import { AvatarRenderer } from "@/core/engine/avatarRenderer";
import type { SkinsManifest } from "@/core/engine/skinRegistry";
import { type SignPerformance, palmSpeeds, performFingerspelling, performSign, spellable } from "./performance";
import { Playhead } from "./playhead";
import type { IssueLevel } from "./quality";
import { type SignEntry, type SignFilter, type SignIndex, searchSigns } from "./signIndex";
import { SpeedChart } from "./speedChart";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const stageEl = $<HTMLDivElement>("stage");
const canvas = $<HTMLCanvasElement>("canvas");
const titleEl = $("title");
const letterEl = $("letter");
const messageEl = $("message");
const listEl = $<HTMLUListElement>("list");
const searchEl = $<HTMLInputElement>("search");
const filterEl = $<HTMLSelectElement>("filter");
const spellBtn = $<HTMLButtonElement>("spell");
const playBtn = $<HTMLButtonElement>("play");
const seekEl = $<HTMLInputElement>("seek");
const timeEl = $("time");
const skinEl = $<HTMLSelectElement>("skin");

const LEVEL_TEXT: Record<IssueLevel, string> = { problem: "▲ Problem", check: "△ Check" };

function h<K extends keyof HTMLElementTagNameMap>(tag: K, text?: string, className?: string): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (className) n.className = className;
  return n;
}

function worstLevel(s: SignEntry): IssueLevel | null {
  const { issues } = s.quality;
  if (issues.length === 0) return null;
  return issues.some((i) => i.level === "problem") ? "problem" : "check";
}

function showMessage(text: string | null): void {
  messageEl.hidden = text === null;
  messageEl.textContent = text ?? "";
}

async function fetchJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} returned ${res.status}`);
  return (await res.json()) as T;
}

async function main(): Promise<void> {
  const index = await fetchJson<SignIndex>("./signs.json");
  const byId = new Map(index.signs.map((s) => [s.id, s]));
  const recorded = index.signs.filter((s) => s.origin === "mocap").length;
  $("summary").textContent =
    `${index.signs.length} American Sign Language signs performed by the Youtube4All avatar: ` +
    `${recorded} recorded from signers, ${index.signs.length - recorded} authored in code.`;

  // Rendering -----------------------------------------------------------------
  const renderer = new AvatarRenderer(canvas);
  const { registry } = createSkinRegistry((file) => `./avatars/${file}`);
  let yaw = 0;
  let faceWanted = true;
  let dirty = true;
  let skinToken = 0;
  const setSkin = async (id: string) => {
    const token = ++skinToken;
    const { rig } = await registry.load(id);
    if (token !== skinToken) return rig.dispose();
    renderer.setAvatar(rig);
    dirty = true;
  };
  new ResizeObserver(() => {
    renderer.resize(stageEl.clientWidth, stageEl.clientHeight);
    dirty = true;
  }).observe(stageEl);

  // Performance ---------------------------------------------------------------
  const playhead = new Playhead();
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let current: SignPerformance | null = null;
  let loadToken = 0;
  const clips = new Map<string, Promise<SignClip>>();
  const getClip = (id: string): Promise<SignClip> => {
    let p = clips.get(id);
    if (!p) {
      p = fetchJson<SignClip>(`./clips/${encodeURIComponent(id)}.json`);
      p.catch(() => clips.delete(id));
      clips.set(id, p);
    }
    return p;
  };

  const seek = (t: number) => {
    playhead.seek(t);
    dirty = true;
  };
  const chart = new SpeedChart($("chart"), (t) => {
    setPlaying(false);
    seek(t);
  });

  function setPlaying(on: boolean): void {
    if (on) playhead.play();
    else playhead.pause();
    dirty = true;
  }

  function perform(p: SignPerformance, title: string, entry: SignEntry | null): void {
    showMessage(null);
    current = p;
    titleEl.textContent = title;
    canvas.setAttribute("aria-label", `3D avatar performing ${title}`);
    playhead.load(p.durationMs);
    seekEl.max = String(Math.round(p.durationMs));
    seekEl.step = "1";
    const speeds = palmSpeeds(p);
    const off = p.clipOffsetMs ?? 0;
    const untracked = (entry?.quality.untracked ?? []).map((r) => ({ start: r.start - off, end: r.end - off }));
    chart.setData({ performance: p, speeds, untracked, phaseLabel: entry ? "Sign" : "Spelling" });
    renderDetails(entry, title);
    renderTable(speeds);
    setPlaying(!reducedMotion.matches);
  }

  function renderDetails(entry: SignEntry | null, title: string): void {
    const out: HTMLElement[] = [];
    if (!entry) {
      out.push(
        h("h3", "Fingerspelled"),
        h("p", `There is no sign for this in the pack, so the avatar spells ${title} letter by letter, as it does on YouTube.`),
      );
      $("details").replaceChildren(...out);
      return;
    }
    out.push(h("h3", "English words"), h("p", entry.words.length ? entry.words.join(", ") : "None listed"));
    const q = entry.quality;
    const dl = h("dl");
    const row = (k: string, v: string) => dl.append(h("dt", k), h("dd", v));
    row("Source", entry.origin === "mocap" ? "Recorded from a signer (PopSign)" : "Authored in code");
    row("Hands", entry.hand === "both" ? "Both" : entry.hand === "left" ? "Left" : "Right");
    row("Length", `${(q.strokeMs / 1000).toFixed(2)} s`);
    if (q.tracking !== null) row("Hand tracked", `${Math.round(q.tracking * 100)}%`);
    row("Peak joint speed", `${q.peakJointSpeed.toFixed(1)} rad/s`);
    row("License", entry.license === "CC0-1.0" ? "CC0 1.0" : "CC BY 4.0");
    out.push(h("h3", "About this sign"), dl, h("h3", "Recording checks"));
    if (q.issues.length === 0) {
      out.push(h("p", entry.origin === "mocap" ? "No issues found in the recording." : "No issues found. This sign was not recorded, so there is no hand tracking to check."));
    }
    for (const issue of q.issues) {
      const box = h("div", undefined, "issue");
      box.dataset.level = issue.level;
      box.append(h("h4", `${LEVEL_TEXT[issue.level]}: ${issue.title}`), h("p", issue.detail));
      out.push(box);
    }
    $("details").replaceChildren(...out);
  }

  function renderTable(speeds: ReturnType<typeof palmSpeeds>): void {
    const table = h("table");
    const head = table.createTHead().insertRow();
    for (const t of ["Time (s)", "Right (m/s)", "Left (m/s)"]) {
      const th = h("th", t);
      th.scope = "col";
      head.append(th);
    }
    const body = table.createTBody();
    for (let i = 0; i < speeds.length; i += 5) {
      const s = speeds[i]!;
      const r = body.insertRow();
      for (const v of [(s.t / 1000).toFixed(1), s.right.toFixed(2), s.left.toFixed(2)]) r.insertCell().textContent = v;
    }
    $("table").replaceChildren(table);
  }

  // Selection -----------------------------------------------------------------
  let selected: string | null = null;

  async function select(id: string): Promise<void> {
    const entry = byId.get(id);
    if (!entry) return;
    const token = ++loadToken;
    selected = id;
    markSelected();
    history.replaceState(null, "", `#${encodeURIComponent(id)}`);
    try {
      const clip = await getClip(id);
      if (token === loadToken) perform(performSign(clip), entry.label, entry);
    } catch (err) {
      console.error(err);
      if (token === loadToken) showMessage(`Couldn’t load ${entry.label}. Check your connection, then choose it again.`);
    }
  }

  function spell(text: string): void {
    const letters = spellable(text);
    if (!letters) return;
    loadToken++;
    selected = null;
    markSelected();
    history.replaceState(null, "", location.pathname + location.search);
    perform(performFingerspelling(letters), letters, null);
  }

  function markSelected(): void {
    for (const b of listEl.querySelectorAll<HTMLButtonElement>("button")) {
      if (b.dataset.id === selected) b.setAttribute("aria-current", "true");
      else b.removeAttribute("aria-current");
    }
  }

  function renderList(): void {
    const query = searchEl.value.trim();
    const hits = searchSigns(index.signs, query, filterEl.value as SignFilter);
    listEl.replaceChildren(
      ...hits.map((s) => {
        const li = h("li");
        const b = h("button");
        b.type = "button";
        b.dataset.id = s.id;
        b.append(h("span", s.label));
        const level = worstLevel(s);
        if (level) {
          const m = h("span", LEVEL_TEXT[level], "mark");
          m.dataset.level = level;
          b.append(m);
        }
        li.append(b);
        return li;
      }),
    );
    listEl.scrollTop = 0;
    listEl.hidden = hits.length === 0;
    $("count").textContent = `${hits.length} ${hits.length === 1 ? "sign" : "signs"}`;
    const letters = spellable(query);
    $("empty").hidden = hits.length > 0;
    $("empty-text").textContent = query ? `No sign matches “${query}” here.` : "No signs to show.";
    spellBtn.hidden = !letters;
    spellBtn.textContent = `Fingerspell ${letters}`;
    markSelected();
  }

  // Wiring --------------------------------------------------------------------
  searchEl.addEventListener("input", renderList);
  filterEl.addEventListener("change", renderList);
  searchEl.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const first = listEl.querySelector<HTMLButtonElement>("button");
    if (first && !listEl.hidden) void select(first.dataset.id!);
    else spell(searchEl.value);
  });
  spellBtn.addEventListener("click", () => spell(searchEl.value));
  listEl.addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLButtonElement>("button");
    if (b) void select(b.dataset.id!);
  });
  listEl.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const li = (e.target as Element).closest("li");
    const next = e.key === "ArrowDown" ? li?.nextElementSibling : li?.previousElementSibling;
    const b = next?.querySelector("button");
    if (!b) return;
    e.preventDefault();
    b.focus();
    void select(b.dataset.id!);
  });

  const step = (dir: 1 | -1) => {
    if (!current) return;
    setPlaying(false);
    seek((Math.round(playhead.ms / current.frameMs) + dir) * current.frameMs);
  };
  playBtn.addEventListener("click", () => setPlaying(!playhead.playing));
  $("back").addEventListener("click", () => step(-1));
  $("forward").addEventListener("click", () => step(1));
  seekEl.addEventListener("input", () => {
    setPlaying(false);
    seek(Number(seekEl.value));
  });
  $<HTMLSelectElement>("rate").addEventListener("change", (e) => {
    playhead.rate = Number((e.target as HTMLSelectElement).value);
  });
  $<HTMLInputElement>("loop").addEventListener("change", (e) => {
    playhead.loop = (e.target as HTMLInputElement).checked;
  });
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if ((e.target as Element).closest?.("input, select, button, a, summary")) return;
    if (e.key === " ") setPlaying(!playhead.playing);
    else if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else return;
    e.preventDefault();
  });

  for (const s of (skinsManifest as SkinsManifest).skins) skinEl.append(new Option(s.display_name, s.skin_id));
  skinEl.value = registry.defaultSkin ?? "mannequin";
  skinEl.addEventListener("change", () => {
    setSkin(skinEl.value).catch(() => showMessage("Couldn’t load that avatar."));
  });
  $<HTMLInputElement>("face").addEventListener("change", (e) => {
    faceWanted = (e.target as HTMLInputElement).checked;
    dirty = true;
  });

  const viewButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-yaw]")];
  const setYaw = (deg: number) => {
    yaw = ((((deg + 180) % 360) + 360) % 360) - 180;
    for (const b of viewButtons) b.setAttribute("aria-pressed", String(Math.abs(Number(b.dataset.yaw) - yaw) < 1));
    dirty = true;
  };
  for (const b of viewButtons) b.addEventListener("click", () => setYaw(Number(b.dataset.yaw)));
  let drag: { x: number; yaw: number } | null = null;
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, yaw };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag) setYaw(drag.yaw + (e.clientX - drag.x) * 0.5);
  });
  for (const type of ["pointerup", "pointercancel"] as const) canvas.addEventListener(type, () => (drag = null));

  // Frame loop ----------------------------------------------------------------
  let lastWall = performance.now();
  const frame = (wall: number) => {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, Math.max(0, (wall - lastWall) / 1000));
    lastWall = wall;
    const wasPlaying = playhead.playing;
    const t = playhead.tick(wall);
    if (!current || !renderer.avatar || (!wasPlaying && !dirty)) return;
    dirty = false;
    renderer.applyPose(current.sample(t));
    renderer.avatar.root.rotation.y = (yaw * Math.PI) / 180;
    // The close-up camera stays in front, so it only helps while the face is visible.
    renderer.faceInset = faceWanted && Math.abs(yaw) <= 50;
    renderer.render(dt);
    chart.setPosition(t);
    letterEl.textContent = current.letterAt(t) ?? "";
    if (wasPlaying || document.activeElement !== seekEl) seekEl.value = String(Math.round(t));
    const label = playhead.playing ? "Pause" : "Play";
    if (playBtn.textContent !== label) playBtn.textContent = label;
    timeEl.textContent = `${(t / 1000).toFixed(2)} / ${(current.durationMs / 1000).toFixed(2)} s`;
  };
  requestAnimationFrame(frame);

  // Start ---------------------------------------------------------------------
  const fromHash = (): string | null => {
    try {
      const id = decodeURIComponent(location.hash.slice(1)).toUpperCase();
      return byId.has(id) ? id : null;
    } catch {
      return null;
    }
  };
  window.addEventListener("hashchange", () => {
    const id = fromHash();
    if (id && id !== selected) void select(id);
  });
  setYaw(0);
  renderList();
  await setSkin(skinEl.value);
  const first = fromHash() ?? (byId.has("HELLO") ? "HELLO" : index.signs[0]?.id);
  if (first) {
    await select(first);
    // Scroll the list only: scrollIntoView would also scroll the page.
    const item = listEl.querySelector<HTMLElement>("[aria-current]");
    if (item) listEl.scrollTop += item.getBoundingClientRect().top - listEl.getBoundingClientRect().top - listEl.clientHeight / 2;
  }
}

main().catch((err: unknown) => {
  console.error(err);
  titleEl.textContent = "Sign Studio couldn’t start";
  showMessage("This page needs WebGL and a network connection. Try reloading, or use a recent version of Chrome, Edge, Firefox or Safari.");
});
