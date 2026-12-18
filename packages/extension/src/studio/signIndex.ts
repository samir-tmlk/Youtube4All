/**
 * The static sign index behind Sign Studio. Built once at build time (see
 * `vite.studio.config.ts`), so the page loads one small JSON file and fetches
 * clips on demand.
 */

import type { DominantHand, PackManifest, SignClip } from "@youtube4all/sign-dsl";
import { type ClipQuality, analyzeClip } from "./quality";

export interface SignEntry {
  id: string;
  label: string;
  words: string[];
  origin: "mocap" | "authored";
  license: string;
  hand: DominantHand;
  quality: ClipQuality;
}

export interface SignIndex {
  packName: string;
  signs: SignEntry[];
}

/** Only these licences may be redistributed on a public page. */
export const PUBLISHABLE_LICENSES: ReadonlySet<string> = new Set(["CC0-1.0", "CC-BY-4.0"]);

/** Readable glosses for dataset ids that run several words together. */
const LABELS: Record<string, string> = {
  CALLONPHONE: "CALL ON PHONE",
  FRENCHFRIES: "FRENCH FRIES",
  GLASSWINDOW: "GLASS WINDOW",
  HAVETO: "HAVE TO",
  HESHEIT: "HE / SHE / IT",
  ICECREAM: "ICE CREAM",
  MINEMY: "MINE / MY",
};

export function signLabel(id: string): string {
  return LABELS[id] ?? id.replace(/_/g, " ");
}

/** Builds the index from publishable clips; manifest signs without one are left out. */
export function buildSignIndex(manifest: PackManifest, clips: ReadonlyMap<string, SignClip>): SignIndex {
  const signs: SignEntry[] = [];
  for (const s of manifest.signs) {
    const clip = clips.get(s.sign_id);
    if (!clip || !PUBLISHABLE_LICENSES.has(clip.license)) continue;
    signs.push({
      id: s.sign_id,
      label: signLabel(s.sign_id),
      words: s.aliases,
      origin: clip.source === "procedural" ? "authored" : "mocap",
      license: clip.license,
      hand: clip.anchor_hand ?? "right",
      quality: analyzeClip(clip),
    });
  }
  signs.sort((a, b) => a.label.localeCompare(b.label, "en"));
  return { packName: manifest.display_name, signs };
}

export type SignFilter = "all" | "mocap" | "authored" | "flagged";

export function matchesFilter(s: SignEntry, filter: SignFilter): boolean {
  if (filter === "all") return true;
  if (filter === "flagged") return s.quality.issues.length > 0;
  return s.origin === filter;
}

const fold = (v: string) => v.toLowerCase().replace(/[_\s]+/g, " ").trim();

/** Matches glosses and English words: exact, then prefix, then substring hits. */
export function searchSigns(signs: readonly SignEntry[], query: string, filter: SignFilter = "all"): SignEntry[] {
  const pool = signs.filter((s) => matchesFilter(s, filter));
  const q = fold(query);
  if (!q) return pool;
  const rank = (s: SignEntry): number => {
    const names = [fold(s.id), fold(s.label)];
    const words = s.words.map(fold);
    if (names.includes(q)) return 0;
    if (words.includes(q)) return 1;
    if (names.some((n) => n.startsWith(q))) return 2;
    if (words.some((w) => w.startsWith(q))) return 3;
    if (q.length >= 3 && [...names, ...words].some((w) => w.includes(q))) return 4;
    return -1;
  };
  return pool
    .map((s) => ({ s, r: rank(s) }))
    .filter((x) => x.r >= 0)
    .sort((a, b) => a.r - b.r)
    .map((x) => x.s);
}
