/** The realistic avatars the extension ships. Every test about a realistic avatar runs on each of them. */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const DIR = resolve(__dirname, "../../../../packs/asl-starter/avatars");

export interface ShippedAvatar {
  id: string;
  path: string;
}

const { skins } = JSON.parse(readFileSync(resolve(DIR, "skins.json"), "utf8")) as { skins: { skin_id: string; kind: string; file?: string }[] };

export const AVATARS: ShippedAvatar[] = skins.filter((s) => s.kind === "mhr").map((s) => ({ id: s.skin_id, path: resolve(DIR, s.file!) }));
