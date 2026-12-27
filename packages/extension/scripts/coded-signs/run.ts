/**
 * Writes the signs described in signs.ts into the starter pack.
 *
 *   node scripts/coded-signs.mjs [--signs I,YOU] [--pack DIR]
 *
 * Prints for each sign how far the hand is from where it should be, the strongest bend of the wrist, and
 * the deepest overlap of the hands with each other and with the body.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { SIGNS } from "./signs";
import { Solver } from "./solve";

export function main(args: string[]): void {
  const { values } = parseArgs({ args, options: { signs: { type: "string" }, pack: { type: "string", default: resolve(process.cwd(), "../../packs/asl-starter") } } });
  const wanted = values.signs?.split(",");
  const pack = resolve(values.pack!);
  const manifestPath = join(pack, "manifest.json");
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8")) as { signs: { sign_id: string; clip_path: string; duration_ms: number }[] };
  const solver = new Solver(resolve(process.cwd(), "../../packs/asl-starter/avatars/woman-a.glb"));
  for (const spec of SIGNS) {
    if (wanted && !wanted.includes(spec.id)) continue;
    const entry = manifest.signs.find((s) => s.sign_id === spec.id);
    if (!entry) throw new Error(`${spec.id} is not in the pack`);
    const { clip, report } = solver.build(spec);
    writeFileSync(join(pack, entry.clip_path), `${JSON.stringify(clip, null, 2)}\n`);
    entry.duration_ms = clip.duration_ms;
    console.log(report);
  }
  writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
}
