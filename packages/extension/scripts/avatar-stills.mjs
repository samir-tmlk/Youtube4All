#!/usr/bin/env node
/**
 * Draws picture sheets of the realistic avatars for judging their look, under the extension's own light.
 * Development tool only: it is not part of the extension.
 *
 *   npm run stills -- --out ~/captures/stills
 *   npm run stills -- --out ~/captures/stills --only hands,small --avatars woman-b
 *
 *   npm run stills -- --out ~/captures/stills --sheet my-sheet.json
 *
 * --sheet draws one sheet of your own (see Sheet in src/capture/stills.ts), named after the file.
 * Sheets: full and small (the overlay at full size and at 300 px high), shapes (every face shape at full
 * strength, one sheet per avatar), face, hands, body. Needs Google Chrome (or CHROME=path).
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { openPage, packDir, readJson, serve } from "./capture/browser.mjs";

const { values: o } = parseArgs({
  options: {
    out: { type: "string" },
    avatars: { type: "string", default: "woman-a,woman-b" },
    only: { type: "string" },
    background: { type: "string", default: "#8f969e" },
    sheet: { type: "string" },
  },
});
if (!o.out) throw new Error("--out DIR is required");
const avatars = o.avatars.split(",");
const wanted = o.only?.split(",");

/** One row per entry, one column per avatar. */
const sideBySide = (width, height, rows, columns = 1) => {
  const stills = [];
  for (let i = 0; i < rows.length; i += columns) {
    for (const row of rows.slice(i, i + columns)) for (const avatar of avatars) stills.push({ avatar, ...row, label: `${avatar}  ${row.label}` });
  }
  return { columns: avatars.length * columns, width, height, stills };
};

const sheets = o.sheet ? { [basename(o.sheet, ".json")]: readJson(o.sheet) } : {
  full: sideBySide(900, 900, [{ label: "waiting", view: "overlay" }, { label: "HELP", view: "overlay", sign: "HELP" }]),
  small: sideBySide(
    300,
    300,
    [{ label: "waiting" }, ...["MOM", "HAPPY", "SAD", "FRIEND", "PLEASE"].map((sign) => ({ label: sign, sign }))].map((r) => ({ ...r, view: "overlay" })),
    3,
  ),
  body: sideBySide(520, 900, [
    { label: "body", view: "body" },
    { label: "HELP", view: "body", sign: "HELP" },
  ], 2),
  face: sideBySide(560, 560, [
    { label: "face", view: "face" },
    { label: "three-quarter", view: "profile" },
    { label: "hair", view: "head" },
    { label: "smile", view: "face", shapes: { mouthSmileLeft: 0.8, mouthSmileRight: 0.8, cheekSquintLeft: 0.5, cheekSquintRight: 0.5 } },
    { label: "jawOpen", view: "mouth", shapes: { jawOpen: 1 } },
    { label: "blink", view: "face", shapes: { eyeBlinkLeft: 1, eyeBlinkRight: 1 } },
  ], 2),
  hands: sideBySide(440, 440, [
    ...["S", "A", "5", "V", "C", "O"].map((spell) => ({ label: `letter ${spell}`, view: "rightHand", spell })),
    { label: "HELP", view: "rightHand", sign: "HELP" },
    { label: "FRIEND", view: "rightHand", sign: "FRIEND" },
  ], 2),
  sleeves: sideBySide(560, 560, ["MOM", "HAPPY", "FINISH", "HELP"].map((sign) => ({ label: sign, view: "sleeves", sign })), 2),
};
const shapeSheet = (avatar, names) => ({
  columns: 9,
  width: 250,
  height: 250,
  stills: ["neutral", ...names].map((s) => ({ avatar, label: s, view: "face", shapes: s === "neutral" ? {} : { [s]: 1 } })),
});

const out = resolve(o.out);
mkdirSync(out, { recursive: true });
const dir = packDir("asl-starter");
const server = await serve(new Map(readJson(join(dir, "manifest.json")).signs.map((s) => [s.sign_id, join(dir, s.clip_path)])));
let page;
try {
  page = await openPage(`http://127.0.0.1:${server.httpServer.address().port}/stills.html`, "avatarStills");
  const names = await page.call("shapeNames");
  if (!o.sheet) for (const avatar of avatars) sheets[`shapes-${avatar}`] = shapeSheet(avatar, names);
  for (const [name, sheet] of Object.entries(sheets)) {
    if (wanted && !wanted.some((w) => name === w || name.startsWith(`${w}-`))) continue;
    const file = join(out, `${name}.png`);
    writeFileSync(file, Buffer.from(await page.call("draw", { ...sheet, background: o.background }), "base64"));
    console.log(file);
  }
} finally {
  await page?.close();
  await server.close();
}
