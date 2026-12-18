#!/usr/bin/env node
/**
 * Generates or edits character concept art with Meta's Muse Image API
 * (https://dev.meta.ai/docs/muse-image). Development tool only: it is not part
 * of the extension. Meta bills each returned image ($0.01 in December 2026).
 *
 *   node scripts/muse-image.mjs --prompt-file front.txt --out ~/Pictures/characters/front
 *   node scripts/muse-image.mjs --prompt-file turnaround.txt --ref front-1.png --out turnaround
 *
 * Options: --prompt TEXT | --prompt-file FILE, --out PREFIX, --ref IMAGE (repeatable),
 *          --size WxH (default 1536x1536), --n 1..4 (default 1), --dry-run
 *
 * The API key is read from MODEL_API_KEY or, on macOS, from the Keychain item
 * "muse-api-key". It is never printed or written to disk.
 */

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, extname, resolve } from "node:path";
import { parseArgs } from "node:util";

const API = "https://api.meta.ai/v1/images";
const MODEL = "muse-image-2.0";
const USD_PER_IMAGE = 0.01;
const MIME = { ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp" };

function fail(message) {
  console.error(`muse-image: ${message}`);
  process.exit(1);
}

function apiKey() {
  if (process.env.MODEL_API_KEY) return process.env.MODEL_API_KEY.trim();
  try {
    const args = ["find-generic-password", "-s", "muse-api-key", "-w"];
    return execFileSync("security", args, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  } catch {
    return fail('no API key. Store it with: security add-generic-password -a "$USER" -s muse-api-key -w');
  }
}

const { values: opt } = parseArgs({
  options: {
    prompt: { type: "string" },
    "prompt-file": { type: "string" },
    out: { type: "string" },
    ref: { type: "string", multiple: true, default: [] },
    size: { type: "string", default: "1536x1536" },
    n: { type: "string", default: "1" },
    "dry-run": { type: "boolean", default: false },
  },
});

const prompt = (opt.prompt ?? (opt["prompt-file"] ? readFileSync(opt["prompt-file"], "utf8") : "")).trim();
const n = Number(opt.n);
if (!prompt) fail("give --prompt or --prompt-file");
if (!opt.out) fail("give --out PREFIX");
if (!/^\d+x\d+$/.test(opt.size)) fail("--size must look like 1536x1536");
if (!Number.isInteger(n) || n < 1 || n > 4) fail("--n must be 1 to 4");
if (opt.ref.length > 10) fail("at most 10 --ref images");

const body = { model: MODEL, prompt, size: opt.size, n, output_format: "png" };
if (opt.ref.length > 0) {
  body.images = opt.ref.map((file) => {
    const type = MIME[extname(file).toLowerCase()] ?? fail(`unsupported image type: ${file}`);
    return { image_url: `data:${type};base64,${readFileSync(file).toString("base64")}` };
  });
}
const targets = Array.from({ length: n }, (_, i) => resolve(`${opt.out}-${i + 1}.png`));
for (const file of targets) if (existsSync(file)) fail(`refusing to overwrite ${file}`);

const url = `${API}/${opt.ref.length > 0 ? "edits" : "generations"}`;
console.log(`${url} | ${MODEL} ${opt.size} x${n} | ${opt.ref.length} reference(s) | about $${(n * USD_PER_IMAGE).toFixed(2)}`);
if (opt["dry-run"]) process.exit(0);

// No automatic retry: a request that timed out may still have been billed.
const response = await fetch(url, {
  method: "POST",
  headers: { Authorization: `Bearer ${apiKey()}`, "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
if (!response.ok) fail(`HTTP ${response.status}: ${(await response.text()).slice(0, 800)}`);

const { data = [] } = await response.json();
if (data.length === 0) fail("the API returned no image");
data.forEach((image, i) => {
  const file = targets[i] ?? resolve(`${opt.out}-${i + 1}.png`);
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, Buffer.from(image.b64_json, "base64"), { flag: "wx" });
  console.log(`saved ${file}`);
});
