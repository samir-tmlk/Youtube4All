#!/usr/bin/env node
/**
 * Records the avatar to clean videos with exact sign times, e.g. to test a sign
 * recognizer on it: plain background, fixed camera, fixed frame rate, no page
 * around it. Development tool only: it is not part of the extension.
 *
 *   npm run capture -- --signs HELLO,WATER --out ~/captures/starter
 *   npm run capture -- --pack asl-citizen-local --signs-file signs.txt --out ~/captures/citizen
 *   npm run capture -- --score score.json --out ~/captures/sentence
 *
 * What to record (one of):
 *   --signs A,B | --signs-file FILE (one per line) | --all   one video per sign
 *   --score FILE    one continuous video; a SignScore or an array of them
 * Options:
 *   --pack ID|DIR (default asl-starter; IDs are looked up in packs/ and datasets/packs/)
 *   --out DIR (default dist/capture), --avatar ID (default woman-a), --fps N (30),
 *   --size WxH (720x720), --background COLOR (#8f969e),
 *   --view full|webcam (full); webcam leaves out the bottom fifth, so that resting hands are
 *   out of sight as in most webcam recordings. Use it when videos are trimmed by hand visibility.
 *
 * Writes the .mp4 files and manifest.json. Needs Google Chrome (or CHROME=path) and ffmpeg.
 */

import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { openPage, packDir, readJson, serve } from "./capture/browser.mjs";

const HERE = resolve(import.meta.dirname, "..");
const BATCH = 15;
/** Share of the height kept by --view webcam: ends just above the resting hands. */
const WEBCAM_HEIGHT = 0.8;

function options() {
  const { values: o } = parseArgs({
    options: {
      signs: { type: "string" },
      "signs-file": { type: "string" },
      all: { type: "boolean" },
      score: { type: "string" },
      pack: { type: "string", default: "asl-starter" },
      out: { type: "string", default: join(HERE, "dist/capture") },
      avatar: { type: "string", default: "woman-a" },
      fps: { type: "string", default: "30" },
      size: { type: "string", default: "720x720" },
      background: { type: "string", default: "#8f969e" },
      view: { type: "string", default: "full" },
    },
  });
  if ([o.signs, o["signs-file"], o.all, o.score].filter(Boolean).length !== 1) {
    throw new Error("choose one of --signs, --signs-file, --all or --score");
  }
  const size = /^(\d+)x(\d+)$/.exec(o.size)?.slice(1).map(Number);
  if (!size || size.some((n) => n < 64 || n % 2)) throw new Error("--size must be WxH with even numbers");
  if (!["full", "webcam"].includes(o.view)) throw new Error("--view must be full or webcam");
  const videoHeight = o.view === "webcam" ? 2 * Math.round((size[1] * WEBCAM_HEIGHT) / 2) : size[1];
  const fps = Number(o.fps);
  if (!(fps >= 1 && fps <= 120)) throw new Error("--fps must be between 1 and 120");
  const dir = packDir(o.pack);
  const manifest = readJson(join(dir, "manifest.json"));
  const clips = new Map(manifest.signs.map((s) => [s.sign_id, join(dir, s.clip_path)]));
  let signs = null;
  if (!o.score) {
    const listed = o.all ? [...clips.keys()] : (o.signs ?? readFileSync(o["signs-file"], "utf8")).split(/[\s,]+/).filter(Boolean);
    signs = [...new Set(listed)];
    const unknown = signs.filter((id) => !clips.has(id));
    if (unknown.length > 0) throw new Error(`not in ${manifest.pack_id}: ${unknown.join(", ")}`);
    if (signs.length === 0) throw new Error("no signs given");
  }
  const scores = o.score ? [readJson(o.score)].flat() : null;
  return { ...o, out: resolve(o.out), width: size[0], height: size[1], videoHeight, fps, manifest, clips, signs, scores };
}

async function record(page, frames, { fps, width, videoHeight }, file) {
  const ffmpeg = spawn(
    "ffmpeg",
    ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps), "-c:v", "mjpeg", "-i", "-"].concat(
      ["-vf", `crop=${width}:${videoHeight}:0:0`, "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", file],
    ),
    { stdio: ["pipe", "inherit", "inherit"] },
  );
  ffmpeg.stdin.on("error", () => {}); // reported through the exit code
  const ended = new Promise((done, failed) => {
    ffmpeg.on("error", failed);
    ffmpeg.on("close", (code) => (code === 0 ? done() : failed(new Error(`ffmpeg failed (${code}) on ${file}`))));
  });
  const feed = async () => {
    for (let i = 0; i < frames; i += BATCH) {
      for (const jpeg of await page.call("frames", i, Math.min(frames, i + BATCH))) ffmpeg.stdin.write(Buffer.from(jpeg, "base64"));
    }
    ffmpeg.stdin.end();
  };
  await Promise.all([ended, feed()]);
}

async function main() {
  const o = options();
  mkdirSync(o.out, { recursive: true });
  const server = await serve(o.clips);
  let page;
  try {
    page = await openPage(`http://127.0.0.1:${server.httpServer.address().port}/`);
    await page.call("setUp", { skin: o.avatar, width: o.width, height: o.height, fps: o.fps, background: o.background });
    const common = {
      version: "1.0",
      mode: o.scores ? "score" : "signs",
      pack_id: o.manifest.pack_id,
      license: o.manifest.license,
      avatar: o.avatar,
      fps: o.fps,
      width: o.width,
      height: o.videoHeight,
      view: o.view,
    };
    let result;
    if (o.scores) {
      const file = `${basename(o.score).replace(/\.json$/, "")}.mp4`;
      const { frames, durationMs, tokens } = await page.call("scores", o.scores);
      await record(page, frames, o, join(o.out, file));
      result = { ...common, file, frames, duration_ms: durationMs, tokens };
      const spelled = tokens.filter((t) => t.kind === "fingerspell").map((t) => t.text);
      if (spelled.length > 0) console.log(`Fingerspelled: ${spelled.join(", ")}`);
    } else {
      const signs = [];
      for (const [i, id] of o.signs.entries()) {
        const { frames, durationMs, tokens } = await page.call("sign", id);
        const file = `${id}.mp4`;
        await record(page, frames, o, join(o.out, file));
        const { start_ms, end_ms, dominant_hand } = tokens[0];
        signs.push({ sign_id: id, file, frames, duration_ms: durationMs, fps: o.fps, stroke: { start_ms, end_ms }, dominant_hand });
        if ((i + 1) % 25 === 0) console.log(`${i + 1}/${o.signs.length}`);
      }
      result = { ...common, signs };
    }
    const manifest = join(o.out, "manifest.json");
    writeFileSync(manifest, `${JSON.stringify(result, null, 2)}\n`);
    console.log(`${o.scores ? 1 : o.signs.length} video(s) and ${manifest}`);
    if (/NONCOMMERCIAL|-NC/i.test(common.license)) console.log(`Licence ${common.license}: do not commit or publish these videos.`);
  } finally {
    await page?.close();
    await server.close();
  }
}

main().catch((e) => {
  console.error(`capture: ${e.message}`);
  process.exit(1);
});
