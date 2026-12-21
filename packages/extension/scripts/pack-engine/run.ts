/**
 * Command line of the engine checks used by the motion pipeline's pack repairs
 * (tools/motion-pipeline, `youtube4all-build-full-pack`). Run through ../pack-engine.mjs:
 *
 *   measure --pack DIR --out FILE [--signs FILE] [--avatar GLB]
 *     The sign check and the contact channels of every listed sign (default: the whole manifest).
 *   trace --clip FILE --out FILE [--step MS] [--avatar GLB]
 *     Every measured frame of one clip, with the way there and back.
 *   solve --jobs FILE --report FILE [--avatar GLB]
 *     Solves each job (see solve.ts) and writes its clip to the job's `out` path.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import type { SignClip } from "@youtube4all/sign-dsl";
import { measure, Probe } from "./probe";
import { solve, type SolveJob } from "./solve";

const DEFAULT_AVATAR = resolve(process.cwd(), "../../packs/asl-starter/avatars/woman-a.glb");

function option(args: string[], name: string, fallback?: string): string {
  const i = args.indexOf(`--${name}`);
  const value = i >= 0 ? args[i + 1] : fallback;
  if (value === undefined) throw new Error(`missing --${name}`);
  return value;
}

function readClip(path: string): SignClip {
  return JSON.parse(readFileSync(path, "utf8")) as SignClip;
}

/** Finite numbers only, so the reports stay valid JSON (Infinity: the channel was never measured). */
function finite(value: unknown): unknown {
  return JSON.parse(JSON.stringify(value, (_, v) => (typeof v === "number" && !Number.isFinite(v) ? null : v)));
}

function runMeasure(args: string[]): void {
  const pack = resolve(option(args, "pack"));
  const manifest = JSON.parse(readFileSync(resolve(pack, "manifest.json"), "utf8")) as { signs: { sign_id: string; clip_path: string }[] };
  const signsFile = args.includes("--signs") ? option(args, "signs") : undefined;
  const wanted = signsFile ? new Set(readFileSync(signsFile, "utf8").split(/\s+/).filter(Boolean)) : undefined;
  const probe = new Probe(resolve(option(args, "avatar", DEFAULT_AVATAR)));
  const out: Record<string, unknown> = {};
  const signs = manifest.signs.filter((s) => !wanted || wanted.has(s.sign_id));
  signs.forEach(({ sign_id, clip_path }, i) => {
    out[sign_id] = measure(probe, readClip(resolve(pack, clip_path)));
    if ((i + 1) % 100 === 0) console.log(`measured ${i + 1}/${signs.length}`);
  });
  writeFileSync(option(args, "out"), `${JSON.stringify(finite(out), null, 1)}\n`);
}

type JobFile = Omit<SolveJob, "clip" | "ref"> & { clip: string; ref?: string; out: string };

function runSolve(args: string[]): void {
  const jobs = JSON.parse(readFileSync(option(args, "jobs"), "utf8")) as JobFile[];
  const probe = new Probe(resolve(option(args, "avatar", DEFAULT_AVATAR)));
  const report: Record<string, unknown> = {};
  for (const job of jobs) {
    const started = Date.now();
    const result = solve(probe, { ...job, clip: readClip(job.clip), ref: job.ref ? readClip(job.ref) : undefined });
    writeFileSync(job.out, `${JSON.stringify(result.clip)}\n`);
    const { clip: _clip, ...summary } = result;
    report[job.sign] = { ...summary, seconds: Math.round((Date.now() - started) / 100) / 10 };
    console.log(job.sign, JSON.stringify(finite(report[job.sign])));
  }
  writeFileSync(option(args, "report"), `${JSON.stringify(finite(report), null, 1)}\n`);
}

function runTrace(args: string[]): void {
  const probe = new Probe(resolve(option(args, "avatar", DEFAULT_AVATAR)));
  const frames = probe.play(readClip(option(args, "clip")), Number(option(args, "step", "10")));
  writeFileSync(option(args, "out"), `${JSON.stringify(finite(frames))}\n`);
}

export function main(argv: string[]): void {
  const [command, ...args] = argv;
  if (command === "measure") runMeasure(args);
  else if (command === "trace") runTrace(args);
  else if (command === "solve") runSolve(args);
  else throw new Error("usage: pack-engine.mjs measure|trace|solve ...");
}
