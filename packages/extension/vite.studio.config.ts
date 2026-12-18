/**
 * Builds Sign Studio as a static site in `dist/studio` (any static host works:
 * asset URLs are relative, so a sub-path such as GitHub Pages' is fine).
 *
 * Only clips that are committed to git AND carry a redistributable licence are
 * published. Locally generated clips from research datasets never reach the site.
 */

import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { basename, resolve } from "node:path";
import type { PackManifest, SignClip } from "@youtube4all/sign-dsl";
import { type Plugin, defineConfig, runnerImport } from "vite";

const here = import.meta.dirname;
const repoRoot = resolve(here, "../..");
const packDir = resolve(repoRoot, "packs/asl-starter");
const alias = {
  "@sign-dsl": resolve(repoRoot, "packages/sign-dsl"),
  "@avatars": resolve(packDir, "avatars"),
  "@": resolve(here, "src"),
};

/** Avatar files (and their licence texts) served next to the page under /avatars/. */
const avatarFiles = () => readdirSync(alias["@avatars"]).filter((f) => f.endsWith(".glb") || f.endsWith(".vrm") || f.endsWith(".txt"));

interface PackAssets {
  index: string;
  clips: Map<string, string>;
}

async function loadPack(): Promise<PackAssets> {
  const { module } = await runnerImport<typeof import("./src/studio/signIndex")>(
    resolve(here, "src/studio/signIndex.ts"),
    { configFile: false, root: here, resolve: { alias }, logLevel: "error" },
  );
  const tracked = new Set(
    execFileSync("git", ["ls-files", "-z", "--", "clips"], { cwd: packDir, encoding: "utf8" })
      .split("\0")
      .filter(Boolean)
      .map((f) => basename(f)),
  );
  const manifest = JSON.parse(readFileSync(resolve(packDir, "manifest.json"), "utf8")) as PackManifest;
  const raw = new Map<string, string>();
  const parsed = new Map<string, SignClip>();
  for (const s of manifest.signs) {
    if (!tracked.has(basename(s.clip_path))) continue;
    const text = readFileSync(resolve(packDir, s.clip_path), "utf8");
    raw.set(s.sign_id, text);
    parsed.set(s.sign_id, JSON.parse(text) as SignClip);
  }
  const index = module.buildSignIndex(manifest, parsed);
  if (index.signs.length === 0) throw new Error("Sign Studio: no publishable clips found");
  const skipped = manifest.signs.length - index.signs.length;
  if (skipped > 0) console.warn(`Sign Studio: skipped ${skipped} untracked or non-redistributable sign(s)`);
  return {
    index: JSON.stringify(index),
    clips: new Map(index.signs.map((s) => [s.id, raw.get(s.id)!])),
  };
}

function signPack(): Plugin {
  return {
    name: "sign-studio-pack",
    async configureServer(server) {
      const pack = await loadPack();
      server.middlewares.use((req, res, next) => {
        const path = decodeURIComponent((req.url ?? "").split("?")[0]!);
        const avatar = /^\/avatars\/([\w.-]+)$/.exec(path)?.[1];
        if (avatar && avatarFiles().includes(avatar)) return void res.end(readFileSync(resolve(alias["@avatars"], avatar)));
        const clip = /^\/clips\/([A-Z0-9_]+)\.json$/.exec(path);
        const body = path === "/signs.json" ? pack.index : clip ? pack.clips.get(clip[1]!) : undefined;
        if (body === undefined) return next();
        res.setHeader("Content-Type", "application/json");
        res.end(body);
      });
    },
    async generateBundle() {
      const pack = await loadPack();
      this.emitFile({ type: "asset", fileName: "signs.json", source: pack.index });
      for (const [id, source] of pack.clips) this.emitFile({ type: "asset", fileName: `clips/${id}.json`, source });
      for (const f of avatarFiles()) this.emitFile({ type: "asset", fileName: `avatars/${f}`, source: readFileSync(resolve(alias["@avatars"], f)) });
      this.emitFile({
        type: "asset",
        fileName: "ATTRIBUTION.md",
        source: readFileSync(resolve(packDir, "ATTRIBUTION.md"), "utf8"),
      });
    },
  };
}

export default defineConfig({
  root: resolve(here, "src/studio"),
  base: "./",
  publicDir: false,
  resolve: { alias },
  plugins: [signPack()],
  server: { fs: { allow: [repoRoot] } },
  build: {
    outDir: resolve(here, "dist/studio"),
    emptyOutDir: true,
    // three.js is large; this is expected for a 3D page.
    chunkSizeWarningLimit: 1200,
    reportCompressedSize: false,
  },
});
