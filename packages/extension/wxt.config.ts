import { readdirSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig } from "wxt";

const repoRoot = resolve(__dirname, "../..");
const avatarsDir = resolve(repoRoot, "packs/asl-starter/avatars");

/**
 * WXT configuration for the Youtube4All MV3 extension.
 *
 * Everything is bundled locally (no CDN, no remote code), which keeps the
 * extension compliant with the default MV3 extension-pages CSP.
 */
export default defineConfig({
  srcDir: "src",
  outDir: "dist",
  imports: false,
  manifestVersion: 3,
  manifest: {
    name: "Youtube4All — Sign Language Avatar",
    short_name: "Youtube4All",
    description:
      "Open-source 3D sign language avatar overlay for YouTube captions (VRM 1.0, ASL fingerspelling, mock and live translation).",
    permissions: ["storage"],
    host_permissions: [
      "https://www.youtube.com/*",
      "http://127.0.0.1/*",
      "http://localhost/*",
    ],
    content_security_policy: {
      extension_pages: "script-src 'self'; object-src 'self'",
    },
    web_accessible_resources: [
      {
        resources: ["avatars/*"],
        matches: ["https://www.youtube.com/*"],
      },
    ],
  },
  hooks: {
    // Ship every skin asset of the pack (VRM files, skins.json) under /avatars/.
    "build:publicAssets": (_wxt, files) => {
      for (const name of readdirSync(avatarsDir)) {
        const abs = resolve(avatarsDir, name);
        if (statSync(abs).isFile() && !name.endsWith(".md")) {
          files.push({ absoluteSrc: abs, relativeDest: `avatars/${name}` });
        }
      }
    },
  },
  vite: () => ({
    resolve: {
      alias: {
        "@sign-dsl": resolve(repoRoot, "packages/sign-dsl"),
        "@avatars": resolve(repoRoot, "packs/asl-starter/avatars"),
      },
    },
    server: {
      fs: { allow: [repoRoot] },
    },
    build: {
      // three.js is large; this is expected for a 3D content script.
      chunkSizeWarningLimit: 2000,
    },
  }),
});
