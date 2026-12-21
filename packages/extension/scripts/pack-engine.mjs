// Engine checks and solvers for the pack repairs of tools/motion-pipeline: see pack-engine/run.ts.
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const repo = fileURLToPath(new URL("../../..", import.meta.url));
process.chdir(root);
const vite = await createServer({
  root,
  configFile: false,
  logLevel: "error",
  resolve: { alias: { "@sign-dsl": join(repo, "packages/sign-dsl"), "@avatars": join(repo, "packs/asl-starter/avatars"), "@": join(root, "src") } },
  server: { middlewareMode: true, ws: false },
  optimizeDeps: { noDiscovery: true },
  appType: "custom",
});
try {
  const { main } = await vite.ssrLoadModule("/scripts/pack-engine/run.ts");
  main(process.argv.slice(2));
} finally {
  await vite.close();
}
