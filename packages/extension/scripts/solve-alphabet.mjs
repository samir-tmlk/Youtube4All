// Works out the fingers of every letter and writes src/core/engine/alphabet.ts.
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
process.chdir(root);
const vite = await createServer({ root, configFile: false, logLevel: "error", resolve: { alias: { "@sign-dsl": fileURLToPath(new URL("../../sign-dsl", import.meta.url)) } }, server: { middlewareMode: true, ws: false }, optimizeDeps: { noDiscovery: true }, appType: "custom" });
try {
  await vite.ssrLoadModule("/scripts/alphabet/run.ts");
} finally {
  await vite.close();
}
