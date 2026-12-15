import { resolve } from "node:path";
import { defineConfig } from "vitest/config";

const repoRoot = resolve(import.meta.dirname, "../..");

export default defineConfig({
  resolve: {
    alias: {
      "@sign-dsl": resolve(repoRoot, "packages/sign-dsl"),
      "@avatars": resolve(repoRoot, "packs/asl-starter/avatars"),
      "@": resolve(import.meta.dirname, "src"),
    },
  },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
  },
});
