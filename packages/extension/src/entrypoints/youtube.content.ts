/**
 * Isolated-world content script: overlay, 3D engine and translation pipeline.
 */

import { defineContentScript } from "wxt/utils/define-content-script";
import { YoutubeSignController } from "@/core/content/youtubeController";

export default defineContentScript({
  matches: ["https://www.youtube.com/*"],
  runAt: "document_idle",
  allFrames: false,
  main() {
    void new YoutubeSignController().start().catch((err: unknown) => {
      console.error("[Youtube4All] failed to start", err);
    });
  },
});
