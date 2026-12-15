/**
 * MAIN-world content script: hooks the YouTube player's timedtext requests at
 * document_start and serves caption requests from the isolated content script
 * (replaying buffered captures, or asking the player to load a track). Runs in
 * the page's JS world, so it has no extension API access and only talks to the
 * isolated script via window.postMessage.
 */

import { defineContentScript } from "wxt/utils/define-content-script";
import { installCaptionBridge } from "@/core/captions/mainWorldHook";

export default defineContentScript({
  matches: ["https://www.youtube.com/*"],
  world: "MAIN",
  runAt: "document_start",
  allFrames: false,
  main() {
    installCaptionBridge(window);
  },
});
