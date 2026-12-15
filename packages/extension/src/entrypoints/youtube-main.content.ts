/**
 * MAIN-world content script: hooks the YouTube player's timedtext requests
 * at document_start and proactively requests the current caption track after
 * each SPA navigation. Runs in the page's JS world, so it has no extension
 * API access and only talks to the isolated script via window.postMessage.
 */

import { defineContentScript } from "wxt/utils/define-content-script";
import { installTimedtextHook, prefetchCaptionTrack } from "@/core/captions/mainWorldHook";

export default defineContentScript({
  matches: ["https://www.youtube.com/*"],
  world: "MAIN",
  runAt: "document_start",
  allFrames: false,
  main() {
    installTimedtextHook(window);
    const lang = (navigator.language || "en").split("-")[0]!.toLowerCase();
    const prefetch = () => {
      // Give the player a moment to load the new player response.
      setTimeout(() => void prefetchCaptionTrack(window, lang), 1200);
    };
    document.addEventListener("yt-navigate-finish", prefetch);
  },
});
