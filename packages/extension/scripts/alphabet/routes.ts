/** Picks the easiest way between two letters on which the fingers stay out of each other. */

import { type HandAngles, handBones, handOverlap } from "../../src/core/engine/handModel";
import { ROUTES, travel } from "../../src/core/engine/handTravel";

/** Overlap that soft skin hides (m). */
const HIDDEN = 0.002;
/** In an order that finds collisions early. */
const CHECKS = [0.5, 0.3, 0.7, 0.4, 0.6, 0.2, 0.8, 0.1, 0.9, 0.25, 0.75, 0.35, 0.65, 0.45, 0.55, 0.15, 0.85, 0.05, 0.95];

let worstOfAll = 0;

export function bestRoute(from: HandAngles, to: HandAngles): number {
  let best = 0;
  let least = Infinity;
  for (const [i, route] of ROUTES.entries()) {
    let worst = 0;
    for (const t of CHECKS) {
      worst = Math.max(worst, handOverlap(handBones(travel(from, to, route, t))).depth);
      if (worst >= least) break;
    }
    if (worst < least) [least, best] = [worst, i];
    if (least <= HIDDEN) break;
  }
  if (least > worstOfAll) {
    worstOfAll = least;
    console.log(`deepest overlap on the way so far: ${(least * 1000).toFixed(1)} mm`);
  }
  return best;
}
