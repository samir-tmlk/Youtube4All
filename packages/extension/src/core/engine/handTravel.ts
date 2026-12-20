/**
 * How a hand gets from one letter to the next without a finger passing through
 * another: who moves first, how much the fingers loosen on the way, and
 * whether the thumb swings out around them. `npm run solve:alphabet` picks a
 * route for every pair of letters.
 */

import { clamp01, lerp, smoothstep } from "../math/quat";
import type { FingerAngles, HandAngles, ThumbAngles } from "./handModel";

type Span = readonly [from: number, to: number];

const FINGERS = ["index", "middle", "ring", "little"] as const;

export interface Route {
  /** Parts of the way (0..1) during which fingers open and close. */
  opening: Span;
  closing: Span;
  /** The thumb goes straight to its new place, or waits aside in between. */
  thumb: { straight: Span } | { leaves: Span; lands: Span; aside: ThumbAngles };
  /** How many fingers, from the index on, loosen halfway to let the thumb through, and how far (0..1). */
  loose: number;
  loosen: number;
}

const FINGER_SPANS: readonly (readonly [Span, Span])[] = [
  [[0, 0.8], [0.2, 1]],
  [[0, 0.6], [0.4, 1]],
  [[0, 0.65], [0, 0.65]],
  [[0.35, 1], [0.35, 1]],
];
const STRAIGHT: readonly Span[] = [[0.1, 0.9], [0, 0.6], [0.4, 1], [0.2, 0.75]];
/** Places where the thumb is out of the way: beside the hand, or in front of the fingers. */
const ASIDE: readonly ThumbAngles[] = [[58, 34, 0, 20, 25], [45, 62, 0, 10, 20], [62, 30, 0, 5, 5]];
const LEAVES: readonly Span[] = [[0, 0.45], [0.2, 0.5], [0, 0.3]];
const LANDS: readonly Span[] = [[0.5, 1], [0.45, 0.75], [0.7, 1]];

/** Every way to travel, the least effort first. */
export const ROUTES: readonly Route[] = [
  { loose: 0, loosen: 0 },
  ...[0.4, 0.7, 1].flatMap((loosen) => [1, 2, 3, 4].map((loose) => ({ loose, loosen }))),
]
  .flatMap((fingers) =>
    FINGER_SPANS.flatMap(([opening, closing]) =>
      [...STRAIGHT.map((straight) => ({ straight })), ...ASIDE.flatMap((aside) => LEAVES.flatMap((leaves) => LANDS.map((lands) => ({ leaves, lands, aside }))))].map((thumb) => ({ ...fingers, opening, closing, thumb })),
    ),
  )
  .map((route, order) => ({ route, effort: route.loosen * (1 + 0.2 * route.loose) + ("leaves" in route.thumb ? 0.5 : 0), order }))
  .sort((a, b) => a.effort - b.effort || a.order - b.order)
  .map(({ route }) => route);

const LOOSE: FingerAngles = [18, 0, 30, 18];
/** A finger this far sideways lies across its neighbour (R). */
const CROSSED_DEG = 10;

const during = ([from, to]: Span, t: number) => smoothstep(clamp01((t - from) / (to - from)));
/** Up by a third of the way, down again in the last third. */
const halfway = (t: number) => smoothstep(clamp01(Math.min(t, 1 - t) * 3));

/** The hand `t` (0..1) of the way from `a` to `b`. */
export function travel(a: HandAngles, b: HandAngles, route: Route, t: number): HandAngles {
  const crosses = (h: HandAngles) => h.middle[1] > CROSSED_DEG;
  // Fingers are crossed last and uncrossed first.
  const sideways: Span = crosses(a) === crosses(b) ? [0, 1] : crosses(b) ? [0.6, 1] : [0, 0.4];
  const loosen = route.loosen * halfway(t);
  const finger = (key: (typeof FINGERS)[number], nth: number): FingerAngles => {
    const from = a[key];
    const to = b[key];
    const opens = to[0] + to[2] < from[0] + from[2];
    const k = during(opens ? route.opening : route.closing, t);
    const bend = (i: 0 | 2 | 3) => {
      const v = lerp(from[i], to[i], k);
      // Only a bent finger has anything to loosen.
      return nth < route.loose ? lerp(v, Math.min(v, LOOSE[i]), loosen) : v;
    };
    return [bend(0), lerp(from[1], to[1], during(sideways, t)), bend(2), bend(3)];
  };
  const way = route.thumb;
  const [leaves, lands] = "straight" in way ? [0, during(way.straight, t)] : [during(way.leaves, t), during(way.lands, t)];
  const aside = "straight" in way ? a.thumb : way.aside;
  const thumb = a.thumb.map((v, i) => lerp(lerp(v, aside[i]!, leaves), b.thumb[i]!, lands)) as unknown as ThumbAngles;
  const [index, middle, ring, little] = FINGERS.map(finger) as [FingerAngles, FingerAngles, FingerAngles, FingerAngles];
  return { index, middle, ring, little, thumb };
}
