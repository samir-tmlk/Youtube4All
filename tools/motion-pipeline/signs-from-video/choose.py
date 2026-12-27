"""Pick one signer per sign: the one who signs most like the others, among those that were read cleanly. Writes run/choice.json."""

import collections
import itertools
import json
import pickle
import re

import numpy as np

import paths

RUN = paths.RUN
R = {k: v for k, v in pickle.load(open(RUN + "measure.pkl", "rb")).items() if "error" not in v}
pack = [s["sign_id"] for s in json.load(open(paths.BASE + "manifest.json"))["signs"]]
MIRROR = np.diag([-1.0, 1, 1])


def series(v, flip):
    """Hands as (place, palm direction, fingertips) at 24 moments, dominant hand first; flip mirrors a left-handed signer."""
    out = []
    for side in ("left", "right") if flip else ("right", "left"):
        c, f, tips = v["feat"][side]
        k = np.linspace(0, len(c) - 1, 24).round().astype(int)
        c, f, tips = c[k], f[k], tips[k]
        if flip:
            c = c * [-1, 1, 1]
            f = MIRROR @ f @ np.diag([1, -1.0, 1])
            tips = tips * [1, -1, 1]
        out.append((c, f, tips, v["active"][side]))
    return out


def flips(names):
    """Which recordings to mirror for a right-handed avatar. One-handed: the hand used. Two-handed: the choice that makes the
    signers agree best; P16 leads with the left hand, the others with the right (P40 and P49 use the left only in one-handed signs)."""
    single = {
        n: R[n]["active"]["left"]
        for n in names
        if R[n]["active"]["left"] != R[n]["active"]["right"]
    }
    free = [n for n in names if n not in single]
    both = {n: [series(R[n], f) for f in (False, True)] for n in free}
    gap = {
        (a, x, b, y): distance(both[a][x], both[b][y])
        for i, a in enumerate(free)
        for b in free[i + 1 :]
        for x in (0, 1)
        for y in (0, 1)
    }
    best = min(
        itertools.product((0, 1), repeat=len(free)),
        key=lambda c: (
            sum(
                gap[a, c[i], b, c[i + 1 + j]]
                for i, a in enumerate(free)
                for j, b in enumerate(free[i + 1 :])
            )
            / max(1, len(free) - 1)
            + 0.25 * sum(x != (n.split("~")[2] == "P16") for x, n in zip(c, free))
        ),
    )
    return {**single, **{n: bool(x) for n, x in zip(free, best)}}


def distance(a, b):
    """Average difference after aligning the timing: 1 is about 10 cm of place, 45 degrees of palm, or 4 cm of fingertips."""
    cost = np.zeros((24, 24))
    used = 0
    for (c, f, t, on), (c2, f2, t2, on2) in zip(a, b):
        if not on and not on2:
            continue
        if on != on2:
            cost += 2.5
            used += 1
            continue
        place = np.linalg.norm(c[:, None] - c2[None], axis=-1) / 0.10
        palm = np.degrees(np.arccos(np.clip((np.einsum("aij,bij->ab", f, f2) - 1) / 2, -1, 1))) / 45
        tips = np.linalg.norm(t[:, None] - t2[None], axis=-1).mean(-1) / 0.04
        cost += (place + palm + tips) / 3
        used += 1
    cost /= max(used, 1)
    D = np.full((25, 25), np.inf)
    D[0, 0] = 0
    L = np.zeros((25, 25))
    for i in range(1, 25):
        for j in range(1, 25):
            if abs(i - j) > 8:
                continue
            o = [
                (D[i - 1, j - 1], L[i - 1, j - 1]),
                (D[i - 1, j], L[i - 1, j]),
                (D[i, j - 1], L[i, j - 1]),
            ]
            m = min(o, key=lambda x: x[0])
            D[i, j] = m[0] + cost[i - 1, j - 1]
            L[i, j] = m[1] + 1
    return D[24, 24] / L[24, 24]


def problems(v):
    """How badly the video was read, in the same units; 0 is clean."""
    over = lambda x, lo, hi: float(np.clip((x - lo) / (hi - lo), 0, 1.5))
    return (
        over(1 - v["seen"], 0.10, 0.45)
        + over(v["track_gap"], 0.25, 0.7)
        + over(v["finger_gap"], 0.25, 0.6)
        + over(v["shake_cm"], 2.0, 5.0)
        + over(v["reach_cm"], 1, 5)
    )


groups = collections.defaultdict(list)
for n in R:
    groups[n.split("~")[1]].append(n)
base = collections.defaultdict(list)
for n in R:
    base[n.split("~")[0]].append(n)


def glosses(sign):
    g = {n.split("~")[1] for n in base.get(sign, [])} | {
        g for g in groups if re.sub(r"\d+$", "", g) == sign
    }
    return sorted(g)


if __name__ == "__main__":
    out = {}
    for sign in pack:
        for g in glosses(sign):
            names = groups[g]
            flip = flips(names)
            hands = {n: all(R[n]["active"].values()) for n in names}
            most = 2 * sum(hands.values()) > len(names)
            one = {n: series(R[n], flip[n]) for n in names}
            M = np.zeros((len(names), len(names)))
            for i, a in enumerate(names):
                for j, b in enumerate(names):
                    if i < j:
                        M[i, j] = M[j, i] = distance(one[a], one[b])
            rows = []
            for i, n in enumerate(names):
                other = np.sort(np.delete(M[i], i))
                near = (
                    float(other[: max(1, round(len(other) * 0.6))].mean()) if len(other) else None
                )
                rows.append(
                    {
                        "name": n,
                        "mirror": flip[n],
                        "alike": near,
                        "bad": round(problems(R[n]), 2),
                        "score": round(
                            (near or 1.0) + 0.6 * problems(R[n]) + 0.8 * (hands[n] != most), 3
                        ),
                    }
                )
            rows.sort(key=lambda r: r["score"])
            out.setdefault(sign, {})[g] = rows
    json.dump(out, open(RUN + "choice.json", "w"), indent=1)
    first = [v[g][0] for v in out.values() for g in v]
    print(len(out), "signs,", len(first), "versions; missing", len(set(pack) - set(out)))
    print(
        "alike",
        np.percentile([r["alike"] or 9 for r in first], [5, 25, 50, 75, 90, 97]).round(2),
        "bad",
        np.percentile([r["bad"] for r in first], [50, 75, 90, 97]).round(2),
    )
