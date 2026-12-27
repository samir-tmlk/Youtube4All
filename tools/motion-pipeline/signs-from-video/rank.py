"""Order the avatar's versions of each sign from best to worst: python rank.py PACK (written by every.py, with engine.json from the player).
No sign, no signer and no human vote is used here, so the votes can test it. A version loses points, in centimetres of visible error, for:
  unlike   its hands differ from the other signers' versions of the same sign (place, palm, fingers; the worse hand counts)
  misread  the tracking disagreed with the video (hands lost, jumps)
  place    a hand is not where the video shows it, relative to the other hand or to the head, in signs whose signers touch there
  apart    hands that should touch do not
  inside   a hand goes into the body or the other hand, in the player
  arm      a forearm goes deep into the shirt; finish.py repairs the first centimetres
  hidden   fingers the camera could not see behind the other hand or arm, so the tracking guessed them; recorded, but worth no points until votes show that it helps
  shaky, leaving"""

import collections
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import choose as C
import contact as K
import measure as M

SIDES = ("right", "left")
RULE = json.load(open(C.RUN + "contacts.json"))["rule"]
FACE = json.load(open(C.RUN + "face.json"))["signs"]


def series(r):
    out = []
    for s in SIDES:
        if s not in r["feat"]:
            out.append(
                (np.zeros((24, 3)), np.tile(np.eye(3), (24, 1, 1)), np.zeros((24, 5, 3)), False)
            )
            continue
        c, f, t = r["feat"][s]
        k = np.linspace(0, len(c) - 1, 24).round().astype(int)
        out.append((c[k], f[k], t[k], True))
    return out


def compare(a, b):
    """Average difference along the best timing, per hand: (place cm, palm degrees, fingertips cm), or None when only one version uses it."""
    parts = []
    cost = np.zeros((24, 24))
    used = 0
    for (c, f, t, on), (c2, f2, t2, on2) in zip(a, b):
        if not (on and on2):
            parts.append(None if on == on2 else "missing")
            continue
        x = (
            np.linalg.norm(c[:, None] - c2[None], axis=-1) * 100,
            np.degrees(np.arccos(np.clip((np.einsum("aij,bij->ab", f, f2) - 1) / 2, -1, 1))),
            np.linalg.norm(t[:, None] - t2[None], axis=-1).mean(-1) * 100,
        )
        parts.append(x)
        cost += x[0] / 10 + x[1] / 45 + x[2] / 4
        used += 1
    if not used:
        return parts
    D = np.full((25, 25), np.inf)
    D[0, 0] = 0
    for i in range(1, 25):
        for j in range(max(1, i - 8), min(24, i + 8) + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    i = j = 24
    path = []
    while i and j:
        path.append((i - 1, j - 1))
        i, j = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda q: D[q])
    i, j = np.array(path).T
    return [
        p if p is None or isinstance(p, str) else tuple(float(x[i, j].mean()) for x in p)
        for p in parts
    ]


def group(a):
    """Every version of one sign variant against the others."""
    keys, rows = a
    s = [series(r) for r in rows]
    out = {}
    pair = {(i, j): compare(s[i], s[j]) for i in range(len(s)) for j in range(i + 1, len(s))}
    for i, k in enumerate(keys):
        rest = [pair[min(i, j), max(i, j)] for j in range(len(s)) if j != i]
        hands = []
        for h in (0, 1):
            v = [r[h] for r in rest]
            real = [x for x in v if isinstance(x, tuple)]
            if sum(x == "missing" for x in v) * 2 > len(v):
                hands.append({"missing": 1})
                continue
            if real:
                hands.append(
                    dict(zip(("place", "palm", "fingers"), np.median(real, 0).round(2).tolist()))
                )
        out[k] = {"hands": hands, "others": len(rest)}
    return out


def hidden(a):
    """Share of each hand's finger joints that are behind the other hand or arm in the picture; the worse hand, over the whole sign."""
    p = M.pose(json.load(open(a[1]))["bone_tracks"])
    if len(p) < 2:
        return a[0], 0.0
    out = []
    for me, other in (SIDES, SIDES[::-1]):
        (h, hr), (arm, ar) = K.surface(p[other])
        cover = np.concatenate([h, arm], 1)
        wide = np.concatenate([hr, ar])
        d = cover[:, None] - p[me][:, 4:, None]
        out.append(
            float(((np.linalg.norm(d[..., :2], axis=-1) < wide) & (d[..., 2] > 0.01)).any(2).mean())
        )
    return a[0], max(out)


def points(r, u, e):
    worst = lambda k: max((h.get(k, 0) for h in u["hands"]), default=0)
    over = lambda x, free: max(0.0, x - free)
    body = max((v["off"] for v in (r["body"] or {}).values()), default=0)
    hands = (r["hands"] or {}).get("off", 0)
    g = r["pick"]["gloss"]
    share, near = FACE.get(g, (0, 99))
    if "hands" not in RULE.get(g, {}):
        hands = 0  # The hands only pass each other (MORNING, on the way up).
    if share < 0.6 or near > 5.4:
        body = 0
    deep = (
        sum(o["depth_m"] * 100 * min(1, o["visible_ms"] / 200) for o in e["overlaps"].values())
        if e
        else 0
    )
    return {
        "unlike": worst("place") / 5
        + worst("palm") / 20
        + worst("fingers") / 1.5
        + 5 * worst("missing"),
        "misread": 2.0 * r["pick"]["bad"],
        "place": 0.6 * over(hands, 1.0) + 0.2 * over(body, 3.0),
        "apart": 0.7 * over(r["touch_gap"], 0.5),
        "inside": 0.7 * deep,
        "arm": 0.7 * over(r["arm"], 3.0),
        "shaky": 0.5 * over(r["shake"], 1.0),
        "leaving": 0.8 * over(r["leaving"], 1.0),
    }


if __name__ == "__main__":
    pack = os.path.abspath(sys.argv[1]) + "/"
    R = pickle.load(open(pack + "every.pkl", "rb"))
    E = json.load(open(pack + "engine.json"))
    G = collections.defaultdict(list)
    for k in R:
        G[k.rsplit("__", 1)[0]].append(k)
    with ProcessPoolExecutor(5) as x:
        U = {
            k: v
            for d in x.map(
                group,
                [(ks, [{"feat": R[k]["feat"]} for k in ks]) for ks in G.values()],
                chunksize=8,
            )
            for k, v in d.items()
        }
    with ProcessPoolExecutor(5) as x:
        H = dict(x.map(hidden, [(k, f"{pack}clips/{k}.signclip.json") for k in R], chunksize=16))
    out = {}
    for g, ks in G.items():
        rows = []
        for k in ks:
            q = points(R[k], U[k], E.get(k))
            rows.append(
                {
                    "key": k,
                    "name": R[k]["pick"]["name"],
                    "points": round(sum(q.values()), 2),
                    "why": {a: round(b, 1) for a, b in q.items() if b >= 0.05},
                    "hands": U[k]["hands"],
                    "hidden": round(H[k], 2),
                }
            )
        out[g] = sorted(rows, key=lambda r: r["points"])
    json.dump(out, open(pack + "rank.json", "w"), indent=1)
    best = [v[0]["points"] for v in out.values()]
    print(
        len(out),
        "sign versions,",
        len(R),
        "recordings; points of the best, percentiles 10 50 90:",
        np.percentile(best, [10, 50, 90]).round(1),
        " of the worst:",
        np.percentile([v[-1]["points"] for v in out.values()], [10, 50, 90]).round(1),
    )
