"""Order the versions of each sign with weights learned from a person's choices (votes-pairs.json): python learned.py PACK. Writes PACK/rank2.json.
Learned from 35 choices: finger shapes like the other signers', and not signed too fast. Kept from rank.py: visible defects (hands inside
something, apart, misplaced, still leaving, a hand missing). weights.json holds the numbers."""

import json
import os
import pickle
import sys

import numpy as np

import paths

RUN = paths.RUN
pack = os.path.abspath(sys.argv[1]) + "/"
rank = json.load(open(pack + "rank.json"))
every = pickle.load(open(pack + "every.pkl", "rb"))
w = json.load(open(RUN + "weights.json"))
out = {}
for g, rows in rank.items():
    fingers = {r["key"]: max((h.get("fingers", 0) for h in r["hands"]), default=0) for r in rows}
    ms = {r["key"]: every[r["key"]]["ms"] for r in rows}
    mid = np.median(list(ms.values()))
    new = []
    for r in rows:
        k = r["key"]
        why = {
            "fingers": w["fingers"] * fingers[k] / w["fingers_scale"],
            "too fast": w["length"] * float(np.clip((mid - ms[k]) / w["length_scale"], -2.5, 2.5)),
            "defects": w["defects"]
            * (
                sum(r["why"].get(x, 0) for x in ("inside", "apart", "place", "leaving"))
                + 5 * any("missing" in h for h in r["hands"])
            ),
        }
        new.append(
            {
                **r,
                "old_points": r["points"],
                "points": round(sum(why.values()), 2),
                "why": {a: round(b, 2) for a, b in why.items() if abs(b) >= 0.005},
                "ms": ms[k],
            }
        )
    out[g] = sorted(new, key=lambda r: r["points"])
json.dump(out, open(pack + "rank2.json", "w"), indent=1)
print(
    len(out),
    "versions; same first choice as before:",
    sum(out[g][0]["key"] == rank[g][0]["key"] for g in out),
)
