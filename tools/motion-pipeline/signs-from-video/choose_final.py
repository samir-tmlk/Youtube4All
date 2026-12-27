"""One version per sign for a pack: python choose_final.py EVERY_PACK. Writes final.json: sign -> {key, ms, how}.
1 what a person approved or preferred; 2 otherwise the clearest signer (signers.json, learned from votes) among the versions without visible
defects. A version much slower than the other signers' is played at their usual speed, as people preferred natural speed."""

import json
import os
import pickle
import sys

import numpy as np

import measure as M
import paths

RUN = paths.RUN
pack = os.path.abspath(sys.argv[1]) + "/"
rank = json.load(open(pack + "rank.json"))
every = pickle.load(open(pack + "every.pkl", "rb"))
picks = json.load(open(RUN + "picks.json"))
approved = paths.read("approved.json")
clear = paths.read("signers.json") or json.load(open(paths.HERE + "signers.asl-citizen.json"))
won = {}
wrong = set()
for r, f in (("1", "votes-pairs.json"), ("2", "votes-pairs2.json")):
    v = paths.read(f)
    for p in paths.read(f"pairs-round{r}.json", []) if v else []:
        a, b = (p[k].split("@")[0] for k in "ab")
        if v[p["sign"]] == "X":
            wrong |= {a, b}
        if a != b and v[p["sign"]] in "AB":
            won[p["sign"]] = a if v[p["sign"]] == "A" else b
facts = paths.read("lexicon.json")
LOW = {"Head": 1.30, "Body": 1.26}  # Wrist height in metres; her shoulders are at 1.42
out = {}
checked = paths.read("votes-check1.json", {"votes": {}})["votes"]


def size(k):
    """How far the busiest hand travels, across and up (metres; the smaller of the two for a round movement such as FACE)."""
    r = [
        np.percentile(c, 95, axis=0) - np.percentile(c, 5, axis=0)
        for c, _, _ in every[k]["feat"].values()
    ]
    return max(r, key=lambda x: x[:2].max())[:2]


def clip_pose(k):
    return M.pose(json.load(open(f"{pack}clips/{k}.signclip.json"))["bone_tracks"])


def start(k):
    """Frame where the sign begins when the hand waits low first (TV); 0 when it does not wait for long."""
    best = None
    for q in clip_pose(k).values():
        y = M.gaussian(q[:, 2], 1.0)[:, 1]
        top = np.percentile(y, 85)
        u = int(np.argmax(y > (y.min() + top) / 2)) if top - y[0] > 0.12 else 0
        best = u if best is None else min(best, u)
    return best - 7 if best > 25 else 0


def rise(k, first):
    """Frame where the main hand has done most of its way up, when it is still far below the place of the sign at frame `first`. Signs
    that go up themselves (UP, HIGH) begin in front of the chest, so only a hand that starts low is on its way. 0: nothing to cut."""
    y = M.gaussian(clip_pose(k)["right"][:, 2], 1.0)[first:, 1]
    top = np.median(y)
    low = LOW.get(facts.get(k.split("__")[1], {}).get("place"), 1.20)
    if top - y[0] < 0.12 or y[0] > low:
        return 0
    return first + int(np.argmax(y > y[0] + 0.65 * (top - y[0])))


for s, q in picks.items():
    rows = rank[f"{s}__{q['gloss']}"]
    how = "clearest signer"
    if s in approved:
        key, how = next(r["key"] for r in rows if r["name"] == approved[s]), "approved"
    elif s in won:
        key, how = won[s], "preferred"
    else:
        least = min(r["points"] for r in rows)

        def bad(r):
            return (
                r["key"] in wrong
                or sum(r["why"].get(x, 0) for x in ("inside", "arm", "apart", "place", "leaving"))
                > 0.7
                or r["why"].get("misread", 0) > 1.6
                or any("missing" in h for h in r["hands"])
                or r["points"] > 1.8 * least
                or small(r["key"])
            )

        across = {r["key"]: size(r["key"]) for r in rows}
        mid = np.median(list(across.values()), axis=0)

        def small(k):
            return bool(
                ((across[k] < 0.6 * mid) & (mid > 0.08)).any()
            )  # Moves much less than the other signers.

        ok = [r for r in rows if not bad(r)] or [r for r in rows if r["key"] not in wrong][:1]
        key = max(ok, key=lambda r: (clear.get(r["key"].split("__")[2], 0), -r["points"]))["key"]
    if checked.get(s) == "1":
        key, how = json.load(open(RUN + "checked.json"))[s], "approved"
    cut = start(key) if s not in approved else 0
    cut = max(cut, rise(key, cut)) if s not in approved else 0
    full = every[key]["ms"]
    ms = full - round(cut * 1000 / 30)
    usual = float(np.median([every[r["key"]]["ms"] for r in rank[key.rsplit("__", 1)[0]]]))
    t = round(max(usual, ms / 1.4)) if s not in approved and ms > 1.25 * usual else ms
    out[s] = {"key": key, "ms": t, "natural": ms, "from": round(cut * 1000 / 30), "how": how}
json.dump(out, open(RUN + "final.json", "w"), indent=1)
import collections

print(
    len(out),
    collections.Counter(v["how"] for v in out.values()),
    "sped up",
    sum(v["ms"] != v["natural"] for v in out.values()),
    collections.Counter(
        v["key"].split("__")[2] for v in out.values() if v["how"] == "clearest signer"
    ),
)
