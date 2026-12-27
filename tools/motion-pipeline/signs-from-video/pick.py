"""One recording per sign, from choice.json and variants.json, with the reasons to look at it: writes picks.json and doubts.json."""

import json

import paths

RUN = paths.RUN
choice, near = (json.load(open(RUN + f)) for f in ("choice.json", "variants.json"))
picks, doubts = {}, {}
approved = paths.read("approved.json")  # The recordings the user preferred in the blind votes
for sign, versions in choice.items():
    order = sorted(versions, key=lambda g: near[sign][g])
    g = order[0]
    r = versions[g][0]
    why = []
    if sign in approved:
        g = next(x for x in versions if any(q["name"] == approved[sign] for q in versions[x]))
        picks[sign] = {**next(q for q in versions[g] if q["name"] == approved[sign]), "gloss": g}
        continue
    if len(order) > 1 and near[sign][order[1]] - near[sign][g] < 0.25:
        why.append(f"version unclear: {g} or {order[1]}")
    if near[sign][g] > 1.4:
        why.append("differs from today's sign")
    if (r["alike"] or 9) > 1.0:
        why.append("signers differ")
    if r["bad"] > 0.4:
        why.append("hard to read in every video")
    if sign in ("RIDE", "ALL"):
        why.append("judged wrong before")
    picks[sign] = {
        **r,
        "gloss": g,
        **({"other": versions[order[1]][0]} if any("version" in w for w in why) else {}),
    }
    if why:
        doubts[sign] = why
json.dump(picks, open(RUN + "picks.json", "w"), indent=1)
json.dump(doubts, open(RUN + "doubts.json", "w"), indent=1)
import collections

print(
    len(picks),
    "picked,",
    sum(p["mirror"] for p in picks.values()),
    "mirrored,",
    len(doubts),
    "doubtful",
    collections.Counter(w.split(":")[0] for v in doubts.values() for w in v),
)
print("signers", collections.Counter(p["name"].split("~")[2] for p in picks.values()))
