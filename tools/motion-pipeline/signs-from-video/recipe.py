"""Rebuild a finished pack from its recordings alone, without comparing signers or voting again.

python recipe.py make FILE PACK    writes the recipe of the finished PACK that choose_final.py chose: recordings, timings, rules, no movement
python recipe.py list FILE         writes FILE.list, the recordings to read: SIGNS=test FIRST=FILE.list bash run_sam3d.sh
python recipe.py use FILE          prepares an empty run/ folder; then recipe.sh builds the pack
python recipe.py finish FILE PACK  sets the leading hand of each sign (recipe.sh does it)"""

import json
import os
import sys

import paths

RUN = paths.RUN


def load(name):
    with open(RUN + name) as f:
        return json.load(f)


def clip(pack, sign):
    return f"{pack}/clips/{sign}.signclip.json"


def make(file, pack):
    final, choice, names = load("final.json"), load("choice.json"), load("names.json")
    rules, front = load("contacts.json"), load("front.json")
    signs = {}
    for sign, v in final.items():
        gloss = v["key"].split("__")[1]
        take = next(
            q
            for q in choice[sign][gloss]
            if f"{sign}__{gloss}__{q['name'].split('~')[2]}" == v["key"]
        )
        with open(clip(pack, sign)) as f:
            hand = json.load(f)["anchor_hand"]
        signs[sign] = {
            "hand": hand,
            "recording": take["name"],
            "video": names[take["name"]],
            "gloss": gloss,
            "mirror": take["mirror"],
            "ms": v["ms"],
            "natural": v["natural"],
            "from": v["from"],
        }
    used = {v["recording"] for v in signs.values()}
    kinds = {n.split("~")[1] for n in used}
    out = {
        "signs": signs,
        "contacts": {
            "rule": {g: r for g, r in rules["rule"].items() if g in kinds},
            "seen": {n: r for n, r in rules["seen"].items() if n in used},
        },
        "front": {n: s for n, s in front.items() if n in used},
        **{
            k: {g: r for g, r in load(k + ".json")["signs"].items() if g in kinds}
            for k in ("face", "chest")
        },
    }
    with open(file, "w") as f:
        json.dump(out, f, indent=1)
    print(len(signs), "signs from", len(used), "recordings;", os.path.getsize(file) // 1000, "kB")


def use(file):
    with open(file) as f:
        r = json.load(f)
    choice, final = {}, {}
    for sign, v in r["signs"].items():
        name, gloss = v["recording"], v["gloss"]
        choice[sign] = {gloss: [{"name": name, "mirror": v["mirror"]}]}
        key = f"{sign}__{gloss}__{name.split('~')[2]}"
        final[sign] = {"key": key, "how": "recipe", **{k: v[k] for k in ("ms", "natural", "from")}}
    files = {"choice": choice, "final": final, "contacts": r["contacts"], "front": r["front"]}
    files |= {k: {"names": {}, "signs": r[k]} for k in ("face", "chest")}
    there = [k for k in files if os.path.exists(f"{RUN}{k}.json")]
    if there:
        sys.exit(f"{RUN} already has {there}. Use an empty SIGNS_DATA, so that no work is lost.")
    os.makedirs(RUN, exist_ok=True)
    for k, v in files.items():
        with open(f"{RUN}{k}.json", "w") as f:
            json.dump(v, f)
    print("Ready:", len(final), "signs. Now run recipe.sh.")


def finish(file, pack):
    with open(file) as f:
        signs = json.load(f)["signs"]
    for sign, v in signs.items():
        with open(clip(pack, sign)) as f:
            c = json.load(f)
        with open(clip(pack, sign), "w") as f:
            json.dump({**c, "anchor_hand": v["hand"]}, f)


def recordings(file):
    with open(file) as f:
        signs = json.load(f)["signs"]
    with open(file + ".list", "w") as f:
        json.dump({v["recording"]: v["video"] for v in signs.values()}, f, indent=1)
    print(file + ".list")


if __name__ == "__main__":
    {"make": make, "use": use, "list": recordings, "finish": finish}[sys.argv[1]](*sys.argv[2:])
