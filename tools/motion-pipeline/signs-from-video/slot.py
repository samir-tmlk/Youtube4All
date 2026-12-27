"""A small pack with chosen versions under their plain sign names, which is what the player looks up: python slot.py EVERY_PACK OUT [KEY,KEY...]
Without keys: the versions of run/final.json. KEY@900 plays that version in 900 ms, KEY@900@1200 only from 1200 ms on."""

import json
import os
import sys

import paths

src, out = (os.path.abspath(p) + "/" for p in sys.argv[1:3])
if len(sys.argv) > 3:
    keys = sys.argv[3].split(",")
else:
    keys = [
        f"{v['key']}@{v['ms']}@{v['from']}" if v["ms"] != v["natural"] or v["from"] else v["key"]
        for v in paths.read("final.json").values()
    ]
os.makedirs(out + "clips", exist_ok=True)
m = json.load(open(src + "manifest.json"))
rows = {s["sign_id"]: s for s in m["signs"]}
signs = []
for k in keys:
    k, ms, cut = (k + "@@").split("@")[:3]
    s = k.split("__")[0]
    c = json.load(open(src + rows[k]["clip_path"]))
    cut = int(cut or 0)
    if cut:
        c["bone_tracks"] = {
            b: [{**q, "t_ms": q["t_ms"] - first} for q in v if q["t_ms"] >= first]
            for b, v in c["bone_tracks"].items()
            for first in [min(q["t_ms"] for q in v if q["t_ms"] >= cut)]
        }
        c["duration_ms"] = max(v[-1]["t_ms"] for v in c["bone_tracks"].values())
        c["stroke"] = {**c["stroke"], "start_ms": 0, "end_ms": c["duration_ms"]}
    x = float(ms) / c["duration_ms"] if ms else 1
    for t in c["bone_tracks"].values():
        for q in t:
            q["t_ms"] = round(q["t_ms"] * x)
    c["duration_ms"] = round(c["duration_ms"] * x)
    c["stroke"] = {**c["stroke"], **{e: round(c["stroke"][e] * x) for e in ("start_ms", "end_ms")}}
    json.dump(c, open(f"{out}clips/{s}.signclip.json", "w"))
    signs.append({**rows[k], "sign_id": s, "clip_path": f"clips/{s}.signclip.json"})
json.dump({**m, "signs": signs}, open(out + "manifest.json", "w"))
