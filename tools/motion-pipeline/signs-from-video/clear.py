"""Read the engine's collision report and ask the converter to move colliding hands a little further out."""

import json
import os
import sys

import paths

D = paths.DATA
f = D + "run/pushes.json"
pushes = json.load(open(f)) if os.path.exists(f) else {}
left = []
for sign, r in json.load(open(sys.argv[1])).items():
    for kind, key in (("body", "face"), ("hands", "hands")):
        o = r["overlaps"][kind]
        if o["visible_ms"] > (
            30 if kind == "hands" else 0
        ):  # One frame of brushing fingers is not worth holding them apart.
            left.append((sign, kind, round(o["depth_m"] * 100, 1), o["visible_ms"]))
            p = pushes.setdefault(sign, {})
            p[key] = round(p.get(key, 0) + o["depth_m"] + 0.003, 4)
json.dump(pushes, open(f, "w"))
print("still colliding:", left)
sys.exit(bool(left))
