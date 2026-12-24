"""Complete a pack with today's clips for the signs that have no new version: python fill.py PACK"""

import json
import os
import shutil
import sys

import paths

out = os.path.abspath(sys.argv[1]) + "/"
m = json.load(open(paths.BASE + "manifest.json"))
new = {s["sign_id"]: s for s in json.load(open(out + "manifest.json"))["signs"]}
signs = []
for s in m["signs"]:
    if s["sign_id"] in new:
        s = {**s, "clip_path": new[s["sign_id"]]["clip_path"]}
    else:
        shutil.copy(paths.BASE + s["clip_path"], out + s["clip_path"])
    signs.append(s)
json.dump({**m, "signs": signs}, open(out + "manifest.json", "w"))
print(len(signs), "signs in the pack")
