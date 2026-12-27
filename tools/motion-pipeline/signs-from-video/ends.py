"""Signs whose last frames still show a hand leaving: fast, and dropping or coming at the camera."""

import json
import sys

import measure as M

pack = sys.argv[1]
bad = {}
for s in json.load(open(M.RUN + "built.json")):
    b = json.load(open(f"{pack}/clips/{s}.signclip.json"))["bone_tracks"]
    p = M.pose(b)
    for side, q in p.items():
        w = M.gaussian(q[:, 2], 1.0)
        d = (w[-1] - w[-4]) / 3 * 100
        if len(w) > 8 and (d[1] < -1.5 or d[2] > 1.5):
            bad[s] = (side, [round(float(x), 1) for x in d])
print(len(bad), "still leaving at the end:", bad)
