"""Trembling: how much the wrists change direction from frame to frame (cm per frame squared), pack against pack, two-handed signs."""

import json
import sys

import numpy as np

import build as B

M = B.M
picks = json.load(open(B.RUN + "picks.json"))
rows = {}


def shake(pack, s):
    p = M.pose(json.load(open(f"{pack}/clips/{s}.signclip.json"))["bone_tracks"])
    return max(
        float(np.percentile(np.linalg.norm(np.diff(q[:, 2], n=3, axis=0), axis=1), 90)) * 100
        for q in p.values()
    )


for s in json.load(open(B.RUN + "placed.json")):
    rows[s] = tuple(round(shake(p, s), 2) for p in sys.argv[1:3])
print(
    "median",
    np.median(list(rows.values()), axis=0).round(2),
    "90%",
    np.percentile(list(rows.values()), 90, axis=0).round(2),
)
print("most added", sorted(rows.items(), key=lambda x: x[1][0] - x[1][1])[:14])
