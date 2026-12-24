"""Speed (cm/frame) and height (cm above the last frame) of the leading hand over the last 12 frames of a built sign."""

import json
import sys

import numpy as np

import measure as M

for s in sys.argv[2].split(","):
    p = M.pose(json.load(open(f"{sys.argv[1]}/clips/{s}.signclip.json"))["bone_tracks"])
    q = max(p.values(), key=lambda q: np.ptp(q[:, 2], axis=0).sum())
    w = M.gaussian(q[:, 2], 1.0) * 100
    v = np.linalg.norm(np.diff(w, axis=0), axis=1)
    print(
        f"{s:11}",
        "speed",
        " ".join(f"{x:4.1f}" for x in v[-12:]),
        "| height",
        " ".join(f"{x:5.1f}" for x in (w[-12:, 1] - w[-1, 1])),
    )
