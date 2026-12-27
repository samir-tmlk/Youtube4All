"""Signer's frames of each sign, from its start to the previous end: green = kept, red = cut by the ending rule."""

import glob
import json
import os
import sys

import cv2
import numpy as np

import paths

old, out, signs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
RUN = paths.RUN
o = json.load(open(old))
n = json.load(open(RUN + "built.json"))
picks = json.load(open(RUN + "picks.json"))
rows = []
for s in signs:
    name = picks[s]["name"]
    lo, hi = n[s][1]
    end = max(o[s][1][1], hi)
    f = [
        x
        for x in glob.glob(RUN + "videos/*")
        if name in x or os.path.basename(x).startswith(s + ".")
    ]
    if not f:
        print("no video", s, name)
        continue
    c = cv2.VideoCapture(f[0])
    fps = c.get(cv2.CAP_PROP_FPS)
    fr = []
    while True:
        ok, x = c.read()
        if not ok:
            break
        fr.append(x)
    want = sorted(
        {int(round(x)) for x in list(np.linspace(lo, hi, 7)) + list(np.linspace(hi, end, 4)[1:])}
    )
    row = []
    for i in want:
        x = fr[min(i, len(fr) - 1)]
        h, w = x.shape[:2]
        m = min(h, w)
        x = cv2.resize(x[(h - m) // 2 : (h + m) // 2, (w - m) // 2 : (w + m) // 2], (150, 150))
        cv2.rectangle(x, (1, 1), (148, 148), (0, 200, 0) if i <= hi else (0, 0, 255), 3)
        row.append(x)
    row += [np.zeros((150, 150, 3), np.uint8)] * (10 - len(row))
    r = np.hstack(row[:10])
    cv2.putText(r, f"{s} fps{fps:.0f} n{len(fr)}", (6, 142), 0, 0.5, (0, 255, 255), 1)
    rows.append(r)
if len(rows) % 2:
    rows.append(np.zeros_like(rows[0]))
cv2.imwrite(out, np.vstack([np.hstack(rows[i : i + 2]) for i in range(0, len(rows), 2)]))
