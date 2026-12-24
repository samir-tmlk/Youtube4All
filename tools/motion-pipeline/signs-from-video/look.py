"""Signer above avatar, for a pack made by build.py: python look.py FILM OUT.jpg SIGN,SIGN... [COLUMNS] [HEIGHT]"""

import glob
import json
import os
import sys

import cv2
import numpy as np

import paths

RUN = paths.RUN
film, out, signs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
cols = int(sys.argv[4]) if len(sys.argv) > 4 else 3
H = int(sys.argv[5]) if len(sys.argv) > 5 else 150
picks, built = (json.load(open(RUN + f)) for f in ("picks.json", "built.json"))
rec = {
    r["sign_id"]: (os.path.dirname(m) + f"/{r['sign_id']}.mp4", r["stroke"])
    for m in sorted(glob.glob(film + "/*/manifest.json"))
    for r in json.load(open(m))["signs"]
}


def frames(src):
    c = cv2.VideoCapture(src)
    fr = []
    fps = c.get(5) or 30
    while True:
        ok, im = c.read()
        if not ok:
            return fr, fps
        fr.append(im)


def sign(s):
    k = np.linspace(0.04, 1, 6)
    a, _ = frames(RUN + f"videos/{picks[s]['name']}.mp4")
    lo, hi = built[s][1]
    b, fps = frames(rec[s][0])
    st = rec[s][1]
    x = []
    for q in k:
        im = a[min(round(lo + q * (hi - lo)), len(a) - 1)]
        h, w = im.shape[:2]
        m = min(h, w)
        im = cv2.resize(im[(h - m) // 2 : (h + m) // 2, (w - m) // 2 : (w + m) // 2], (H, H))
        x.append(im[:, ::-1] if picks[s]["mirror"] else im)
    y = [
        cv2.resize(
            b[
                min(
                    round((st["start_ms"] + q * (st["end_ms"] - st["start_ms"])) * fps / 1000),
                    len(b) - 1,
                )
            ][90:480, 165:555],
            (H, H),
        )
        for q in k
    ]
    im = np.vstack([np.hstack(x), np.hstack(y)]).copy()
    cv2.putText(im, s, (4, 20), 0, 0.65, (0, 0, 255), 2)
    return cv2.copyMakeBorder(im, 0, 8, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))


x = [sign(s) for s in signs]
x += [np.full_like(x[0], 255)] * (-len(x) % cols)
cv2.imwrite(out, np.vstack([np.hstack(x[i : i + cols]) for i in range(0, len(x), cols)]), [1, 84])
