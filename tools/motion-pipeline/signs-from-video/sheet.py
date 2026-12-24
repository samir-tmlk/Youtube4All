"""Signer above, avatar below, at the same moments: python sheet.py FILM_FOLDER OUT.jpg SIGN,SIGN..."""

import json
import sys

import cv2
import numpy as np

import paths

RUN = paths.RUN
film, out, signs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
picks = json.load(open(RUN + "picks.json"))
rec = {r["sign_id"]: r for r in json.load(open(film + "/manifest.json"))["signs"]}
H = 230
rows = []


def at(path, ms, flip=False, zoom=False):
    c = cv2.VideoCapture(path)
    fps = c.get(5) or 30
    frames = []
    while True:
        ok, im = c.read()
        if not ok:
            break
        frames.append(im)
    out = []
    for m in ms:
        im = frames[int(np.clip(round(m * fps / 1000), 0, len(frames) - 1))]
        h, w = im.shape[:2]
        if w > h:
            im = im[:, (w - h) // 2 : (w + h) // 2]
        if zoom:
            q = im.shape[1]
            im = im[q // 7 :, q // 5 : q - q // 5]
        im = cv2.resize(im, (H, round(im.shape[0] * H / im.shape[1])))
        im = im[:H]
        im = cv2.copyMakeBorder(im, 0, H - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        out.append(im[:, ::-1] if flip else im)
    return np.hstack(out)


for s in signs:
    clip = json.load(open(f"{sys.argv[4]}/clips/{s}.signclip.json"))["stroke"]
    r = rec[s]["stroke"]
    k = np.linspace(0.08, 0.92, 6)
    a = at(
        RUN + f"videos/{picks[s]['name']}.mp4",
        clip["start_ms"] + k * (clip["end_ms"] - clip["start_ms"]),
        picks[s]["mirror"],
    )
    b = at(f"{film}/{s}.mp4", r["start_ms"] + k * (r["end_ms"] - r["start_ms"]), zoom=True)
    im = np.vstack([a, b]).copy()
    cv2.putText(im, s, (6, 22), 0, 0.7, (0, 0, 255), 2)
    rows.append(im)
n = (len(rows) + 1) // 2
rows += [np.zeros_like(rows[0])] * (2 * n - len(rows))
cv2.imwrite(out, np.hstack([np.vstack(rows[:n]), np.vstack(rows[n:])]), [1, 85])
