"""Contact sheets to check signs by eye: signer, new, today (and version 2) at the same moments: python sheets.py FILM OUT_PREFIX"""

import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import review as V

H = 150


def strip(src, st, avatar, flip=False):
    c = cv2.VideoCapture(src)
    fps = c.get(5) or 30
    fr = []
    while True:
        ok, im = c.read()
        if not ok:
            break
        fr.append(im)
    out = []
    for k in np.linspace(0.1, 0.9, 5):
        im = fr[
            int(
                np.clip(
                    round((st["start_ms"] + k * (st["end_ms"] - st["start_ms"])) * fps / 1000),
                    0,
                    len(fr) - 1,
                )
            )
        ]
        if avatar:
            im = im[60:480, 150:570]
        else:
            h, w = im.shape[:2]
            m = min(h, w)
            im = im[(h - m) // 2 : (h + m) // 2, (w - m) // 2 : (w + m) // 2]
        im = cv2.resize(im, (H, H))
        out.append(im[:, ::-1] if flip else im)
    return np.hstack(out)


def sign(s):
    p = V.picks[s]
    rows = [
        strip(V.RUN + f"videos/{p['name']}.mp4", V.stroke("asl-run1", s), False, p["mirror"]),
        strip(*V.rec["new"][s], True),
        strip(*V.rec["now"][s], True),
    ]
    if s in V.other:
        q = V.other[s]
        rows += [
            strip(
                V.RUN + f"videos/{q['name']}.mp4", V.stroke("asl-run1-other", s), False, q["mirror"]
            ),
            strip(*V.rec["oth"][s], True),
        ]
    im = np.vstack(rows).copy()
    cv2.putText(im, s, (4, 20), 0, 0.65, (0, 0, 255), 2)
    return cv2.copyMakeBorder(im, 0, 8, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))


if __name__ == "__main__":
    for tag, group, per in (
        ("a", [s for s in V.signs if s not in V.other], 9),
        ("b", [s for s in V.signs if s in V.other], 6),
    ):
        with ProcessPoolExecutor(4) as e:
            ims = list(e.map(sign, group))
        for n in range(0, len(ims), per):
            x = ims[n : n + per]
            x += [np.full_like(x[0], 255)] * (-len(x) % 3)
            cv2.imwrite(
                f"{sys.argv[3]}{tag}{n // per}.jpg",
                np.vstack([np.hstack(x[i : i + 3]) for i in range(0, len(x), 3)]),
                [1, 82],
            )
    print("sheets written")
