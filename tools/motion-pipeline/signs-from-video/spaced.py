"""How far the hands' spacing in the picture is from the video, before and after the contact rule (cm)."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import build as B

K, M, C = B.contact, B.M, B.C
picks = json.load(open(B.RUN + "picks.json"))


def job(s):
    n = picks[s]["name"]
    kinds = B.touches(picks[s])
    seen = K.spacing(n)
    if "hands" not in kinds or seen is None:
        return s, None
    f = B.RUN + f"fk/{n}.npz"
    a, e = K.R[n]["span"]
    d = np.linalg.norm(seen, axis=-1)
    near = d.min((1, 2)) < 0.03
    near[:a] = near[e + 1 :] = False
    if near.sum() < 3:
        return s, None

    def err(b):
        p = M.pose(b)
        have = p["left"][:, None, 2:, :2] - p["right"][:, 2:, None, :2]
        w = np.exp(-((d / 0.02) ** 2) + (d.min((1, 2)) / 0.02)[:, None, None] ** 2)
        return round(
            float(
                np.median(
                    np.linalg.norm(
                        np.sum(w[..., None] * (seen - have), (1, 2)) / w.sum((1, 2))[:, None],
                        axis=1,
                    )[near]
                )
                * 100
            ),
            1,
        ), K.gaps(p, ["hands"], (a, e)).get("hands")

    c = lambda m: C.convert(f, None, m)
    return s, (err(c(None)[0]), err(K.solve(c, kinds)[0]), err(K.solve(c, kinds, 0, seen)[0]))


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as e:
        r = {s: v for s, v in e.map(job, picks, chunksize=4) if v}
    for i, name in enumerate(("before", "depth only", "with spacing")):
        print(
            name,
            "spacing error cm",
            np.percentile([v[i][0] for v in r.values()], [25, 50, 75, 95]).round(1),
            "gap cm",
            np.percentile([v[i][1] for v in r.values() if v[i][1] is not None], [5, 50, 95]).round(
                1
            ),
        )
    print({s: r.get(s) for s in ("ON", "HELICOPTER", "RIDE", "ALL", "WORK", "BOOK", "FRIEND")})
    print("still off", {s: v[2][0] for s, v in r.items() if v[2][0] > 1.5})
