"""Which signs touch the head or the neck? For each recording: the smallest distance from the hand's skin to the surface, as SAM 3D Body
sees it, while the hand covers it in the picture. The signers of a sign vote together, because one camera guesses depth badly."""

import collections
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import onbody as B

CHEST = os.environ.get("CHEST") == "1"
RUN = B.RUN
R = {k: v for k, v in pickle.load(open(RUN + "measure.pkl", "rb")).items() if "error" not in v}


def job(name):
    s = B.signer(name)
    a, e = R[name]["span"]
    out = {}
    for side, d in s.items():
        if side.endswith("chest") != CHEST or not R[name]["active"][side.split()[0]]:
            continue
        d = d[a : e + 1]
        flat = np.linalg.norm(d[..., :2], axis=-1)
        on = flat < (0.04 if CHEST else 0.022)
        k = on.any((1, 2))  # A hand point right over a mark
        if k.sum() < 3:
            out[side] = (float(k.mean()), None)
            continue
        z = np.where(on, d[..., 2], np.inf).min((1, 2))[k]
        out[side] = (float(k.mean()), round(float(np.percentile(z, 25)) * 100, 1))
    return name, out


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as e:
        r = dict(e.map(job, R, chunksize=16))
    by = collections.defaultdict(list)
    for n, v in r.items():
        best = max(v.values(), key=lambda x: x[0], default=(0, None))
        by[n.split("~")[1]].append(best)
    table = {
        g: (
            round(float(np.mean([x[0] > 0.12 and x[1] is not None for x in v])), 1),
            round(float(np.median([x[1] for x in v if x[1] is not None] or [99])), 1),
        )
        for g, v in by.items()
    }
    json.dump(
        {"names": r, "signs": table}, open(RUN + ("chest.json" if CHEST else "face.json"), "w")
    )
    on = sorted(((d, g) for g, (share, d) in table.items() if share >= 0.6))
    print(len(on), "versions over the face or neck; distance cm:", [(g, d) for d, g in on])
