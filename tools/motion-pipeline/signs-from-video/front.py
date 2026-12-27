"""Which hand or arm is in front where they cross in the picture. One video often cannot tell, so the signers of a sign decide together.
Writes front.json: recording -> +1 the left arm is in front, -1 the right one, only where the signers clearly agree."""

import collections
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import contact as K
import measure as M

RUN = M.RUN
KINDS = ("hands", "right on arm", "left on arm")


def depth(p, kind, lo=0, hi=None):
    """Left minus right (cm, + is the left one nearer the camera) in each frame where the pair overlaps in the picture; nan elsewhere."""
    d, r = K.pairs({s: v[lo:hi] for s, v in p.items()})[kind]
    on = np.linalg.norm(d[..., :2], axis=-1) < r
    z = np.where(on, d[..., 2], np.nan)
    out = np.full(len(d), np.nan)
    some = on.sum(1) >= 3
    if some.any():
        out[some] = np.nanmedian(z[some], 1) * 100
    return out


def job(name):
    b, _, _ = pickle.load(open(RUN + f"clips/{name}.pkl", "rb"))
    p = M.pose(b)
    lo, hi = K.R[name]["span"]
    z = np.concatenate([depth(p, k, lo, hi + 1) for k in KINDS])
    z = np.clip(z[np.isfinite(z)], -4, 4)
    return name, [
        round(float(z.mean()), 2),
        round(float(max((z > 0).mean(), (z < 0).mean())), 2),
        len(z),
    ] if len(z) >= 4 else None


if __name__ == "__main__":
    two = [n for n, v in K.R.items() if all(v["active"].values())]
    flip = {
        q["name"]: q["mirror"]
        for s in json.load(open(RUN + "choice.json")).values()
        for g in s.values()
        for q in g
    }
    with ProcessPoolExecutor(3) as e:
        seen = {n: v for n, v in e.map(job, two, chunksize=16) if v}
    by, out, agreed = collections.defaultdict(dict), {}, {}
    for n, v in seen.items():
        by[n.split("~")[1]][n] = [-v[0] if flip.get(n) else v[0], *v[1:]]
    for g, rows in by.items():
        # A signer counts when one side stays in front; hands that take turns have no fixed order.
        v = np.array([x[0] for x in rows.values() if x[1] >= 0.75 and abs(x[0]) >= 0.7])
        if len(v) >= 3 and len(v) >= 0.6 * len(rows) and max((v > 0).mean(), (v < 0).mean()) >= 0.8:
            s = int(np.sign(v.sum()))
            agreed[g] = s
            for n, x in rows.items():
                if x[0] * s > 0 or x[1] < 0.75 or abs(x[0]) < 0.7:
                    out[n] = (
                        -s if flip.get(n) else s
                    )  # A signer who clearly does it the other way keeps it.
    json.dump(out, open(RUN + "front.json", "w"))
    print(len(agreed), "signs with an agreed order, of", len(by), "with crossing arms")
    unclear = [
        n
        for n in out
        if n.split("~")[1] in agreed and (by[n.split("~")[1]][n][0] * agreed[n.split("~")[1]] < 0.7)
    ]
    print("agreed with or settled:", len(out))
    print(len(unclear), "recordings unclear or against it:", unclear[:40])
    for g in ("MORNING", "TREE", "STOP", "NIGHT2", "RIDE2", "HELICOPTER1", "TABLE"):
        print(g, agreed.get(g), {n.split("~")[2]: x for n, x in by[g].items()})
