"""Does each hand sit where the signer's does, relative to the other hand, in the finished clip? Frame by frame, while the hands are close
in the video: python placed.py PACK [SIGNS]. Reports the worst moment, not the average: one missed contact spoils a sign (STOP)."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import build as B

K, M = B.contact, B.M
picks = B.paths.read("picks.json")
built = B.paths.read("built.json")
pack = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else ""


def clip_pose(s):
    p = M.pose(json.load(open(f"{pack}/clips/{s}.signclip.json"))["bone_tracks"])
    return (
        {B.SWAP[k]: v * [-1, 1, 1] for k, v in p.items()} if picks[s]["mirror"] else p
    )  # As filmed.


def job(s):
    n = picks[s]["name"]
    lo, hi = built[s][1]
    if not all(K.R[n]["active"].values()):
        return s, None
    seen = K.spacing(n)
    if seen is None:
        return s, None
    p = clip_pose(s)
    m = min(hi + 1 - lo, len(p["right"]))
    seen = seen[lo : lo + m]
    p = {k: v[:m] for k, v in p.items()}
    d = np.linalg.norm(seen, axis=-1)
    low = d.min((1, 2))
    close = low < 0.03
    if close.sum() < 2:
        return s, None
    have = p["left"][:, None, 2:, :2] - p["right"][:, 2:, None, :2]
    w = np.exp(-((d / 0.03) ** 2) + (low / 0.03)[:, None, None] ** 2)
    off = (
        np.linalg.norm(
            np.sum(w[..., None] * (seen - have), (1, 2)) / w.sum((1, 2))[:, None], axis=1
        )
        * 100
    )
    # Surface to surface in 3D, any part of either arm, while the picture shows the hands on each other.
    gap = np.min([(np.linalg.norm(x, axis=-1) - r).min(1) for x, r in K.pairs(p).values()], 0) * 100
    on = low < 0.012
    three = lambda x: float(
        np.sort(x)[-min(3, len(x)) :].min()
    )  # Held for three frames: a single bad frame is tracking noise.
    return s, {
        "off": round(three(off[close]), 1),
        "mid": round(float(np.median(off[close])), 1),
        "gap": round(three(gap[on]), 1) if on.sum() > 1 else None,
        "frames": int(close.sum()),
        "at": round(float(np.where(close)[0][np.argmax(off[close])] / m), 2),
    }


if __name__ == "__main__":
    signs = sys.argv[2].split(",") if len(sys.argv) > 2 else list(picks)
    with ProcessPoolExecutor(5) as e:
        r = {s: v for s, v in e.map(job, signs, chunksize=4) if v}
    json.dump(r, open(B.RUN + "placed.json", "w"))
    votes = B.paths.read("votes-fixed.json")
    print(
        len(r),
        "signs with the hands close; worst-moment error cm, percentiles 25 50 75 90:",
        np.percentile([v["off"] for v in r.values()], [25, 50, 75, 90]).round(1),
    )
    print("by the user's votes:")
    [print("  ", votes[s], s, r[s]) for s in sorted(votes, key=lambda s: votes[s]) if s in r]
    print(
        "worst:",
        {s: (v["off"], v["gap"]) for s, v in sorted(r.items(), key=lambda x: -x[1]["off"])[:45]},
    )
