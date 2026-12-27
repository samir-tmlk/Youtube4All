"""How closely a finished avatar clip follows its own video, hand by hand: faithful.job((key, clip, recording, span, mirrored))."""

import json

import numpy as np

import build as B
import measure as M

H = M.H


def job(a):
    key, clip, name, span, flip = a
    bones = json.load(open(clip))["bone_tracks"]
    bones = B.mirror(bones) if flip else bones
    p = M.pose(bones)
    m = H.match(name)
    lo, hi = span
    out = {"fingers": 0.0, "palm": 0.0, "path": 0.0, "unseen": 0.0, "move": 0.0, "still": 1.0}
    for side, q in p.items():
        k = m[side[0]]
        n = min(len(q), hi + 1 - lo)
        q = q[:n, 2:]
        seen = k["seen"][lo : lo + n]
        out["unseen"] = max(out["unseen"], 1 - float(seen.mean()))
        if seen.sum() < 4:
            continue
        frame = lambda x: H.palm(x[:, 0], x[:, 5], x[:, 17], x[:, 9])
        mine, their = q[seen], k["p3"][lo : lo + n][seen]
        fa, fb = frame(mine), frame(their)
        size = lambda x: np.median(np.linalg.norm(x[:, 9] - x[:, 0], axis=1))
        g = size(mine) / size(their)
        local = lambda x, f, s: (
            np.stack([f.inv().apply(x[:, i] - x[:, 0]) for i in range(1, 21)], 1) * s
        )
        out["fingers"] = max(
            out["fingers"],
            float(
                np.median(np.linalg.norm(local(mine, fa, 1) - local(their, fb, g), axis=2).mean(1))
            )
            * 100,
        )
        out["palm"] = max(out["palm"], float(np.median(np.degrees((fa * fb.inv()).magnitude()))))
        # The path of the hand in the picture, in hand sizes, without its average place.
        pic = k["p2"][lo : lo + n][seen].mean(1) * [1, -1]
        pic = pic / np.median(
            np.linalg.norm(
                k["p2"][lo : lo + n][seen][:, 9] - k["p2"][lo : lo + n][seen][:, 0], axis=1
            )
        )
        path = mine[..., :2].mean(1) / size(mine)
        out["path"] = max(
            out["path"],
            float(np.linalg.norm((path - path.mean(0)) - (pic - pic.mean(0)), axis=1).mean()),
        )
        v = np.linalg.norm(np.diff(q.mean(1), axis=0), axis=1) * 100
        out["move"] = max(out["move"], float(v.sum()))
        out["still"] = min(out["still"], float((v < 0.4).mean()))
    return key, out
