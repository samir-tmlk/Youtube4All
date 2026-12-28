"""Convert every video and describe it, so that the signers of one sign can be compared: writes run/clips/ and run/measure.pkl."""

import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import paths

RUN = paths.RUN
_a, sys.argv = sys.argv, sys.argv[:1]
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

import convert as C
import hands as H

sys.argv = _a
N, P0 = C.N, C.P0
SIDES = ("right", "left")
gaussian = lambda v, s: gaussian_filter1d(v, s, axis=0, mode="nearest")


def pose(bones, times=None):
    """Joint positions of the avatar from a clip's rotations: {side: (frames, 23, 3)} as shoulder, elbow, then 21 hand points."""
    out = {}
    for side in SIDES:
        if side + "LowerArm" not in bones:
            continue
        s, off = side[0], C.rests(side)
        t = np.array([k["t_ms"] for k in bones[side + "LowerArm"]]) if times is None else times

        def get(b):
            if b not in bones:
                return R.identity(len(t))
            k = np.array([x["t_ms"] for x in bones[b]])
            q = np.array(C.enforce_quaternion_continuity([tuple(x["q"]) for x in bones[b]]))
            return R.from_quat(np.stack([np.interp(t, k, q[:, i]) for i in range(4)], 1))

        b0 = lambda n: P0[N[f"{s}_{n}"]]
        up = get(side + "UpperArm")
        low = up * get(side + "LowerArm")
        hand = low * get(side + "Hand")
        S = np.tile(b0("uparm"), (len(t), 1))
        E = S + (up * off[side + "UpperArm"]).apply(b0("lowarm") - b0("uparm"))
        W = E + (low * off[side + "LowerArm"]).apply(b0("wrist") - b0("lowarm"))
        pts = [S, E, W]
        g = hand * off[side + "Hand"]
        for f, key in C.FINGERS.items():
            a = W + g.apply(b0(key + "1") - b0("wrist"))
            pts.append(a)
            parent = hand
            for j, name in enumerate(C.JOINTS(f)):
                nxt = f"{key}_null" if j == 2 else f"{key}{j + 2}"
                parent = parent * get(side + f + name)
                a = a + (parent * off[side + f + name]).apply(b0(nxt) - b0(f"{key}{j + 1}"))
                pts.append(a)
        out[side] = np.stack(pts, 1)
    return out


def raised(p, m):
    """Frames where that hand signs: seen in the video (short gaps filled), or the forearm clearly up. Resting hands are out of view:
    a hand that the video never shows does not sign."""
    d = p[:, 2] - p[:, 1]
    seen = H.in_view(m["seen"])
    if not seen.any():  # SAM 3D Body still guesses a pose for an arm that is out of the picture, often a raised one.
        return seen
    return seen | (d[:, 1] / np.linalg.norm(d, axis=1) > 0.15)


def features(p):
    """Palm place, palm frame and fingertips inside the palm frame."""
    h = p[:, 2:]
    f = H.palm(h[:, 0], h[:, 5], h[:, 17], h[:, 9])
    tips = np.stack([f.inv().apply(h[:, i] - h[:, 0]) for i in (4, 8, 12, 16, 20)], 1)
    return h[:, [0, 5, 9, 13, 17]].mean(1), f.as_matrix(), tips


def job(name):
    try:
        bones, t, joints, rep = C.convert(RUN + f"fk/{name}.npz")
        p = pose(bones)
        m = H.match(name)
        z = np.load(RUN + f"results/{name}.npz")
        n = len(t)
        up = {s: raised(p[s], m[s[0]]) for s in SIDES}
        active = {s: bool(up[s].sum() >= 8) for s in SIDES}
        on = np.zeros(n, bool)
        for s in SIDES:
            on |= up[s] if active[s] else False
        if not on.any():
            on[:] = True
        a, b = np.where(on)[0][[0, -1]]
        sl = slice(a, b + 1)
        q = {}
        used = [s for s in SIDES if active[s]] or ["right"]
        q["seen"] = float(min(m[s[0]]["seen"][up[s]].mean() if up[s].any() else 0 for s in used))
        gaps, shape = [], []
        for s in used:
            k = m[s[0]]
            ok = k["seen"].copy()
            ok[:a] = ok[b + 1 :] = False
            if ok.sum() < 4:
                gaps.append(9.0)
                shape.append(9.0)
                continue
            size = np.linalg.norm(k["p2"][ok][:, 9] - k["p2"][ok][:, 0], axis=1)
            size = np.maximum(size, np.median(size))
            gaps.append(
                float(
                    np.median(
                        np.linalg.norm(
                            k["p2"][ok][:, H.PALM].mean(1) - k["sam2"][ok][:, H.PALM].mean(1),
                            axis=1,
                        )
                        / size
                    )
                )
            )
            mine = p[s][ok][:, 2:, :2] * [1, -1]
            mine = mine - mine[:, :1]
            theirs = k["p2"][ok] - k["p2"][ok][:, :1]
            unit = lambda v: (
                v
                / np.maximum(
                    np.linalg.norm(v[:, 9], axis=1),
                    0.7 * np.median(np.linalg.norm(v[:, 9], axis=1)),
                )[:, None, None]
            )
            shape.append(
                float(np.median(np.linalg.norm(unit(mine) - unit(theirs), axis=2).mean(1)))
            )
        q["track_gap"], q["finger_gap"] = max(gaps), max(shape)
        touch = None
        if (
            len(used) == 2
        ):  # Closest points of the two hands, in the video (hand sizes) and on the avatar (metres)
            r, l = m["r"], m["l"]
            both = np.where(r["seen"] & l["seen"] & on)[0]
            if len(both) >= 4:
                size = np.median(
                    [
                        np.linalg.norm(k["p2"][both][:, 9] - k["p2"][both][:, 0], axis=1)
                        for k in (r, l)
                    ]
                )
                d2 = (
                    np.linalg.norm(r["p2"][both][:, :, None] - l["p2"][both][:, None], axis=-1).min(
                        (1, 2)
                    )
                    / size
                )
                d3 = np.linalg.norm(
                    p["right"][both][:, 2:, None] - p["left"][both][:, None, 2:], axis=-1
                ).min((1, 2))
                touch = (
                    float(np.mean(d2 < 0.2)),
                    float(np.median(d3[d2 < 0.2])) if (d2 < 0.2).sum() >= 3 else None,
                )
        wr = np.concatenate([p[s][sl][:, 2] for s in used], 1)
        fps = float(z["fps"])
        jerk = np.linalg.norm(np.diff(wr, 3, axis=0), axis=1) if len(wr) > 6 else np.zeros(1)
        q["shake_cm"] = float(np.percentile(jerk, 95) * 100)
        q["reach_cm"] = round(max(rep["right"], rep["left"]) * 100, 1)
        pickle.dump((bones, t, joints), open(RUN + f"clips/{name}.pkl", "wb"))
        return name, dict(
            q,
            active=active,
            up={s: float(up[s].mean()) for s in SIDES},
            touch=touch,
            span=(int(a), int(b)),
            n=n,
            fps=fps,
            feat={s: [x[sl].astype(np.float32) for x in features(p[s])] for s in SIDES},
        )
    except Exception as e:
        return name, {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    os.makedirs(RUN + "clips", exist_ok=True)
    names = [
        os.path.basename(f)[:-4] for f in sorted(glob.glob(RUN + "fk/*.npz")) if ".tmp" not in f
    ][: int(sys.argv[1]) if len(sys.argv) > 1 else None]
    with ProcessPoolExecutor(4) as e:
        rows = dict(e.map(job, names, chunksize=8))
    bad = {k: v["error"] for k, v in rows.items() if "error" in v}
    print(len(rows), "videos,", len(bad), "errors", list(bad.items())[:5])
    pickle.dump(rows, open(RUN + "measure.pkl", "wb"))
    good = [v for v in rows.values() if "error" not in v]
    for k in ("seen", "track_gap", "finger_gap", "shake_cm", "reach_cm"):
        print(k, np.percentile([v[k] for v in good], [5, 25, 50, 75, 95]).round(2))
