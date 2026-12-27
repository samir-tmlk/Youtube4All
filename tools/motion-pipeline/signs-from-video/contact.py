"""Hands that meet in the picture must touch: one camera sees left/right and up/down well but guesses depth.
The gap in depth is closed until the surfaces just touch, for hand on hand and for hand on forearm or elbow (TREE)."""

import collections
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

import measure as M

RUN = M.RUN
# Thickness of each finger bone and of the palm (metres), measured on the avatar's skin (tests/helpers/avatarBody.ts).
BONE_R = [
    0.017,
    0.0104,
    0.009,
    0.010,
    0.0081,
    0.0072,
    0.0102,
    0.0083,
    0.0074,
    0.0097,
    0.0079,
    0.0073,
    0.0082,
    0.0074,
    0.0066,
]
BONES = [(1 + 4 * f + j, 2 + 4 * f + j, BONE_R[3 * f + j]) for f in range(5) for j in range(3)] + [
    (0, 5 + 4 * f, 0.011) for f in range(4)
]
AT = [
    (a, b, r, k)
    for a, b, r in BONES
    for k in ((0.05, 0.35, 0.65, 0.95) if a else (0.1, 0.3, 0.5, 0.7, 0.9))
]
FROM, TO, HAND_R, ALONG = (np.array(x) for x in zip(*AT))
WIDE = float(os.environ.get("WIDE", "0.16"))
SMOOTH = float(os.environ.get("SMOOTH", "0.7"))  # Frames: a chop (STOP) is on the palm for three.
FRONT = 0  # Which arm the signers of this sign agree is in front (front.py): 1 left, -1 right, 0 unknown.
DZ = np.arange(-0.18, 0.1801, 0.004)


def surface(p):
    """Points and radii covering a hand with its palm, then the forearm from elbow to wrist."""
    h = p[:, 2:]
    skin = h[:, FROM] * (1 - ALONG)[None, :, None] + h[:, TO] * ALONG[None, :, None]
    k = np.linspace(0, 0.85, 7)[None, :, None]
    arm = p[:, 1:2] * (1 - k) + p[:, 2:3] * k
    return (skin, HAND_R), (arm, np.linspace(0.036, 0.024, 7))


def pairs(p):
    """Hand on hand, right hand on left forearm, left hand on right forearm: (gap vectors left minus right, radii)."""
    (hr, rr), (ar, sr) = surface(p["right"])
    (hl, rl), (al, sl) = surface(p["left"])
    make = lambda a, ra, b, rb: (
        (b[:, None] - a[:, :, None]).reshape(len(a), -1, 3),
        (ra[:, None] + rb[None]).reshape(-1),
    )
    return {
        "hands": make(hr, rr, hl, rl),
        "right on arm": make(hr, rr, al, sl),
        "left on arm": make(ar, sr, hl, rl),
    }


def hands(p):
    (hr, rr), _ = surface(p["right"])
    (hl, rl), _ = surface(p["left"])
    return {"right": (hr, rr), "left": (hl, rl)}


def flat(p):
    """Per kind, how far apart the surfaces are in the picture, per frame (metres; 0 or less means they meet)."""
    return {k: (np.linalg.norm(d[..., :2], axis=-1) - r).min(1) for k, (d, r) in pairs(p).items()}


def job(name):
    b, t, _ = pickle.load(open(RUN + f"clips/{name}.pkl", "rb"))
    f = flat(M.pose(b))
    a, e = R[name]["span"]
    return name, {
        k: float((v[a : e + 1] < (0.012 if k == "hands" else 0.04)).mean()) for k, v in f.items()
    }


R = (
    {k: v for k, v in pickle.load(open(RUN + "measure.pkl", "rb")).items() if "error" not in v}
    if os.path.exists(RUN + "measure.pkl")
    else {}
)


def offsets(p, kind, was, apart=0.0, only_open=False):
    """Per frame, how to move each hand (right, left) so that this pair touches, on top of the moves already made."""
    d, r = pairs(p)[kind]
    r = r + apart
    n = len(d)
    far, close, reach = (0.030, 0.012, 0.03) if kind == "hands" else (0.055, 0.040, 0.05)
    plane = np.linalg.norm(d[..., :2], axis=-1) - r
    near = plane.min(1)
    w = np.clip((far - near) / (far - close), 0, 1)
    w = w * w * (3 - 2 * w)
    move = np.zeros((n, 3))
    ways = np.zeros((n, 2))
    for i in np.where(plane.min(1) <= 0 if only_open else w > 0)[0]:
        few = np.argsort(plane[i])[:400]
        gap = (
            np.sqrt(np.sum(d[i, few, :2] ** 2, -1)[:, None] + (d[i, few, 2:] + DZ[None]) ** 2)
            - r[few, None]
        ).min(0)
        if gap[len(DZ) // 2] <= 0.002:
            # Inside each other. The camera sees sideways and up or down well and depth badly: open in depth, by the least that clears.
            if gap[len(DZ) // 2] >= -0.001:
                continue
            free = DZ[gap >= -0.001]
            ways[i] = [min(free[free > 0], default=0.2), max(free[free < 0], default=-0.2)]
            if abs(ways[i]).min() <= 0.10:
                near[i] = 0
                continue
            v = (
                d[i].copy()
            )  # Inside each other: slide them apart the shortest way, a deepest point at a time.
            for _ in range(12):
                far_ = np.linalg.norm(v, axis=-1)
                j = np.argmin(far_ - r)
                deep = r[j] - far_[j]
                if deep <= 0.001:
                    break
                near[i] = 0
                push = v[j] / max(far_[j], 1e-6) * min(deep, 0.01)
                v = v + push
                move[i] += push
            ways[i] = 0
            move[i] = np.clip(move[i], -0.01, 0.01)
            continue  # Interlocked fingers: rather a little inside than beside.
        if only_open:
            continue
        ok = np.where(gap <= 0.001)[0]
        z = DZ[ok[np.argmin(abs(DZ[ok]))]] if len(ok) else DZ[np.argmin(gap)]
        v = d[i] + [0, 0, z]
        j = np.argmin(np.linalg.norm(v, axis=-1) - r)
        left = np.linalg.norm(v[j]) - r[j]
        move[i] = [0, 0, z] - (v[j] / max(np.linalg.norm(v[j]), 1e-6) * min(max(left, 0), reach))
    # The same hand stays in front for as long as they are on each other.
    inside = np.where(ways[:, 0] > 0)[0]
    for run in np.split(inside, np.where(np.diff(inside) > 4)[0] + 1):
        if len(run):
            side = int(np.abs(ways[run, 1]).sum() < ways[run, 0].sum())
            known = {1: 0, -1: 1}.get(FRONT, side)
            side = known if np.median(np.abs(ways[run, known])) <= 0.12 else side
            ok = np.abs(ways[run, side]) <= 0.12
            move[run[ok]] = np.outer(ways[run[ok], side], [0, 0, 1])
    if only_open:
        full = gaussian_filter1d(move, max(1.0, 0.75 * SMOOTH), axis=0)
    else:
        full = (
            gaussian_filter1d(move * w[:, None], 2.0, axis=0)
            / np.maximum(gaussian_filter1d(w, 2.0), 0.35)[:, None]
        )
    if not only_open and np.any(near == 0):
        w = np.where(near == 0, 1.0, w)
    share = {"hands": (-0.5, 0.5), "right on arm": (-1, 0), "left on arm": (0, 1)}[kind]
    return was[0] + share[0] * full, was[1] + share[1] * full


def spacing(name):
    """Where the left hand's points lie from the right hand's in the video, in metres at the avatar's hand size:
    (frames, 21, 21, 2). WiLoR's points where it saw both hands, SAM 3D Body's in the other frames."""
    m = M.H.match(name)
    size = lambda p: sum(
        np.linalg.norm(p[..., 1 + 4 * f + j, :] - p[..., 2 + 4 * f + j, :], axis=-1)
        for f in range(1, 5)
        for j in range(3)
    )
    P0, N = M.P0, M.N
    mine = size(
        np.stack(
            [P0[N["r_wrist"]]]
            + [P0[N[f"r_{k}{x}"]] for k in M.H.KEYS for x in ("1", "2", "3", "_null")]
        )
    )
    r, l = m["r"], m["l"]
    both = r["seen"] & l["seen"]
    if both.sum() < 3:
        return None
    scale = np.full(len(both), np.nan)
    scale[both] = np.mean([k["px"][both] * size(k["p3"][both]) / mine for k in (r, l)], 0)
    at = np.where(both)[0]
    scale = np.interp(np.arange(len(both)), at, scale[at])
    pick = lambda k: np.where(both[:, None, None], k["p2"], k["sam2"])
    a, b = pick(r), pick(l)
    return (b[:, None] - a[:, :, None]) / scale[:, None, None, None] * [1, -1]


def beside(p, seen, was):
    """Per frame, move the hands sideways and up or down so that their nearest points are spaced as in the video."""
    have = p["left"][:, None, 2:, :2] - p["right"][:, 2:, None, :2]
    d = np.linalg.norm(seen, axis=-1)
    low = d.min((1, 2))
    w = np.exp(-((d / 0.02) ** 2) + (low / 0.02)[:, None, None] ** 2)
    fix = np.sum(w[..., None] * (seen - have), (1, 2)) / w.sum((1, 2))[:, None]
    x = np.clip((0.08 - low) / 0.05, 0, 1)
    x = x * x * (3 - 2 * x)
    fix = np.clip(fix, -WIDE, WIDE)
    full = (
        gaussian_filter1d(fix * x[:, None], SMOOTH, axis=0)
        / np.maximum(gaussian_filter1d(x, SMOOTH), 0.35)[:, None]
    )
    full = np.concatenate([full, np.zeros((len(full), 1))], 1)
    return was[0] - full / 2, was[1] + full / 2


def placed(p, seen, lo, hi):
    """Worst moment (cm, held for three frames) of one hand's place relative to the other against the video, while they are close there."""
    d = np.linalg.norm(seen, axis=-1)[lo : hi + 1]
    low = d.min((1, 2))
    close = low < 0.03
    if close.sum() < 2:
        return 0.0
    have = (p["left"][:, None, 2:, :2] - p["right"][:, 2:, None, :2])[lo : hi + 1]
    w = np.exp(-((d / 0.03) ** 2) + (low / 0.03)[:, None, None] ** 2)
    off = (
        np.linalg.norm(
            np.sum(w[..., None] * (seen[lo : hi + 1] - have), (1, 2)) / w.sum((1, 2))[:, None],
            axis=1,
        )[close]
        * 100
    )
    return float(np.sort(off)[-min(3, len(off))])


def steady(convert, kinds, apart, seen, span, onto=None):
    """The smoothest movement that still puts the hands where the video has them: 2 frames of smoothing, less for quick contacts."""
    global SMOOTH
    best = None
    for SMOOTH in (3.0, 2.0, 1.2, 0.7):
        out = solve(convert, kinds, apart, seen, onto)
        if seen is None or "hands" not in kinds:
            return out
        off = placed(M.pose(out[0]), seen, *span)
        if best is None or off < best[0] - 0.3:
            best = (off, out)
        if off <= 1.5:
            break
    return best[1]


def solve(convert, kinds, apart=0.0, seen=None, onto=None):
    """Repeat a few times: moving a hand also moves its elbow. convert(moves) gives the clip; returns it and the remaining gap."""
    out = convert(None)
    n = len(out[1])
    was = (np.zeros((n, 3)), np.zeros((n, 3)))
    for step in range(
        4 if kinds or onto else 0
    ):  # First the spacing in the picture and the depth...
        last = was
        p = M.pose(out[0])
        if onto is not None:  # Each hand on its place of the face, the neck or the other arm.
            f = onto(out[0], {s: q for s, q in p.items()}, SMOOTH)
            was = tuple(was[i] + f[i] for i in (0, 1))
            p = {s: p[s] + f[i][:, None] for i, s in enumerate(("right", "left"))}
            last = was
        if seen is not None and "hands" in kinds:
            was = beside(p, seen, was)
            p = {s: p[s] + (was[i] - last[i])[:, None] for i, s in enumerate(("right", "left"))}
        for k in kinds:
            was = offsets(p, k, was)
        was = tuple(np.clip(x, -0.15, 0.15) for x in was)
        out = convert(was)
    for step in range(
        8 if kinds or seen is not None or onto is not None else 0
    ):  # ...then nothing inside anything else, also in signs that do not touch.
        p = M.pose(out[0])
        new = was
        for k in ("hands", "right on arm", "left on arm"):
            new = offsets(p, k, new, apart if k == "hands" else 0.0, True)
        if onto is not None:
            f = onto(
                out[0],
                {s: p[s] + (new[i] - was[i])[:, None] for i, s in enumerate(("right", "left"))},
                SMOOTH,
                True,
            )
            new = tuple(new[i] + f[i] for i in (0, 1))
        if max(np.abs(new[i] - was[i]).max() for i in (0, 1)) < 0.001:
            break
        was = tuple(np.clip(x, -0.15, 0.15) for x in new)
        out = convert(was)
    return out


def gaps(p, kinds, span):
    """Median 3D gap (cm) while the pair meets in the picture."""
    out = {}
    for k in kinds:
        d, r = pairs(p)[k]
        near = (np.linalg.norm(d[..., :2], axis=-1) - r).min(1) < 0.012
        near[: span[0]] = near[span[1] + 1 :] = False
        if near.any():
            out[k] = round(float(np.median((np.linalg.norm(d, axis=-1) - r).min(1)[near]) * 100), 1)
    return out


if __name__ == "__main__":
    two = [n for n, v in R.items() if all(v["active"].values())]
    with ProcessPoolExecutor(4) as e:
        seen = dict(e.map(job, two, chunksize=16))
    by = collections.defaultdict(list)
    for n, v in seen.items():
        by[n.split("~")[1]].append((n, v))
    total = collections.Counter(n.split("~")[1] for n in R)
    rule = {}
    for g, rows in by.items():
        for k in ("hands", "arm"):
            part = [
                v["hands"] if k == "hands" else max(v["right on arm"], v["left on arm"])
                for _, v in rows
            ]
            # Most signers touch for a while, or nearly all touch briefly (STOP, TOUCH).
            if sum(x >= 0.2 for x in part) >= 0.6 * total[g] or (
                k == "hands" and sum(x >= 0.09 for x in part) >= 0.8 * total[g]
            ):
                rule.setdefault(g, {})[k] = round(float(np.median(part)), 2)
    # Hand on hand explains most arm overlaps, as the wrist is close by: keep the arm only without the hands.
    rule = {
        g: v if len(v) < 2 else {"hands": v["hands"]} if v["hands"] >= 0.2 else {"arm": v["arm"]}
        for g, v in rule.items()
    }
    json.dump({"rule": rule, "seen": seen}, open(RUN + "contacts.json", "w"))
    print(len(rule), "versions touch:")
    print({g: v for g, v in sorted(rule.items())})
    print(
        "two hands, no contact:",
        sorted(g for g in by if g not in rule and len(by[g]) >= 0.6 * total[g]),
    )
