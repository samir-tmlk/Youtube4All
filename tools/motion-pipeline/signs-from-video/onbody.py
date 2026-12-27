"""Is each hand where the signer's is on the body? Every hand point is compared with marks on the head, the neck, the shoulders and the
chest: the same marks on the signer (SAM 3D Body's skeleton) and on the avatar. python onbody.py PACK [SIGNS]"""

import functools
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation as R

import measure as M
import paths

C, H, N, P0, RUN = M.C, M.H, M.N, M.P0, M.RUN
GLB = paths.AVATAR
HEAD0 = P0[N["c_head"]]


@functools.lru_cache(None)
def skin():
    """The avatar's skin and shirt at rest, without arms: points, and whether each follows the head."""
    raw = open(GLB, "rb").read()
    n = struct.unpack("<I", raw[12:16])[0]
    g = json.loads(raw[20 : 20 + n])
    data = raw[28 + n :]

    def read(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        t = {5121: np.uint8, 5123: np.uint16, 5126: np.float32}[a["componentType"]]
        w = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        size = np.dtype(t).itemsize * w
        stride = v.get("byteStride", size)
        return (
            np.stack([np.frombuffer(data, t, w, o + k * stride) for k in range(a["count"])])
            if stride != size
            else np.frombuffer(data, t, w * a["count"], o).reshape(-1, w)
        )

    names = [g["nodes"][j]["name"] for j in g["skins"][0]["joints"]]
    pts, head = [], []
    for m in g["meshes"]:
        if m["name"] not in ("face", "skin", "outfit"):
            continue
        a = m["primitives"][0]["attributes"]
        p = read(a["POSITION"])
        j = read(a["JOINTS_0"])
        w = read(a["WEIGHTS_0"])
        top = np.array(names)[j[np.arange(len(j)), w.argmax(1)]]
        keep = np.array(
            [
                x.startswith(
                    (
                        "c_head",
                        "c_jaw",
                        "c_neck",
                        "c_spine",
                        "r_clavicle",
                        "l_clavicle",
                        "c_t",
                        "r_eye",
                        "l_eye",
                    )
                )
                for x in top
            ]
        )
        top_ = np.array([x.startswith(("c_head", "c_jaw", "c_t", "r_eye", "l_eye")) for x in top])
        pts.append(p[keep])
        head.append(top_[keep])
        # The shirt has few corner points: fill its triangles with points 4 mm apart.
        tri = read(m["primitives"][0]["indices"]).reshape(-1, 3).astype(int)
        tri = tri[keep[tri].all(1)]
        c = p[tri].astype(float)
        steps = np.ceil(np.linalg.norm(c - np.roll(c, 1, 1), axis=2).max(1) / 0.004).astype(int)
        for k in np.unique(steps[steps > 1]):
            q = c[steps == k]
            k = min(k, 40)
            u, v = np.array([(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]).T
            pts.append(
                (
                    q[:, :1] * u[None, :, None]
                    + q[:, 1:2] * v[None, :, None]
                    + q[:, 2:] * (1 - u - v)[None, :, None]
                ).reshape(-1, 3)
            )
            head.append(
                np.repeat(
                    top_[
                        tri[
                            steps == k if (steps == k).sum() == len(q) else np.zeros(len(tri), bool)
                        ][:, 0]
                    ]
                    if (steps == k).sum() == len(q)
                    else np.zeros(len(q), bool),
                    len(u),
                )
            )
    return np.concatenate(pts).astype(float), np.concatenate(head)


def front(x, y, r=0.012):
    """The front of the avatar's surface at this place of the picture."""
    p, h = skin()
    near = np.hypot(p[:, 0] - x, p[:, 1] - y) < r
    p = p[near]
    return [x, y, float(p[:, 2].max())] if len(p) and p[:, 2].max() > 0 else None


HEADMARKS = [
    (x, y) for y in (1.70, 1.665, 1.63, 1.595, 1.56, 1.525) for x in (-0.07, -0.035, 0, 0.035, 0.07)
]
BODYMARKS = [
    (x, y)
    for y, xs in (
        (1.50, (-0.03, 0, 0.03)),
        (1.475, (-0.045, 0, 0.045)),
        (1.445, (-0.05, 0, 0.05)),
        (1.415, (-0.06, 0, 0.06)),
    )
    for x in xs
]  # Neck and collar: lower down hands mostly pass in front.


CHEST = [(x, y) for y in (1.36, 1.29, 1.21, 1.13, 1.05) for x in (-0.13, -0.065, 0, 0.065, 0.13)]


@functools.lru_cache(None)
def marks():
    head = [m for m in (front(*q) for q in HEADMARKS) if m]
    body = [m for m in (front(*q) for q in BODYMARKS) if m]
    return np.array(head), np.array(body)


@functools.lru_cache(4)
def signer(name):
    """The signer's hand points and the same marks on them, in metres at the avatar's size, x and y as in the picture."""
    z = np.load(RUN + f"fk/{name}.npz")
    P = z["p"].copy()
    Q0 = C.Q0
    turn = {n: R.from_quat(z["q"][:, i]) * Q0[i].inv() for n, i in N.items()}
    if H.load(name) is not None:
        H.correct(name, P, turn, N, P0)
    at = lambda n: P[:, N[n]]
    long = lambda a, b: (
        np.median(np.linalg.norm(at(a) - at(b), axis=1)) / np.linalg.norm(P0[N[a]] - P0[N[b]])
    )
    face, wide = long("c_head", "r_eye"), long("r_uparm", "l_uparm")
    hm, bm = marks()
    chest = np.array([m for m in (front(*q, 0.02) for q in CHEST) if m])
    head = turn["c_head"]
    heads = at("c_head")[:, None] + np.stack([head.apply(m - HEAD0) for m in hm], 1) * face
    # Neck and chest: across along the shoulders, up from between them to the bottom of the head.
    mid = (at("r_uparm") + at("l_uparm")) / 2
    mid0 = (P0[N["r_uparm"]] + P0[N["l_uparm"]]) / 2
    side = H.unit(at("l_uparm") - at("r_uparm"))
    up = at("c_neck") - at("c_spine2")
    up = H.unit(up - np.sum(up * side, 1, keepdims=True) * side)
    out = np.cross(side, up)
    neck = np.median(np.sum((at("c_head") - mid) * up, 1)) / (HEAD0 - mid0)[1]
    bodies = np.stack(
        [
            mid
            + (m - mid0)[0] * wide * side
            + (m - mid0)[1] * (neck if m[1] > mid0[1] else wide) * up
            + (m - mid0)[2] * wide * out
            for m in np.concatenate([bm, chest])
        ],
        1,
    )
    k = len(bm)
    hands = {
        s: np.stack(
            [at(f"{s[0]}_wrist")]
            + [at(f"{s[0]}_{k}{j}") for k in H.KEYS for j in ("1", "2", "3", "_null")],
            1,
        )
        for s in M.SIDES
    }
    size = {s: long(f"{s[0]}_wrist", f"{s[0]}_middle1") for s in M.SIDES}
    out = {
        s: ((h[:, :, None] - np.concatenate([heads, bodies[:, :k]], 1)[:, None]) / size[s])
        for s, h in hands.items()
    }
    return {
        **out,
        **{
            s + " chest": (h[:, :, None] - bodies[:, k:][:, None]) / size[s]
            for s, h in hands.items()
        },
    }


def avatar(bones, n):
    """The marks on the avatar in a clip (frames, marks, 3): only its head moves."""
    hm, bm = marks()
    if "head" in bones:
        q = np.array([k["q"] for k in bones["head"]])[:n]
        r = R.from_quat(q)
        heads = HEAD0 + np.stack([r.apply(m - HEAD0) for m in hm], 1)
    else:
        heads = np.repeat(hm[None], n, 0)
    return np.concatenate([heads, np.repeat(bm[None], n, 0)], 1)


FAR = 0.035  # Closer than this to a mark in the picture: the hand is on (or in front of) the body there.


def fix(seen, hand, spots):
    """Per frame, how to move this hand in the picture so that it covers the same marks, and how near it is to them (metres)."""
    d = np.linalg.norm(seen[..., :2], axis=-1)
    low = d.min((1, 2))
    w = np.exp(-((d / 0.03) ** 2) + (low / 0.03)[:, None, None] ** 2)
    have = hand[:, :, None, :2] - spots[:, None, :, :2]
    return np.sum(w[..., None] * (seen[..., :2] - have), (1, 2)) / w.sum((1, 2))[:, None], low


@functools.lru_cache(None)
def relief():
    """How far forward the avatar's skin is, on a 4 mm grid: the head in its own frame, and the neck and collar."""
    p, h = skin()
    out = []
    for q in (p[h] - HEAD0, p[~h & (p[:, 1] > 1.38)], p[~h & (p[:, 1] > 0.95) & (p[:, 1] <= 1.39)]):
        lo = q[:, :2].min(0) - 0.004
        ij = ((q[:, :2] - lo) / 0.004).astype(int)
        g = np.full(ij.max(0) + 2, -np.inf)
        np.maximum.at(g, (ij[:, 0], ij[:, 1]), q[:, 2])
        for _ in range(3):  # Fill the holes between the points of the mesh.
            pad = np.pad(g, 1, constant_values=-np.inf)
            near = np.stack(
                [
                    pad[1 + i : g.shape[0] + 1 + i, 1 + j : g.shape[1] + 1 + j]
                    for i in (-1, 0, 1)
                    for j in (-1, 0, 1)
                ]
            )
            g = np.where(np.isinf(g) & ((~np.isinf(near)).sum(0) >= 3), near.max(0), g)
        out.append((lo, g))
    return out


def gap(skinpoints, radii, bones, chest=False):
    """Per frame, how far in front of the head and neck this hand's surface is (metres; negative: inside; inf: not in front of them)."""
    n = len(skinpoints)
    best = np.full(n, np.inf)
    r = (
        R.from_quat(np.array([k["q"] for k in bones["head"]])[:n])
        if "head" in bones
        else R.identity(n)
    )
    local = np.stack(
        [r.inv().apply(skinpoints[:, i] - HEAD0) for i in range(skinpoints.shape[1])], 1
    )
    for (lo, g), q in list(zip(relief(), (local, skinpoints, skinpoints)))[
        slice(2, 3) if chest else slice(0, 2)
    ]:
        ij = np.floor((q[..., :2] - lo) / 0.004).astype(int)
        ok = ((ij >= 0) & (ij < g.shape)).all(-1)
        z = np.full(ok.shape, -np.inf)
        z[ok] = g[ij[ok][:, 0], ij[ok][:, 1]]
        d = np.where(np.isinf(z), np.inf, q[..., 2] - radii - z)
        d = np.where(d < (-0.25 if chest else -0.09), np.inf, d)
        best = np.minimum(best, d.min(1))  # Far behind the skin: behind the head.
    return best


def sleeve(p, bones):
    """Per frame, how far in front of the shirt a forearm is (metres; negative: inside; 0.5 when it is beside the body)."""
    import contact as K

    points, radii = K.surface(p)[1]
    g = gap(points, radii, bones, True)
    return np.where(np.isfinite(g), g, 0.5)


def armmarks(p):
    return p[:, 1:2] + np.linspace(0, 0.9, 7)[None, :, None] * (p[:, 2:3] - p[:, 1:2])


@functools.lru_cache(4)
def onarm(name):
    """The same for marks along the other forearm, elbow to wrist."""
    z = np.load(RUN + f"fk/{name}.npz")
    P = z["p"].copy()
    turn = {n: R.from_quat(z["q"][:, i]) * C.Q0[i].inv() for n, i in N.items()}
    if H.load(name) is not None:
        H.correct(name, P, turn, N, P0)
    at = lambda n: P[:, N[n]]
    long = lambda a, b: (
        np.median(np.linalg.norm(at(a) - at(b), axis=1)) / np.linalg.norm(P0[N[a]] - P0[N[b]])
    )
    out = {}
    for s, o in (("right", "l"), ("left", "r")):
        h = np.stack(
            [at(f"{s[0]}_wrist")]
            + [at(f"{s[0]}_{k}{j}") for k in H.KEYS for j in ("1", "2", "3", "_null")],
            1,
        )
        e, w = at(o + "_lowarm"), at(o + "_wrist")
        m = e[:, None] + np.linspace(0, 0.9, 7)[None, :, None] * (w - e)[:, None]
        out[s] = (h[:, :, None] - m[:, None]) / long(o + "_lowarm", o + "_wrist")
    return out


def ease(v, w, s):
    return M.gaussian(v * w[:, None], s) / np.maximum(M.gaussian(w, s), 0.35)[:, None]


CLOTH = 0.006  # The shirt moves a little with the shoulders.
SKIN = 0.004  # Resting on the skin: the player's own head outline is a little wider than the mesh.


def pull(name, gloss, active, kinds, surface):
    """moves(bones, p) -> how to move each hand so that it lies on the signer's place of the head, neck or other arm, and on the skin."""
    seen = signer(name)
    arm = onarm(name) if any("arm" in k for k in kinds) else None
    share, near = json.load(open(RUN + "face.json"))["signs"].get(gloss, (0, 99))
    touches = share >= 0.6 and near <= 5.4
    share, near = json.load(open(RUN + "chest.json"))["signs"].get(gloss, (0, 99))
    chest = share >= 0.6 and near <= 8 and not any("arm" in k for k in kinds)

    def moves(bones, p, smooth, out_only=False):
        n = len(p["right"])
        spots = avatar(bones, n)
        out = {}
        deep = {}
        for side in M.SIDES:
            out[side] = np.zeros((n, 3))
            if not active[side]:
                continue
            f, low = fix(seen[side][:n], p[side][:, 2:], spots)
            x = (0.0 if out_only or not touches else 1.0) * np.clip((0.06 - low) / 0.035, 0, 1)
            x = x * x * (3 - 2 * x)
            if x.max() > 0:
                out[side][:, :2] = ease(np.clip(f, -0.12, 0.12), x, smooth)
            if not out_only and arm is not None and f"{side} on arm" in kinds:
                o = "left" if side == "right" else "right"
                f2, low2 = fix(arm[side][:n], p[side][:, 2:], armmarks(p[o]))
                y = np.clip((0.09 - low2) / 0.05, 0, 1)
                y = y * y * (3 - 2 * y)
                out[side][:, :2] += ease(np.clip(f2, -0.12, 0.12), y * (1 - x), smooth)
            pts, radii = surface(p)[side]
            g = gap(pts + out[side][:, None], radii, bones)
            on = np.where(g < 0.12)[0]
            z = np.zeros(n)
            w = np.zeros(n)
            for run in np.split(
                on, np.where(np.diff(on) > 3)[0] + 1
            ):  # One contact: one distance for all of it, so that the movement keeps its shape.
                if not len(run):
                    continue
                least = np.sort(g[run])[min(1, len(run) - 1)]
                w[run] = 1
                if least < SKIN:
                    z[run] = SKIN - least
                elif not out_only and touches and low[run].min() < 0.03:
                    z[run] = SKIN - least
            out[side][:, 2] += M.gaussian(z, 2.5)
            g = gap(pts + out[side][:, None], radii, bones, True)
            on = np.where(g < 0.15)[0]
            z = np.zeros(n)
            for run in np.split(on, np.where(np.diff(on) > 3)[0] + 1):
                if not len(run) or p[side][run, 2, 1].max() < 1.0:
                    continue  # Hanging beside the body.
                least = np.sort(g[run])[min(1, len(run) - 1)]
                if least < SKIN + CLOTH or (chest and not out_only):
                    z[run] = SKIN + CLOTH - least
            deep[side] = M.gaussian(z, 2.5)
        if kinds and len(deep) == 2:
            deep = dict.fromkeys(
                M.SIDES, np.maximum(deep["right"], deep["left"])
            )  # Hands that touch stay together.
        if arm is None:  # A hand under the other elbow (TREE) stays on it.
            for side, z in deep.items():
                out[side][:, 2] += z
        return out["right"], out["left"]

    return moves


def worst(off, close):
    return (
        float(np.sort(off[close])[-min(3, close.sum()) :].min()) * 100 if close.sum() > 1 else None
    )


def job(a):
    pack, s, pick, span, active = a
    bones = json.load(open(f"{pack}/clips/{s}.signclip.json"))["bone_tracks"]
    if pick["mirror"]:
        import build as B

        bones = B.mirror(bones)
    p = M.pose(bones)
    n = min(len(x) for x in p.values())
    spots = avatar(bones, n)
    lo, hi = span
    seen = signer(pick["name"])
    out = {}
    for side in p:
        if not active[side]:
            continue
        m = min(n, hi + 1 - lo)
        f, low = fix(seen[side][lo : lo + m], p[side][:m, 2:], spots[:m])
        close = low < FAR
        off = np.linalg.norm(f, axis=1)
        v = worst(off, close)
        if v is None:
            continue
        i = np.where(close)[0][np.argmax(off[close])]
        mark = int(np.argmin(np.linalg.norm(seen[side][lo + i][..., :2], axis=-1).min(0)))
        allm = np.concatenate(marks())
        out[side] = {
            "off": round(v, 1),
            "mid": round(float(np.median(off[close])) * 100, 1),
            "way": [round(float(x) * 100, 1) for x in np.median(f[close], 0)],
            "frames": int(close.sum()),
            "near": [round(float(x), 2) for x in allm[mark][:2]],
        }
    return s, out


if __name__ == "__main__":
    pack = os.path.abspath(sys.argv[1])
    picks = json.load(open(RUN + "picks.json"))
    built = json.load(open(RUN + "built.json"))
    import pickle

    rows = pickle.load(open(RUN + "measure.pkl", "rb"))
    signs = sys.argv[2].split(",") if len(sys.argv) > 2 else list(picks)
    with ProcessPoolExecutor(5) as e:
        r = {
            s: v
            for s, v in e.map(
                job,
                [(pack, s, picks[s], built[s][1], rows[picks[s]["name"]]["active"]) for s in signs],
                chunksize=6,
            )
            if v
        }
    json.dump(r, open(RUN + "body.json", "w"))
    top = {s: max(v.values(), key=lambda x: x["off"]) for s, v in r.items()}
    print(
        len(r),
        "signs with a hand on the body; worst moment cm, percentiles 25 50 75 90",
        np.percentile([v["off"] for v in top.values()], [25, 50, 75, 90]).round(1),
    )
    votes = {}
    for f in ("votes-doubts.json", "votes-fixed.json", "votes-fixed2.json"):
        v = paths.read(f)
        votes.update(v.get("votes", v))
    for g in ("1", "2", "C", "X"):
        print(g, {s: top[s]["off"] for s, v in votes.items() if v == g and s in top})
    print("GIRAFFE", r.get("GIRAFFE"))
    print(
        "worst",
        {
            s: (v["off"], *v["way"], v["near"])
            for s, v in sorted(top.items(), key=lambda x: -x[1]["off"])[:40]
        },
    )
