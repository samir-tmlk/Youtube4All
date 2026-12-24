"""Works out how the body of `man-a` differs from the body of `woman-a`, and writes that to `man_shape.bin`.

    uv run --no-project --python 3.12 --with numpy --with scipy python scripts/avatar/man_shape.py MHR.npz

Both are the same body model on the same skeleton: Meta's Momentum Human Rig (Apache-2.0). MHR.npz is `lod0.npz` out
of `mhr-assets-v1-lod0.zip` of release v1.2.2 (https://github.com/facebookresearch/MHR/releases). It is only needed to
change the man's body; the result is small and part of the repository, so `build.py` runs without it.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from glb import Glb

HERE = Path(__file__).resolve().parent
WOMAN = HERE.parents[3] / "packs/asl-starter/avatars/woman-a.glb"
#: Identity of the man: number of the shape in MHR and how much of it. 0 to 19 are body, 20 to 39 head.
MAN = {0: -1.0, 1: -1.8, 2: -0.2, 20: -0.10, 21: 0.35, 22: -1.25, 23: 0.35, 24: -1.35, 25: -0.55, 26: -0.55, 28: 0.4}
#: How far the front of his body may be outside of hers (m) at the hips, belly, chest and neck.
FRONT = 0.012, 0.007, 0.002, 0.0005
#: Samples of the surface that are kept: head, hands, everything else.
KEEP = 9000, 3500, 6500


def normals(p, f):
    a, b, c = (p[f[:, k]] for k in range(3))
    n, face = np.zeros_like(p), np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, f[:, k], face)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def fit(base, shapes, faces, points):
    """The identity whose surface comes closest to `points`."""
    c = np.zeros(len(shapes))
    for _ in range(25):
        v = base + np.tensordot(c, shapes, 1)
        far, i = cKDTree(v).query(points, workers=-1)
        n, w = normals(v, faces)[i], 1 / (1 + (far / 0.004) ** 2)
        gap = points - base[i]
        rows = [(shapes[:, i] * n).sum(-1).T * w[:, None], *(0.15 * shapes[:, i, k].T * w[:, None] for k in range(3))]
        a = np.concatenate(rows)
        y = np.concatenate([(gap * n).sum(-1) * w, *(0.15 * gap[:, k] * w for k in range(3))])
        c = np.linalg.solve(a.T @ a + 3e-8 * len(points) * np.eye(len(shapes)), a.T @ y)
    return c


def spread(p, count, seed=7):
    """An even choice of `count` points."""
    r = np.random.default_rng(seed)
    size = 0.0005
    while True:
        cell = np.unique(np.floor(p / size).astype(int), axis=0, return_index=True)[1]
        if len(cell) <= count:
            return np.sort(cell)
        size *= 1.03 + 0 * r.random()


def flatter(p, move, n):
    """Holds back how far his front comes out: hands pass close to the chest in many signs, solved on her body."""
    ramp = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))  # noqa: E731
    out = (move * n).sum(1)
    most = np.interp(p[:, 1], (0.95, 1.20, 1.33, 1.41), FRONT)
    front = ramp(1.525, 1.495, p[:, 1]) * ramp(-0.02, 0.04, p[:, 2]) * ramp(0.23, 0.17, np.abs(p[:, 0])) * ramp(0.80, 0.95, p[:, 1])
    return move - ((np.maximum(out, 0) - most * np.tanh(np.maximum(out, 0) / most)) * front)[:, None] * n


def main(path):
    m = np.load(path)
    base, shapes, faces = m["base_shape"] / 100.0, (m["shape_vectors"] if "shape_vectors" in m else m["shapes"])[:45] / 100.0, m["faces"]
    g = Glb(WOMAN)
    skin = np.concatenate([g.get(g.mesh(n)["attributes"]["POSITION"]) for n in ("face", "skin")])
    woman = base + np.tensordot(fit(base, shapes, faces, skin), shapes, 1)
    c = np.zeros(45)
    c[list(MAN)] = list(MAN.values())
    man = woman + flatter(woman, base + np.tensordot(c, shapes, 1) - woman, normals(woman, faces))
    head, hand = woman[:, 1] > 1.44, np.abs(woman[:, 0]) > 0.52
    rest = ~head & ~hand
    pick = np.concatenate([np.where(k)[0][spread(woman[k], n)] for k, n in zip((head & (np.abs(woman[:, 0]) < 0.1), hand, rest | (head & (np.abs(woman[:, 0]) >= 0.1))), KEEP)])
    n = np.round(normals(man, faces)[pick] * 127).astype(np.int8)
    with open(HERE / "man_shape.bin", "wb") as out:  # a numpy archive
        np.savez_compressed(out, at=woman[pick].astype(np.float32), move=(man - woman)[pick].astype(np.float16), normal=n)
    d = np.linalg.norm(man - woman, axis=1) * 1000
    eye = np.linalg.norm(np.abs(woman) * [1, 1, 1] - [0.0324, 1.6256, 0.105], axis=1)
    print(f"{len(pick)} points; moves mm: head {d[head].max():.1f}, hands {d[hand].max():.1f}, body {d[rest].max():.1f}")
    for r in (0.017, 0.02, 0.025, 0.03, 0.04):
        k = (eye < r) & (woman[:, 2] > 0.09)
        print(f"near the eye < {r * 1000:.0f} mm: median {np.median(d[k]):.1f}, max {d[k].max():.1f}, mean {(man - woman)[k & (woman[:, 0] > 0)].mean(0) * 1000}")


if __name__ == "__main__":
    main(sys.argv[1])
