"""Joint weights that keep limbs smooth when they bend. Plain numpy, so it also runs inside Blender.

The engine bends the skin with at most four joints per vertex. The best such weights are found from examples:
for real poses, the surface is first bent with a method that keeps its shape (delta mush: smooth the bent
surface, then put the detail of the resting surface back on), and then every vertex gets the joint weights
that come closest to it in all poses.
"""

import json

import numpy as np

CANDIDATES = 8
#: How far (m) the fit may be off before the weights leave their starting point.
TRUST_M = 0.0012


def load_poses(path):
    """Skinning matrices [pose, joint, 3, 4] and the joint names."""
    names = json.loads(open(f"{path}.json", encoding="utf8").read())
    return np.fromfile(path, np.float32).reshape(len(names["poses"]), len(names["joints"]), 3, 4), names["joints"], names["poses"]


def varied(matrices, count, start):
    """The first `start` poses, then the ones that differ most from those already chosen, `count` in all."""
    x = matrices[:, :, :, :3].reshape(len(matrices), -1)
    chosen = list(range(start))
    far = np.min([((x - x[i]) ** 2).sum(1) for i in chosen], 0)
    while len(chosen) < count:
        chosen.append(int(far.argmax()))
        far = np.minimum(far, ((x - x[chosen[-1]]) ** 2).sum(1))
    return np.array(chosen)


class Smoother:
    """Averages values over the neighbours of each vertex; vertices on an open edge stay."""

    def __init__(self, count, tris):
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        key, uses = np.unique(np.sort(e, 1), axis=0, return_counts=True)
        self.open = np.zeros(count, bool)
        self.open[key[uses == 1].reshape(-1)] = True
        both = np.concatenate([key, key[:, ::-1]])
        both = both[np.argsort(both[:, 0], kind="stable")]
        self.near = both[:, 1]
        self.degree = np.bincount(both[:, 0], minlength=count)
        self.used = self.degree > 0
        self.start = np.concatenate([[0], np.cumsum(self.degree)[:-1]])[self.used]

    def __call__(self, x, times, keep=None):
        shape = (-1,) + (1,) * (x.ndim - 1)
        still = self.open | ~self.used if keep is None else self.open | ~self.used | keep
        for _ in range(times):
            mean = np.zeros_like(x)
            mean[self.used] = np.add.reduceat(x[self.near], self.start, axis=0) / self.degree[self.used].reshape(shape)
            x = np.where(still.reshape(shape), x, 0.5 * x + 0.5 * mean)
        return x


def frames(x, tris, partner):
    """An orthonormal frame per vertex [vertex, pose, 3, 3] from its normal and the way to a neighbour."""
    n = np.zeros_like(x)
    face = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], face)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)
    t = x[partner] - x
    t -= (t * n).sum(-1, keepdims=True) * n
    t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-20)
    return np.stack([t, np.cross(n, t), n], -1)


def bend(p, weights, matrices):
    """Linear blend skinning: [vertex, pose, 3] for dense weights [vertex, joint]."""
    h = np.concatenate([p, np.ones((len(p), 1))], 1).astype(np.float32)
    out = np.zeros((len(p), len(matrices), 3), np.float32)
    for j in np.where(weights.any(0))[0]:
        v = np.where(weights[:, j] > 0)[0]
        out[v] += weights[v, j, None, None] * np.einsum("pab,vb->vpa", matrices[:, j], h[v])
    return out


def mushed(p, tris, weights, matrices, smoother, times):
    """The bent surface without pinches, spikes and lost volume."""
    partner = np.zeros(len(p), int)
    partner[smoother.used] = smoother.near[smoother.start]
    rest = smoother(p[:, None], times)
    detail = np.einsum("vpba,vpb->vpa", frames(rest, tris, partner), p[:, None] - rest)
    x = smoother(bend(p, weights, matrices), times)
    return (x + np.einsum("vpab,vpb->vpa", frames(x, tris, partner), np.repeat(detail, x.shape[1], 1))).astype(np.float32)


def on_simplex(w):
    """Nearest weights that are positive and add up to one."""
    s = -np.sort(-w, axis=1)
    c = np.cumsum(s, 1) - 1
    k = np.arange(1, w.shape[1] + 1)
    last = (s - c / k > 0).sum(1) - 1
    return np.maximum(w - (c[np.arange(len(w)), last] / (last + 1))[:, None], 0)


def solve(p, target, start, matrices, limit):
    """Weights over the `limit` most useful joints that bring each vertex closest to its target."""
    out = np.zeros_like(start)
    h = np.concatenate([p, np.ones((len(p), 1))], 1).astype(np.float32)
    for at in range(0, len(p), 2000):
        rows = np.arange(at, min(at + 2000, len(p)))
        joints = np.argsort(-start[rows], axis=1)[:, :limit]
        w0 = np.take_along_axis(start[rows], joints, 1)
        w0 = w0 / w0.sum(1, keepdims=True)
        a = np.stack([np.einsum("pvab,vb->vpa", matrices[:, joints[:, c]], h[rows]) for c in range(limit)], -1) - target[rows][..., None]
        g = np.einsum("vpac,vpad->vcd", a, a).astype(float) + np.eye(limit) * len(matrices) * TRUST_M**2
        b = w0 * len(matrices) * TRUST_M**2
        rho = np.trace(g, axis1=1, axis2=2)[:, None, None] / limit * 0.05
        # Alternates between the best fit that adds up to one and the nearest positive weights.
        inv = np.linalg.inv(g + rho * np.eye(limit))
        ones = inv.sum(2)
        z, u = w0.copy(), np.zeros_like(w0)
        for _ in range(200):
            x = np.einsum("vcd,vd->vc", inv, b + rho[:, :, 0] * (z - u))
            x += ones * ((1 - x.sum(1)) / ones.sum(1))[:, None]
            z = on_simplex(x + u)
            u += x - z
        dead = joints[z <= 1e-4], np.nonzero(z <= 1e-4)
        z[dead[1]] = 0
        out[rows[:, None], joints] = z / z.sum(1, keepdims=True)
    return out


def fit(p, tris, weights, matrices, times, presmooth, keep):
    """Better weights [vertex, joint] for a mesh, and how far off (m) the old and new ones are from the ideal.

    `keep` (0 to 1 per vertex) holds on to the given weights, for places that other meshes are attached to.
    """
    smoother = Smoother(len(p), tris)
    begin = smoother(weights, presmooth, keep >= 1)
    begin = begin * (1 - keep[:, None]) + weights * keep[:, None]
    ideal = np.concatenate([mushed(p, tris, begin, m, smoother, times) for m in np.array_split(matrices, max(1, len(matrices) // 20))], 1)
    # Joints of the surroundings may help too.
    first = solve(p, ideal, smoother(begin, 2), matrices, CANDIDATES)
    first = smoother(first, 1)
    best = smoother(solve(p, ideal, first, matrices, 4), 2)
    new = best * (1 - keep[:, None]) + weights * keep[:, None]
    top = np.argsort(-new, 1)[:, 4:]
    np.put_along_axis(new, top, 0, 1)
    new /= new.sum(1, keepdims=True)
    free = keep < 0.5
    off = [np.linalg.norm(bend(p, w, matrices) - ideal, axis=-1)[free] for w in (weights, new)]
    return new, ideal, off
