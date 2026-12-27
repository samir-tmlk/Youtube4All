"""Round mouths. The shapes that came with the face pushed the lower lip down but left its inner edge where it was: the
lip stretched into a pale flap, and an O looked like a U. Here each lip follows its inner edge in one piece.

    python lips.py IN.glb OUT.glb      then mouth.py, which hangs the inside of the mouth on the new edge

mouthPucker is a U: lips drawn together to a small bud and pushed out, shut at the sides, with a small `hole` (mm high) in
the middle. mouthFunnel is an O: a round, open ring.
"""

import sys

import numpy as np
from glb import Glb
from mouth import MM, Face, smooth_normals, smoothstep
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

#: Share of the width left at the lips' edge (`narrow`) and at their outer rim (`rim`), how far the corners and the middle
#: come forward, and how far the middle of the upper lip goes up and that of the lower lip down (mm). `flat`: how much lower
#: both lips get; `bud`: the same towards the corners, which rounds their outline.
#: The O is an ellipse together with a jaw dropped by `jaw`, whose own move is taken off here; `sink` is how far the corners
#: are then below the line where the lips meet, so that the upper lip covers most of the teeth.
SHAPES = {
    "mouthPucker": {
        "narrow": 0.36, "rim": 0.44, "corner": 7.0, "middle": 6.5, "plane": 0.95, "up": -0.9, "down": 0.9, "flat": 0.16, "bud": 0.30, "hole": 5.4
    },
    "mouthFunnel": {"narrow": 0.50, "rim": 0.76, "corner": 7.5, "middle": 6.0, "up": -0.3, "down": 14.6, "flat": 0.26, "bud": 0.50, "sink": 6.6, "jaw": 0.42},
}
#: Share of the lips' edge that opens for the hole.
HOLE_WIDTH = 0.66
#: 0.5 makes the hole an ellipse, more makes its ends pointed. `HOLE_UP`: how much of it the upper lip makes.
HOLE_ROUND = 0.55
HOLE_UP = 0.56
#: Up to the first distance from the lips' edge the skin goes with the lips, from the second on it moves as before (mm).
WITH, FREE = 13.0, 38.0


def from_edge(face):
    """For every point: the way over the skin to the lips' edge (m), and whether it belongs to the upper lip's side (0 to 1)."""
    _, first, place = np.unique(face.p.round(6), axis=0, return_index=True, return_inverse=True)
    place = place.reshape(-1)
    q, t = face.p[first], place[face.f]
    a, b = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).T
    away = np.linalg.norm(q[a] - q[b], axis=1) + 1e-9
    net = coo_matrix((np.r_[away, away], (np.r_[a, b], np.r_[b, a])), (len(q), len(q)))
    net = net.tocsr()
    pairs = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (len(q), len(q))).tocsr()
    net.data /= pairs.data  # every inner edge was counted twice
    # The edge is one ring; its two corners split it into the upper and the lower lip.
    ring = place[face.ring]
    i, j = sorted((int(q[ring, 0].argmin()), int(q[ring, 0].argmax())))
    halves = [ring[i : j + 1], np.r_[ring[j:], ring[: i + 1]]]
    drop = face.move["jawOpen"][first][:, 1]
    halves.sort(key=lambda h: drop[h].mean())  # the lower lip goes down with the jaw
    low, up = (dijkstra(net, indices=h, min_only=True, limit=0.09) for h in halves)
    low, up = np.minimum(low, 0.09), np.minimum(up, 0.09)
    return np.minimum(low, up)[place], smoothstep(-1, 1, (low - up) / (1.5 * MM))[place]


def smooth_over(s, at, value):
    """`value`, known at `at` along the lips' edge, as an even polynomial of the place `s` along the lips."""
    fit = np.linalg.lstsq(np.stack([np.ones_like(at), at**2, at**4, at**6], 1), value, rcond=None)[0]
    x = np.minimum(s, 1)
    return np.stack([np.ones_like(x), x**2, x**4, x**6], -1) @ fit


def rounded(face, away, upper, old, narrow, rim, corner, middle, up, down, flat, bud, sink=0.0, jaw=0.0, hole=0.0, plane=0.0):
    half = np.abs(face.p[face.ring, 0]).max()
    s = np.abs(face.p[:, 0]) / half
    arc = np.clip(1 - s**2, 0, 1) ** 0.6  # highest in the middle, nothing at the corners
    pull = np.where(s < 0.7, s, 0.7 + 0.45 * np.tanh((s - 0.7) / 0.45))  # evens out past the corners instead of stopping there
    lips = 1 - smoothstep(0.7, 1.3, s)  # not the skin beside the corners: it would be squeezed into a crease
    width = narrow + (rim - narrow) * smoothstep(0, 15 * MM, away) * lips
    if jaw:
        arc = np.sqrt(np.clip(1 - s**2, 0, 1))
        rim = face.ring[np.argsort(np.abs(face.p[face.ring, 0]))]
        lower = upper[rim] < 0.5
        drop = {k: smooth_over(s, np.abs(face.p[q, 0]) / half, face.move["jawOpen"][q, 1]) for k, q in (("low", rim[lower]), ("up", rim[~lower]))}
        rise = -sink * MM + (up + sink) * MM * arc - jaw * drop["up"]
        fall = -sink * MM - (down - sink) * MM * arc - jaw * drop["low"]
        lift = upper * rise + (1 - upper) * fall
    else:
        lift = (upper * up - (1 - upper) * down) * arc * MM
        near = 1 - smoothstep(9 * MM, 20 * MM, away)
        middle_only = np.clip(1 - (s / HOLE_WIDTH) ** 2, 0, 1) ** HOLE_ROUND * near
        lift = lift + (HOLE_UP * upper - (1 - HOLE_UP) * (1 - upper)) * hole * MM * middle_only
        # The upper lip hangs down in its middle: the hole would look like a heart, or a beak from above.
        rim = face.ring[np.argsort(np.abs(face.p[face.ring, 0]))]
        hangs = smooth_over(s, np.abs(face.p[rim, 0]) / half, face.p[rim, 1] - face.line[1])
        lift = lift - hangs * near * (1 - smoothstep(HOLE_WIDTH, HOLE_WIDTH + 0.3, s))
    # Lips that only get narrower keep the depth of a wide mouth and stick out like a beak: `plane` brings their sides level.
    ring = face.ring
    depth = smooth_over(s, np.abs(face.p[ring, 0]) / half, face.p[ring, 2].max() - face.p[ring, 2])
    below = face.line[1] - face.p[:, 1]
    d = np.stack([
        -(1 - width) * np.sign(face.p[:, 0]) * pull * half,
        lift + below * (1 - smoothstep(12 * MM, 26 * MM, np.abs(below))) * (flat + bud * np.minimum(s, 1) ** 2) * lips,
        (corner + (middle - corner) * arc) * MM + plane * depth,
    ], 1)
    w = 1 - smoothstep(WITH * MM, FREE * MM, away)[:, None]
    skin = np.maximum(smoothstep(7 * MM, 17 * MM, away), smoothstep(0.8, 1.1, s) * smoothstep(2 * MM, 12 * MM, away))
    return spread(face, w * d + (1 - w) * old, skin)


def spread(face, move, free, times=40):
    """Evens out how neighbouring points move, where `free` (0 to 1) lets them, so that the skin does not fold."""
    _, first, place = np.unique(face.p.round(6), axis=0, return_index=True, return_inverse=True)
    place = place.reshape(-1)
    t = place[face.f]
    a, b = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).T
    near = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (len(first), len(first))).tocsr()
    near.data[:] = 1
    count = np.asarray(near.sum(1))
    x, k = move[first], free[first][:, None]
    for _ in range(times):
        x = x + k * (near @ x / count - x)
    return x[place]


def rebuild(source, out):
    g = Glb(source)
    face = Face(g)
    away, upper = from_edge(face)
    mesh = next(m for m in g.j["meshes"] if m["name"] == "face")
    names = mesh["extras"]["targetNames"]
    base = smooth_normals(face.p, face.f)
    s = np.abs(face.p[:, 0]) / np.abs(face.p[face.ring, 0]).max()
    beside = smoothstep(0.35, 0.7, s) * (1 - smoothstep(1.1, 1.5, s)) * (1 - upper) * (1 - smoothstep(12 * MM, 22 * MM, away))
    for name, how in SHAPES.items():
        new = rounded(face, away, upper, face.move[name], **how)
        rows = np.linalg.norm(new, axis=1) > 2e-5
        turn = smooth_normals(face.p + new, face.f) - base
        # The small bulge the lower lip makes beside its corners caught the light like a drop of water.
        turn = spread(face, turn * (1 - 0.7 * beside[:, None]), beside, 15)
        target = mesh["primitives"][0]["targets"][names.index(name)]
        turn = np.clip(np.round(turn * 127), -127, 127) * rows[:, None]
        target["POSITION"] = g.add_sparse(new, "VEC3", 5126, rows, minmax=True)
        target["NORMAL"] = g.add_sparse(turn, "VEC3", 5120, turn.any(1), normalized=True)
        print(name, "moves", rows.sum(), "points, at most", (np.linalg.norm(new, axis=1).max() / MM).round(1), "mm")
    g.prune()
    g.save(out)


if __name__ == "__main__":
    rebuild(*sys.argv[1:3])
