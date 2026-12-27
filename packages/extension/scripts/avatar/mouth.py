"""Rebuilds the inside of the mouth of a realistic avatar: teeth, gums, palate, cavity and tongue.

    uv run --no-project --python 3.12 --with numpy --with scipy --with pillow python scripts/avatar/mouth.py IN.glb OUT.glb

Works on the finished file, so it needs no Blender and runs after `assemble.py`. IN may already have been through this
script: the result is the same. Only the meshes `teeth` and `tongue`, their materials and their small texture are
replaced. The face, its shapes, the skeleton and everything else keep their bytes.

How it looks real without any extra lamp or draw call: how much light gets past the lips to every point is computed
here, for many mouth shapes, and stored as vertex colours that change with the shapes (glTF morph targets of COLOR_0).
Teeth behind lips that barely part are in shade and come into the light as the mouth opens.
"""

import io
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from glb import Glb

FLOAT, U8, I8, U16 = 5126, 5121, 5120, 5123
VERTICES, INDICES = 34962, 34963
MM = 0.001
#: Smaller moves than this (m) are rounding.
STILL_M = 2e-7

# --- shape (mm) ----------------------------------------------------------------------------------

#: Width and height of the teeth from the middle outwards, and how far their edge stands back from the first one.
UPPER = ((8.5, 10.9, 0.0), (6.7, 9.6, 0.75), (7.5, 10.5, 0.2), (6.9, 8.8, 1.0), (6.7, 8.0, 1.35), (9.8, 7.2, 1.7))
LOWER = ((5.3, 8.6, 0.0), (5.9, 8.8, 0.0), (6.8, 10.0, -0.35), (7.0, 8.6, 0.35), (7.1, 7.9, 0.6), (10.4, 7.0, 0.7))
#: Biting edges of the two middle teeth below the line where the lips meet, and their front behind it.
UPPER_AT, LOWER_AT = (4.9, 5.2), (1.9, 8.6)
#: Half width and length of the dental arches.
UPPER_ARCH, LOWER_ARCH = (27.0, 37.0), (24.4, 35.0)
#: The jaw shape swings the chin far down. Lower teeth and tongue take this share of it, or the lip would hide them.
JAW_SHARE = 0.86

# --- colour (linear) -----------------------------------------------------------------------------

ENAMEL, ROOT, EDGE = np.array([0.79, 0.705, 0.570]), np.array([0.74, 0.595, 0.415]), np.array([0.70, 0.645, 0.550])
GUM, GUM_DEEP = np.array([0.50, 0.190, 0.165]), np.array([0.40, 0.110, 0.095])
#: Dark enough that an open mouth can still be read when she is 250 pixels high.
CHEEK, THROAT = np.array([0.30, 0.080, 0.068]), np.array([0.085, 0.021, 0.018])
TONGUE, TONGUE_SIDE = np.array([0.42, 0.165, 0.148]), np.array([0.36, 0.115, 0.102])
#: What light turns into when it bounces between the walls of the mouth.
BOUNCE = np.array([0.58, 0.27, 0.22])
#: Light that comes through cheeks and lips.
THROUGH = np.array([0.016, 0.0040, 0.0034])

rng = None  # set by rebuild()


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def grid(rows, cols, closed=False):
    """Triangles of a grid of points, stored row by row."""
    r, c = np.mgrid[0 : rows - 1, 0 : cols if closed else cols - 1]
    a, b = (r * cols + c).ravel(), (r * cols + (c + 1) % cols).ravel()
    return np.concatenate([np.stack([a, b, a + cols], 1), np.stack([b, b + cols, a + cols], 1)])


def facing(p, f, outward):
    """Turns faces so that their normals go along `outward` (one direction per vertex)."""
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    away = (n * outward[f].mean(1)).sum(1) < 0
    f = f.copy()
    f[away] = f[away][:, ::-1]
    return f


def smooth_normals(p, tris):
    """Unit normals averaged over all faces around a point; points in one place count as one."""
    _, weld = np.unique(p.round(6), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    n = np.zeros((weld.max() + 1, 3))
    face = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    for k in range(3):
        np.add.at(n, weld[tris[:, k]], face)
    return unit(n[weld])


def rigid(p, d):
    """The turn and shift that come closest to moving points `p` by `d`."""
    a, b = p.mean(0), (p + d).mean(0)
    u, _, vt = np.linalg.svd((p - a).T @ (p + d - b))
    r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    return lambda x: (x - a) @ r.T + b - x


class Part:
    """Vertices and faces of a mesh, put together from pieces. `shine` is (roughness, share of the surrounding light)."""

    def __init__(self, names):
        self.names = names
        self.p, self.f, self.n, self.c, self.shine, self.lit_as = [], [], [], [], [], []
        self.moves = {n: [] for n in names}
        self.count = 0
        self.even = []  # groups of vertices that share their light
        self.bends = False

    def add(self, p, f, colour, shine, moves=None, normals=None, lit_as=None):
        """`lit_as`: for every vertex the one of this piece whose light it takes; its own by default."""
        n = len(p)
        self.lit_as.append((np.arange(n) if lit_as is None else lit_as) + self.count)
        self.p.append(p), self.f.append(np.asarray(f) + self.count)
        self.n.append(smooth_normals(p, f) if normals is None else normals)
        self.c.append(np.broadcast_to(np.asarray(colour, float), (n, 3)))
        self.shine.append(np.broadcast_to(np.asarray(shine, float), (n, 2)))
        for name in self.names:
            self.moves[name].append((moves or {}).get(name, np.zeros((n, 3))))
        self.count += n

    def join(self):
        for k in ("p", "f", "n", "c", "shine", "lit_as"):
            setattr(self, k, np.concatenate(getattr(self, k)))
        self.moves = {n: np.concatenate(m) for n, m in self.moves.items()}
        return self


# --- the face around it --------------------------------------------------------------------------


class Face:
    """What has to be known of the face: its points, shapes, and the open edge between the lips."""

    def __init__(self, g):
        mesh = next(m for m in g.j["meshes"] if m["name"] == "face")
        prim = mesh["primitives"][0]
        self.p = g.get(prim["attributes"]["POSITION"])
        self.uv = g.get(prim["attributes"]["TEXCOORD_0"])
        self.f = g.raw(prim["indices"]).reshape(-1, 3).astype(int)
        self.move = {n: g.get(t["POSITION"]) for n, t in zip(mesh["extras"]["targetNames"], prim["targets"])}
        self.ring = self._lips()
        r = self.p[self.ring]
        self.line = np.array([0, np.median(r[:, 1]), r[:, 2].max()])
        chin = (np.abs(self.p[:, 0]) < 0.022) & (self.p[:, 2] > self.line[2] - 0.032)
        chin &= (self.p[:, 1] < self.line[1] - 0.018) & (self.p[:, 1] > self.line[1] - 0.043)
        full = {n: rigid(self.p[chin], self.move[n][chin]) for n in ("jawOpen", "jawForward", "jawLeft", "jawRight")}
        self.jaw = {**full, "jawOpen": lambda x: JAW_SHARE * full["jawOpen"](x)}
        self.jaw["tongueOut"] = lambda x: 0.28 * self.jaw["jawOpen"](x)

    def _lips(self):
        """The edge ring of the face that is closest to the middle of the mouth, in order, starting anywhere."""
        _, first, place = np.unique(self.p.round(6), axis=0, return_index=True, return_inverse=True)
        t = place.reshape(-1)[self.f]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        key, uses = np.unique(e, axis=0, return_counts=True)
        link = {}
        for a, b in key[uses == 1].tolist():
            link.setdefault(a, []).append(b), link.setdefault(b, []).append(a)
        rings, seen = [], set()
        for start in link:
            at, ring = start, []
            while at is not None:
                seen.add(at), ring.append(at)
                at = next((x for x in link[at] if x not in seen), None)
            if len(ring) > 20:
                rings.append(first[ring])
        front = [r for r in rings if self.p[r, 2].min() > 0.09]
        if len(front) != 1:
            raise SystemExit("the face has no single opening between the lips")
        return front[0]


def skin_colour(g, uv):
    """Linear colour of the skin texture at some places."""
    m = next(m for m in g.j["materials"] if m["name"] == "skin")
    image = g.j["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
    img = np.asarray(Image.open(io.BytesIO(g.views[g.j["images"][image]["bufferView"]])).convert("RGB")) / 255
    h, w = img.shape[:2]
    return img[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)] ** 2.2


# --- teeth ---------------------------------------------------------------------------------------


class Arch:
    """A dental arch seen from above, by running length from the middle; negative lengths are her right side."""

    def __init__(self, half_width, depth, front):
        t = np.linspace(0, 1, 500)
        x = half_width * MM * np.sin(t * np.pi / 2) ** 0.92
        z = front - depth * MM * (1 - np.cos(t * np.pi / 2)) ** 1.05
        run = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
        self.run = np.concatenate([-run[:0:-1], run])
        self.x, self.z = np.concatenate([-x[:0:-1], x]), np.concatenate([z[:0:-1], z])
        k = np.ones(61) / 61  # the middle of the curve is a little pointed
        tx, tz = np.gradient(self.x, self.run), np.gradient(self.z, self.run)
        tx, tz = (np.convolve(np.pad(v, 30, "edge"), k, "valid") for v in (tx, tz))
        self.tx, self.tz = tx / np.hypot(tx, tz), tz / np.hypot(tx, tz)

    def at(self, a):
        """Points on the arch, directions along it and out of the mouth."""
        x, z, tx, tz = (np.interp(a, self.run, v) for v in (self.x, self.z, self.tx, self.tz))
        zero = np.zeros_like(x)
        return np.stack([x, zero, z], -1), np.stack([tx, zero, tz], -1), np.stack([-tz, zero, tx], -1)


def crown(k, up, w, h, side, cols, levels):
    """One tooth at the origin: x to her left, y from the biting edge towards the root, z out of the mouth (mm)."""
    v = np.asarray(levels)[:, None]
    th = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    th = th - 0.28 * np.sin(2 * th)  # more points where the front turns into the sides
    c, s = np.cos(th)[None], np.sin(th)[None]  # s: towards the front
    front = s > -1e-9
    square = 2 / (2.7 if k < 2 else 2.2)
    across, out = np.sign(c) * np.abs(c) ** square, np.sign(s) * np.abs(s) ** (square if k < 4 else 0.85)
    # Widest where it touches its neighbours, narrower at the neck, with rounded corners at the biting edge.
    neck = (0.17, 0.20, 0.23, 0.20, 0.17, 0.12)[k] if up > 0 else (0.24, 0.22, 0.24, 0.20, 0.16, 0.12)[k]
    outer = c * side > 0  # the side away from the middle has the rounder corner
    corner = np.where(outer, (0.26, 0.34, 0.40, 0.26, 0.22, 0.16)[k], (0.13, 0.22, 0.32, 0.24, 0.20, 0.16)[k])
    if up < 0 and k < 2:
        corner = corner * 0.55
    half = w / 2 * 1.012 * (1 - neck * np.clip((v - 0.30) / 0.70, 0, 1.2) ** 1.5 - corner * np.clip(1 - v / 0.30, 0, 1) ** 2.0)
    # From the side: fullest in the middle third, a thin biting edge in front, a chewing surface further back.
    face = -0.95 * np.clip((0.45 - v) / 0.45, 0, 1) ** 1.9 - 0.75 * np.clip((v - 0.45) / 0.55, 0, 1.2) ** 1.7
    if up < 0:
        face = face * 0.8
    deep = np.array([6.4, 5.8, 7.2, 8.2, 8.8, 10.2])[k] if up > 0 else np.array([5.6, 5.8, 7.0, 7.4, 8.0, 10.0])[k]
    if k < 3:
        thick = 1.1 + (deep - 1.1) * np.clip(v, 0, 1) ** (0.85 if k < 2 else 0.7)
    else:
        thick = deep * (0.72 + 0.28 * np.clip(v / 0.25, 0, 1) ** 0.6)
    turn = np.minimum(thick * 0.55, 2.7 if k < 3 else 3.6)  # how far back the sides begin
    z = np.where(front, face - turn + turn * out, face - turn + (thick - turn) * out)
    y = np.broadcast_to(v * h, z.shape).copy()
    x = across * half
    u = np.abs(x) / (w / 2)
    point = (0.035, 0.06, 0.17, 0.13, 0.10, 0.05)[k] if up > 0 else (0.0, 0.0, 0.13, 0.12, 0.08, 0.05)[k]
    y += h * point * u**1.5 * (1 - np.clip(v, 0, 1)) ** 2
    if k >= 3:  # the groove between the cusps
        y += 0.9 * np.exp(-(((z - (face - thick / 2)) / (0.30 * thick)) ** 2)) * np.clip(1 - v / 0.2, 0, 1)
    p = np.stack([x, y, z], -1)
    # Closes the biting edge.
    lid = p[-1].copy()
    mid = lid.mean(0)
    lid[:, 2] = mid[2] + (lid[:, 2] - mid[2]) * 0.05
    lid[:, 0] *= 0.93
    lid[:, 1] += 0.02 if k < 3 else 0.8
    return np.concatenate([p, lid[None]]), np.concatenate([np.broadcast_to(v, z.shape), np.zeros((1, cols))]), front


def teeth(part, arch, up, edge_y, moves):
    """One row of teeth. Returns what the gum has to know: where every tooth stands and how high its neck is."""
    rows = UPPER if up > 0 else LOWER
    stand, at = [], 0.0
    for k, (w, h, back) in enumerate(rows):
        for side in (-1, 1):
            size, lean, twist = 1 + rng.normal(0, 0.012), rng.normal(0, 0.012), rng.normal(0, 0.022)
            cols, levels = (14, (1.12, 0.80, 0.54, 0.32, 0.17, 0.08, 0.02)) if k < 4 else (12, (1.12, 0.6, 0.25, 0.0))
            q, v, front = crown(k, up, w, h * size, side, cols, levels)
            x = q[..., 0] * np.cos(twist) - q[..., 2] * np.sin(twist) + lean * (q[..., 1] - h / 2)
            z = q[..., 0] * np.sin(twist) + q[..., 2] * np.cos(twist)
            if k < 3:  # front teeth lean out at the biting edge above, and in below
                z = z - (0.055 * q[..., 1] if up > 0 else 0.10 * (h - q[..., 1]))
            centre, along, out = arch.at(side * (at + w / 2) * MM)
            y = edge_y / MM + up * (q[..., 1] + back + rng.normal(0, 0.07))
            p = (centre + (x[..., None] * along + z[..., None] * out) * MM).reshape(-1, 3)
            p[:, 1] = y.reshape(-1) * MM
            f = grid(*x.shape, True)
            f = facing(p, f, p - p.reshape(*x.shape, 3)[1:3].mean((0, 1)))
            n = smooth_normals(p, f)
            # Enamel lets light through: its shade is softer than its shape.
            n = unit(n + 0.22 * out * np.broadcast_to(front, x.shape).reshape(-1, 1))
            tone = mix(ENAMEL, ROOT, 0.75 * smoothstep(0.45, 1.05, v))
            tone = mix(tone, EDGE, 0.75 * smoothstep(0.16, 0.0, v) * (k < 3))
            tone = tone * (1 + rng.normal(0, 0.012)) * ((1.0, 0.985, 0.92, 0.93, 0.90, 0.86)[k]) * np.array([1, 1 - 0.02 * (k == 2), 1 - 0.06 * (k == 2)])
            lit_as = np.arange(len(p))  # the neck under the gum is as bright as the tooth next to it
            lit_as[:cols] += cols
            part.add(p, f, tone.reshape(-1, 3), (0.22, (1.0, 0.95, 0.85, 0.7, 0.55, 0.4)[k]), {n_: m(p) for n_, m in moves.items()}, n, lit_as)
        stand.append((at, w, h, back))
        at += w
    return stand


def gums(part, arch, up, edge_y, stand, moves):
    """Gum that closes around the necks of the teeth, with a point between every two, and its side towards the tongue."""
    side_a = np.concatenate([a + w * (0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, 8, endpoint=False))) for a, w, _, _ in stand] + [[stand[-1][0] + stand[-1][1]]])
    a = np.concatenate([-side_a[:0:-1], side_a])
    starts = np.array([s[0] for s in stand])
    k = np.clip(np.searchsorted(starts, np.abs(a) + 1e-9, side="right") - 1, 0, len(stand) - 1)
    w, h, back = (np.array([s[i] for s in stand])[k] for i in (1, 2, 3))
    gap = np.abs(2 * (np.abs(a) - starts[k]) / w - 1)  # 0 in the middle of a tooth, 1 between two
    mids = np.array([s[0] + s[1] / 2 for s in stand])
    h, back = np.interp(np.abs(a), mids, [s[2] for s in stand]), np.interp(np.abs(a), mids, [s[3] for s in stand])
    margin = back + h * (0.98 - 0.36 * gap**3.0)
    centre, _, out = arch.at(a * MM)
    lean = -0.055 * h if up > 0 else 0.0  # upper front teeth lean out, so their necks stand further back
    ridge = 1 - gap**2  # roots show as soft ridges
    outward = np.repeat(out[None], 6, 0).reshape(-1, 3)
    lift = np.stack([margin - 0.5, margin + 0.15, margin + 1.1, margin + 3.0, margin + 6.5, margin + 11.0 - 0.36 * h * gap**3])
    stick = np.stack([-1.9 - 1.2 * gap**2, -0.25 - 1.15 * gap**2.2, 0.10 - 0.75 * gap**2, 0.15 + 0.35 * ridge, 0.0 * a, -2.0 + 0 * a]) + lean
    if up < 0:
        lift[4:] = np.stack([margin + 5.0, margin + 8.0])
        stick = stick - np.array([0, 0, 0, 0.3, 1.2, 2.8])[:, None]
    p = centre + out * (stick * MM)[..., None]
    p[..., 1] = edge_y + up * lift * MM
    p = p.reshape(-1, 3)
    rim = np.arange(len(p))  # the thin edge around the teeth is as bright as the gum next to it
    rim[: 2 * len(a)] = 2 * len(a) + np.tile(np.arange(len(a)), 2)
    tone = mix(GUM * 1.06, GUM_DEEP, np.repeat(np.array([0.0, 0.0, 0.1, 0.35, 0.8, 1.0]), len(a)))
    f = facing(p, grid(6, len(a)), outward)
    n = unit(smooth_normals(p, f) + 0.8 * outward)  # the edge around the teeth must not turn away from the light
    part.add(p, f, tone, (0.34, 0.6), {n_: m(p) for n_, m in moves.items()}, n, rim)

    # Behind the teeth: the palate above, the floor of the mouth below.
    b = np.linspace(a[0], a[-1], 35)
    centre, _, out = arch.at(b * MM)
    deep = np.interp(np.abs(b), mids, (5.6, 5.6, 6.6, 7.8, 8.4, 9.6))
    neck = np.interp(np.abs(b), mids, [s[2] + s[3] for s in stand])
    start = centre - out * (deep * MM)[:, None]
    q = np.array([0.0, 0.14, 0.34, 0.62, 1.0] if up > 0 else [0.0, 0.5, 1.0])[:, None]
    if up > 0:
        middle = np.stack([0 * b, 0 * b, np.minimum(start[:, 2] - 0.004, centre[:, 2].max() - 0.020)], 1)
        p = start + (middle - start) * q[..., None]
        p[..., 1] = edge_y + (neck - 2.0 + 12.0 * np.sin(q * np.pi / 2) ** 0.8) * MM
    else:
        p = start - out * (np.array([0, 0.6, 2.4])[:, None] * MM)[..., None]
        p[..., 1] = edge_y - (neck - 2.2 + 9.0 * q) * MM
    p = p.reshape(-1, 3)
    inner = np.array([0, edge_y - up * 0.004, centre[:, 2].min() + 0.012]) - p
    tone = mix(GUM, GUM_DEEP, np.repeat(np.linspace(0, 1, len(q)), len(b)))
    f = facing(p, grid(len(q), len(b)), inner)
    n = unit(0.35 * smooth_normals(p, f) + unit(np.array([0, -0.8 * up, 1.0])))  # no creases where the grid comes together
    part.add(p, f, tone, (0.45, 0.35), {n_: m(p) for n_, m in moves.items()}, n)


# --- cavity and tongue ---------------------------------------------------------------------------


def cavity(part, face, skin):
    """Starts exactly on the inner edge of the lips, moves with it and widens behind it."""
    p, ring = face.p, face.ring
    open_y = face.move["jawOpen"][ring, 1]
    lower = open_y < 0.5 * open_y.min()
    c = p[ring].mean(0)
    # It opens up right behind the corners of the mouth, or it would cut through the side teeth.
    out = np.where(lower, -1.0, 1.0) * smoothstep(0.0, 0.0045, np.abs(p[ring, 0]).max() - np.abs(p[ring, 0]))
    steps = ((0.0, 0.0, 1.0), (0.0022, 0.0012, 1.0), (0.0050, 0.011, 1.02), (0.020, 0.0185, 0.98), (0.042, 0.0185, 0.80), (0.055, 0.009, 0.48), (0.058, 0.0, 0.05))
    rows, moved, tone = [], {n: [] for n in part.names}, []
    for deep, high, wide in steps:
        q = p[ring].copy()
        q[:, 0] = c[0] + (q[:, 0] - c[0]) * wide
        q[:, 1] += out * high
        q[:, 2] = np.minimum(q[:, 2], face.line[2] + 0.0016) - deep if deep else q[:, 2]
        rows.append(q)
        loose, back = smoothstep(0.022, 0.002, deep), smoothstep(0.058, 0.046, deep)  # the floor goes down with the jaw
        for n in part.names:
            held = np.where(lower[:, None], face.jaw[n](q), 0) if n in face.jaw else 0
            moved[n].append(face.move[n][ring] * loose + held * (1 - loose) * back)
        wall = mix(CHEEK, THROAT, np.full(len(ring), smoothstep(0.006, 0.046, deep)))
        tone.append(mix(skin, wall, np.full(len(ring), smoothstep(0.0, 0.004, deep))))
    q = np.concatenate(rows)
    shine = np.repeat([(0.6, 0.25), (0.6, 0.15), (0.8, 0.1), (1, 0.1), (1, 0.1), (1, 0.1), (1, 0.1)], len(ring), 0)
    inward = np.array([0, c[1], face.line[2] - 0.042]) - q
    f = facing(q, grid(len(steps), len(ring), True), inward)
    n = len(ring)
    part.even += [part.count + np.arange(k * n, (k + 1) * n) for k in range(3, len(steps))]  # no rays on the back wall
    part.add(q, f, np.concatenate(tone), shine, {n: np.concatenate(m) for n, m in moved.items()})


def tongue(part, face):
    """Lies behind the lower teeth with its tip against them; `tongueOut` brings it over the lower lip."""
    cols = 24
    t = np.concatenate([np.linspace(0, 0.74, 13), 0.74 + 0.26 * np.sin(np.linspace(0, np.pi / 2, 11)[1:])])[:, None]
    rows = len(t)
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)[None]
    ca, sa = np.cos(a), np.sin(a)
    tip = np.maximum(np.sqrt(np.clip(1 - np.clip((t - 0.74) / 0.26, 0, 1) ** 2, 0, 1)), 0.02)
    flat = np.sign(sa) * np.abs(sa) ** 0.8
    groove = np.exp(-((ca / 0.20) ** 2)) * (sa > 0) * np.sin(np.pi * np.clip(t * 1.06, 0, 1))
    y0, z0 = face.line[1:] / MM

    def shape(cy, cz, w, thick, dip, curl):
        y = cy + flat * thick + (curl * ca**2 - dip * groove) * tip
        return np.stack([ca * w, y, np.broadcast_to(cz, y.shape)], -1).reshape(-1, 3) * MM

    dome = np.sin(np.pi * np.clip(0.12 + 0.80 * t, 0, 1))
    rest = shape(y0 - 13.5 + 5.6 * dome, z0 - 60 + 45.6 * t, (15.6 + 1.9 * np.sin(np.pi * t)) * tip, (6.6 - 3.0 * t) * tip, 0.8, 0.1)
    long = z0 - 60 + 45.6 * t + 42 * t**1.3
    drop = y0 - 13.0 + 6.0 * smoothstep(0.25, 0.60, t) - 21 * smoothstep(0.62, 1.06, t) ** 1.35
    outside = shape(drop, long, (15.6 + 1.2 * np.sin(np.pi * t)) * tip * (1 - 0.13 * smoothstep(0.35, 0.65, t)), (5.8 - 2.7 * t) * tip, 1.3, 1.0 * smoothstep(0.4, 0.7, t))
    f = facing(rest, grid(rows, cols, True), rest - np.repeat(rest.reshape(rows, cols, 3).mean(1), cols, 0))
    top = np.clip(sa, 0, 1) ** 0.6 * np.ones_like(t)
    tone = mix(TONGUE_SIDE, TONGUE, top)
    coat = top * np.clip(1 - 1.0 * np.abs(ca), 0, 1) * smoothstep(1.0, 0.55, t)  # paler in the middle
    tone = mix(tone, np.array([0.43, 0.220, 0.200]), 0.55 * coat) * (1 - 0.16 * groove)[..., None]
    moves = {n: face.jaw[n](rest) for n in part.names if n in face.jaw}
    moves["tongueOut"] = outside - rest
    part.add(rest, f, tone.reshape(-1, 3), (0.36, 0.75), moves)


# --- light ---------------------------------------------------------------------------------------

#: Shapes that let light into the mouth: vertex colours follow these.
OPENERS = ("jawOpen", "mouthFunnel", "mouthSmileLeft", "mouthSmileRight", "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthStretchLeft", "mouthStretchRight", "tongueOut")
DIRECTIONS, PIXEL = 48, 0.0008
#: Teeth and wet skin scatter light sideways: shade in the mouth is softer than its geometry says.
SCATTER = 0.5


def both(name, w):
    return {f"{name}Left": w, f"{name}Right": w}


def mouths():
    """Mouth shapes that signs use, as weights. The light is fitted to all of them."""
    out = [{}]
    for jaw in (0.05, 0.12, 0.22, 0.35, 0.5, 0.75, 1.0):
        out += [{"jawOpen": jaw}, {"jawOpen": jaw, **both("mouthLowerDown", 0.6)}]
    for jaw in (0.0, 0.15, 0.35, 0.6):
        out += [
            {"jawOpen": jaw, **both("mouthSmile", 0.8)},
            {"jawOpen": jaw, **both("mouthSmile", 0.6), **both("mouthUpperUp", 0.5), **both("mouthLowerDown", 0.5)},
            {"jawOpen": jaw, **both("mouthUpperUp", 0.7)},
            {"jawOpen": jaw, **both("mouthUpperUp", 0.3), **both("mouthLowerDown", 0.8)},
            {"jawOpen": jaw, **both("mouthLowerDown", 0.4)},
            {"jawOpen": jaw, "mouthFunnel": 0.8},
            {"jawOpen": jaw * 0.6, "mouthPucker": 0.75, "mouthFunnel": 0.2},
            {"jawOpen": jaw, **both("mouthStretch", 0.8), **both("mouthLowerDown", 0.5)},
            {"jawOpen": jaw, "tongueOut": 1.0},
        ]
    for side in ("Left", "Right"):
        out += [{"jawOpen": 0.2, f"{n}{side}": 0.9} for n in ("mouthSmile", "mouthUpperUp", "mouthLowerDown")]
    return out


def sample(p, f, step):
    """Points spread over triangles no further apart than `step`."""
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    longest = np.maximum(np.linalg.norm(b - a, axis=1), np.maximum(np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1)))
    count = np.clip(np.ceil(longest / step).astype(int), 1, 40)
    out = []
    for n in np.unique(count):
        i, j = (m.ravel() for m in np.mgrid[0 : n + 1, 0 : n + 1])
        i, j = i[i + j <= n] / n, j[i + j <= n] / n
        k = count == n
        out.append((a[k, None] + (b - a)[k, None] * i[:, None] + (c - a)[k, None] * j[:, None]).reshape(-1, 3))
    return np.concatenate(out)


def sky():
    """Directions that light comes from, all in front of her, and how strong it is: most of it from above."""
    k = np.arange(DIRECTIONS * 2) + 0.5
    z, phi = 1 - k / DIRECTIONS, np.pi * (1 + 5**0.5) * k
    d = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1)
    power = 0.4 + 1.2 * np.clip(d @ unit(np.array([0, 0.45, 1.0])), 0, 1) ** 3
    return d, power


def light_reaching(p, n, solid):
    """Share of the light (0 to 1) that gets to points `p` past the surfaces `solid`, sampled as points."""
    d, power = sky()
    full = np.clip(n @ d.T, 0, None) @ power
    got = np.zeros(len(p))
    start = p + n * 0.0007
    low = np.minimum(solid.min(0), p.min(0)) - 0.002
    for way, strength in zip(d, power):
        if way[2] < 0.05:  # her head is there
            continue
        facing_it = n @ way
        x = unit(np.cross(way, [0.0, 1.0, 0.0]))
        y = np.cross(way, x)
        frame = np.stack([x, y], 1)
        base = (low @ frame) - 0.2
        cells = ((solid @ frame - base) / PIXEL).astype(int)
        width = cells[:, 1].max() + 2
        height = np.full((cells[:, 0].max() + 2) * width, -np.inf)
        np.maximum.at(height, cells[:, 0] * width + cells[:, 1], solid @ way)
        mine = ((start @ frame - base) / PIXEL).astype(int)
        key = np.clip(mine[:, 0] * width + mine[:, 1], 0, len(height) - 1)
        seen = height[key] < start @ way + 0.0009
        got += strength * seen * np.clip(facing_it, 0, None)
    return got / np.maximum(full, 1e-9)


def light(face, parts):
    """Colours of all parts for the closed mouth, and what each opening shape adds to them."""
    p, line = face.p, face.line
    near = (np.abs(p[:, 0]) < 0.05) & (np.abs(p[:, 1] - line[1]) < 0.05) & (p[:, 2] > line[2] - 0.055)
    lips = face.f[near[face.f].all(1)]
    shapes = mouths()

    def lit(w):
        placed = [part.p + sum((s * part.moves[n] for n, s in w.items() if n in part.moves), 0) for part in parts]
        solid = [sample(p + sum((s * face.move[n] for n, s in w.items()), 0), lips, PIXEL * 0.9)]
        solid += [sample(q, part.f, PIXEL * 0.9) for q, part in zip(placed, parts)]
        solid = np.concatenate(solid)
        got = []
        for q, part in zip(placed, parts):
            got.append(light_reaching(q, turned(part, q), solid))
        return np.concatenate([soften(v[part.lit_as], part) for v, part in zip(got, parts)])

    with ThreadPoolExecutor(4) as pool:
        got = np.array(list(pool.map(lit, shapes))) ** SCATTER
    weights = np.array([[w.get(n, 0) for n in OPENERS] for w in shapes])
    colour = np.concatenate([part.c for part in parts])
    # Light bounces around in the mouth and turns red there: dark corners are dark red and not black.
    bounced = got[..., None] / (1 - BOUNCE * (1 - got[..., None]))
    target = (colour * bounced + THROUGH * (1 - got[..., None])).reshape(len(shapes), -1)
    x = fit(np.concatenate([np.ones((len(shapes), 1)), weights], 1), target)
    x = x.reshape(len(OPENERS) + 1, -1, 3)
    ends = np.cumsum([0] + [len(part.p) for part in parts])
    open_to = np.clip(np.quantile(got, 0.75, axis=0) / 0.75, 0, 1) ** 2
    open_to[-len(parts[-1].p) :] = np.clip(got[:, -len(parts[-1].p) :].max(0), 0, 1) ** 1.5  # the tongue comes out
    for part, a, b in zip(parts, ends[:-1], ends[1:]):
        part.shine[:, 1] *= open_to[a:b]  # nothing to reflect where no light gets
        part.c = x[0, a:b]
        part.glow = {n: x[i + 1, a:b] for i, n in enumerate(OPENERS) if n in part.names}


def soften(v, part, times=2):
    """Takes the grain out of one value per vertex by mixing it with its neighbours."""
    _, first, place = np.unique(part.p.round(6), axis=0, return_index=True, return_inverse=True)
    place = place.reshape(-1)
    t, v = place[part.f], v[first]
    ends = np.concatenate([t[:, [0, 1, 2]].ravel(), t[:, [1, 2, 0]].ravel()]), np.concatenate([t[:, [1, 2, 0]].ravel(), t[:, [0, 1, 2]].ravel()])
    count = np.maximum(np.bincount(ends[0], minlength=len(v)), 1)
    for _ in range(times):
        v = 0.5 * v + 0.5 * np.bincount(ends[0], v[ends[1]], len(v)) / count
    v = v[place]
    for group in part.even:
        v[group] = v[group].mean()
    return v


def turned(part, moved):
    """Normals of a moved part. Only the tongue bends so much that they have to be computed again."""
    return smooth_normals(moved, part.f) if part.bends else part.n


def fit(a, y, steps=400, ridge=0.02):
    """Least squares with no negative numbers: shapes can only add light."""
    h = a.T @ a + ridge * np.eye(a.shape[1])
    b = a.T @ y
    x = np.clip(np.linalg.solve(h, b), 0, None)
    rate = 1 / np.linalg.eigvalsh(h).max()
    for _ in range(steps):
        x = np.clip(x - rate * (h @ x - b), 0, None)
    return x


# --- into the file -------------------------------------------------------------------------------


def shine_texture():
    """Roughness from left to right, occlusion and shine from top to bottom: every vertex picks its own place on it.

    Occlusion stays mild, because the vertex colours already hold the shade; it is there for the reflections."""
    r, o = np.meshgrid(np.arange(32) / 31, np.arange(32) / 31)
    img = Image.fromarray(np.round(np.stack([0.45 + 0.55 * o, r, 0 * r, o**1.5], -1) * 255).astype(np.uint8))
    out = io.BytesIO()
    img.save(out, "PNG", optimize=True)
    return out.getvalue()


def replace_mesh(g, name, part):
    mesh = next(m for m in g.j["meshes"] if m["name"] == name)
    prim = mesh["primitives"][0]
    head = g.raw(prim["attributes"]["JOINTS_0"])[0], g.raw(prim["attributes"]["WEIGHTS_0"])[0]
    count = len(part.p)
    if count > 65535:
        raise SystemExit(f"{name}: {count} vertices do not fit 16-bit indices")
    uv = 0.5 / 32 + part.shine * 31 / 32
    prim["attributes"] = {
        "POSITION": g.add(part.p, "VEC3", FLOAT, target=VERTICES, minmax=True),
        "NORMAL": g.add(np.round(part.n * 127), "VEC3", I8, True, VERTICES),
        "TEXCOORD_0": g.add(np.round(uv * 65535), "VEC2", U16, True, VERTICES),
        "JOINTS_0": g.add(np.tile(head[0], (count, 1)), "VEC4", U8, target=VERTICES),
        "WEIGHTS_0": g.add(np.tile(head[1], (count, 1)), "VEC4", U8, True, VERTICES),
        "COLOR_0": g.add(rgba(part.c, 1), "VEC4", U16, True, VERTICES),
    }
    prim["indices"] = g.add(part.f.reshape(-1), "SCALAR", U16, target=INDICES)
    prim["targets"] = []
    for n in part.names:
        move = part.moves[n]
        moving = np.abs(move).max(1) > STILL_M
        turn = np.round((smooth_normals(part.p + move, part.f) - smooth_normals(part.p, part.f)) * 127) if moving.any() else np.zeros_like(move)
        turn = np.clip(turn, -127, 127) * moving[:, None]
        glow = rgba(part.glow.get(n, np.zeros_like(move)), 0)
        prim["targets"].append({
            "POSITION": g.add_sparse(move, "VEC3", FLOAT, moving, minmax=True),
            "NORMAL": g.add_sparse(turn, "VEC3", I8, turn.any(1), normalized=True),
            "COLOR_0": g.add_sparse(glow, "VEC4", U16, glow.any(1), normalized=True),
        })
    mesh["extras"] = {"targetNames": list(part.names)}
    mesh["weights"] = [0] * len(part.names)


def rgba(c, alpha):
    return np.round(np.concatenate([np.clip(c, 0, 1), np.full((len(c), 1), alpha)], 1) * 65535)


def materials(g):
    old = [next(m for m in g.j["materials"] if m["name"] == n) for n in ("teeth", "tongue")]
    index = old[0]["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
    image = g.j["images"][g.j["textures"][index]["source"]]
    image["mimeType"] = "image/png"
    g.views[image["bufferView"]] = shine_texture()
    for m in old:
        m["pbrMetallicRoughness"] = {"metallicFactor": 0, "roughnessFactor": 1, "metallicRoughnessTexture": {"index": index}}
        m["occlusionTexture"] = {"index": index}
        m["extensions"] = {"KHR_materials_specular": {"specularTexture": {"index": index}}}


def rebuild(source, out):
    g = Glb(source)
    names = {m["name"]: m["extras"]["targetNames"] for m in g.j["meshes"] if m["name"] in ("teeth", "tongue")}
    face = Face(g)
    global rng
    rng = np.random.default_rng(5)  # the same small irregularities in every file
    mouth, tip = Part(names["teeth"]), Part(names["tongue"])
    cavity(mouth, face, skin_colour(g, face.uv[face.ring]))
    jaw = {n: m for n, m in face.jaw.items() if n in names["teeth"]}
    # A lower lip that rolls in over the teeth pushes past them, unless the jaw gives way a little as it does in life.
    jaw["mouthRollLower"] = lambda x: np.broadcast_to(np.array([0, -1.2, -2.6]) * MM, x.shape)
    # Behind the small hole of a U there is shade, not teeth.
    away = lambda up: lambda x: np.broadcast_to(np.array([0, up * 8.0, -3.5]) * MM, x.shape)
    jaw["mouthPucker"] = away(-1)
    for up, (low, behind), size, moves in ((1, UPPER_AT, UPPER_ARCH, {"mouthPucker": away(1)}), (-1, LOWER_AT, LOWER_ARCH, jaw)):
        arch = Arch(*size, face.line[2] - behind * MM)
        edge = face.line[1] - low * MM
        gums(mouth, arch, up, edge, teeth(mouth, arch, up, edge, moves), moves)
    tongue(tip, face)
    tip.bends = True
    light(face, [mouth.join(), tip.join()])
    replace_mesh(g, "teeth", mouth)
    replace_mesh(g, "tongue", tip)
    materials(g)
    g.prune()
    g.save(out)
    print(f"{out}: {len(mouth.f)} + {len(tip.f)} triangles in teeth and tongue")


if __name__ == "__main__":
    rebuild(*sys.argv[1:3])
