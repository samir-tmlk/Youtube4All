"""Head of woman-b: eyes, mouth, teeth, tongue, hair and stronger face shapes. Runs inside Blender.

Everything here is computed; positions are in glTF axes (Y up, facing +Z, metres).
"""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from blender_mesh import from_gltf, smooth_normals, to_gltf
from hands import occlusion, positions, smoothstep, triangles

rng = np.random.default_rng(11)

#: These have to be readable when the avatar is small.
GAIN = {"noseSneer": 1.8, "browDown": 1.2, "mouthUpperUp": 1.45, "browInnerUp": 1.1, "browOuterUp": 0.8, "cheekSquint": 1.2, "mouthFrown": 2.3}
#: What else moves in a real face: a smile reaches the cheeks and the lower lids, a frown pushes up the chin.
ALONG_WITH = {
    "mouthSmileLeft": {"cheekSquintLeft": 0.45, "eyeSquintLeft": 0.35},
    "mouthSmileRight": {"cheekSquintRight": 0.45, "eyeSquintRight": 0.35},
    "mouthFrownLeft": {"mouthShrugLower": 0.14},
    "mouthFrownRight": {"mouthShrugLower": 0.14},
}
#: Raised brows are lifted most at their inner ends (m): that is what makes them look open and not cross.
INNER_BROW_M = 0.0028
#: The neck does not move with the face, so face shapes fade out before they reach it (m).
NECK_FADE_M = 0.022


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Part:
    """Vertices and faces of a new mesh, put together from pieces."""

    def __init__(self, *targets):
        self.p, self.f, self.uv, self.c, self.bone = [], [], [], [], []
        self.moves = {n: [] for n in targets}
        self.count = 0

    def add(self, p, f, uv=None, colour=(1, 1, 1), bone="c_head", moves=None):
        n = len(p)
        self.p.append(p), self.f.append(np.asarray(f) + self.count)
        self.uv.append(np.zeros((n, 2)) if uv is None else np.broadcast_to(np.asarray(uv, float), (n, 2)))
        self.c.append(np.broadcast_to(np.asarray(colour, float), (n, 3)))
        self.bone += [bone] * n
        for name, rows in self.moves.items():
            rows.append((moves or {}).get(name, np.zeros((n, 3))))
        self.count += n

    def build(self, name, material, colours=True, normals=None):
        p, f = np.concatenate(self.p), np.concatenate(self.f)
        me = bpy.data.meshes.new(name)
        me.from_pydata(from_gltf(p).tolist(), [], f.tolist())
        me.materials.append(bpy.data.materials.get(material) or bpy.data.materials.new(material))
        corner = f.reshape(-1)
        uv = np.concatenate(self.uv)[corner]
        uv[:, 1] = 1 - uv[:, 1]
        me.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.astype(np.float32).reshape(-1))
        _, same = np.unique(p.round(6), axis=0, return_inverse=True)
        n = smooth_normals(p, f, same.reshape(-1)) if normals is None else normals
        me.attributes.new("exact_normal", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", from_gltf(n).astype(np.float32).reshape(-1))
        if colours:
            rgba = np.concatenate([np.concatenate(self.c), np.ones((len(p), 1))], 1)
            me.color_attributes.new("Color", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.astype(np.float32).reshape(-1))
            me.color_attributes.active_color_index = 0
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        for b in sorted(set(self.bone)):
            obj.vertex_groups.new(name=b).add([i for i, x in enumerate(self.bone) if x == b], 1.0, "REPLACE")
        if self.moves:
            obj.shape_key_add(name="Basis")
            for k, rows in self.moves.items():
                key = obj.shape_key_add(name=k)
                key.data.foreach_set("co", from_gltf(p + np.concatenate(rows)).astype(np.float32).reshape(-1))
        return obj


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


def tree_of(*meshes):
    p, f, n = [], [], 0
    for q, t in meshes:
        p.append(q), f.append(t + n)
        n += len(q)
    return BVHTree.FromPolygons([Vector(x) for x in np.concatenate(p)], np.concatenate(f).tolist())


def edge_rings(tris):
    """Vertices on open edges, one array per ring."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    key, uses = np.unique(e, axis=0, return_counts=True)
    link = {}
    for a, b in key[uses == 1]:
        link.setdefault(int(a), []).append(int(b)), link.setdefault(int(b), []).append(int(a))
    seen, out = set(), []
    for start in link:
        if start in seen:
            continue
        ring, at = [start], start
        seen.add(start)
        while True:
            to = [x for x in link[at] if x not in seen]
            if not to:
                break
            at = to[0]
            seen.add(at), ring.append(at)
        out.append(np.array(ring))
    return out


# --- the face mesh -------------------------------------------------------------------------------


class Face:
    """The face as arrays with one vertex per place, and its shape keys."""

    def __init__(self, obj):
        self.obj = obj
        self.raw = to_gltf(positions(obj.data))
        _, first, place = np.unique(self.raw.round(6), axis=0, return_index=True, return_inverse=True)
        self.place = place.reshape(-1)
        self.p, self.all = self.raw[first], triangles(obj.data)
        self.f = self.place[self.all]
        self.keys = obj.data.shape_keys.key_blocks
        self.move = {}
        for k in list(self.keys)[1:]:
            q = np.empty(len(self.raw) * 3, np.float32)
            k.data.foreach_get("co", q)
            self.move[k.name] = (to_gltf(q.reshape(-1, 3).astype(float)) - self.raw)[first]

    def store(self):
        for name, d in self.move.items():
            key = self.keys.get(name) or self.obj.shape_key_add(name=name, from_mix=False)
            key.data.foreach_set("co", from_gltf(self.raw + d[self.place]).astype(np.float32).reshape(-1))


def rigid(p, d):
    """The turn and shift that come closest to moving points `p` by `d`."""
    a, b = p.mean(0), (p + d).mean(0)
    u, _, vt = np.linalg.svd((p - a).T @ (p + d - b))
    r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    return lambda x: (x - a) @ r.T + b - x


def gain_of(name):
    return next((g for k, g in GAIN.items() if name.startswith(k)), 1.0)


def join(moves):
    """Adds to each shape what moves along with it; a mesh takes part with the shapes that it has."""
    old = {n: d.copy() for n, d in moves.items()}
    for name, others in ALONG_WITH.items():
        parts = [share * old[n] for n, share in others.items() if n in old]
        if parts:
            moves[name] = old.get(name, 0) + sum(parts)


def seal(face, ring, names):
    """Keeps closed lips together: both follow the middle of what the two did on their own."""
    p, jaw = face.p, face.move["jawOpen"][:, 1]
    low = jaw[ring] < 0.5 * jaw[ring].min()
    line = np.interp(p[:, 0], *np.array(sorted(zip(p[ring, 0], p[ring, 1]))).T)
    near = smoothstep(0.012, 0.002, np.abs(p[:, 1] - line)) * smoothstep(0.036, 0.029, np.abs(p[:, 0])) * (p[:, 2] > 0.09)
    side = np.where(jaw < 0.5 * jaw[ring].min(), -0.5, 0.5)
    for name in names:
        d = face.move[name]
        along = lambda who, k: np.interp(p[:, 0], *np.array(sorted(zip(p[who, 0], d[who, k]))).T)  # noqa: E731
        apart = np.stack([along(ring[~low], k) - along(ring[low], k) for k in range(3)], 1)
        face.move[name] = d - (near * side)[:, None] * apart


def change_shapes(face, ring):
    p = face.p
    rings = edge_rings(face.f)
    neck = min(rings, key=lambda r: p[r, 1].mean())
    top = max(rings, key=lambda r: p[r, 1].mean())
    far = lambda ring: np.linalg.norm(p[:, None] - p[ring][None], axis=-1).min(1)  # noqa: E731
    fade = smoothstep(0.0, NECK_FADE_M, far(neck)) * smoothstep(0.0, 0.012, far(top))
    for name, d in face.move.items():
        face.move[name] = d * (gain_of(name) * fade)[:, None]
    inner = np.exp(-(((np.abs(p[:, 0]) - 0.012) / 0.011) ** 2) - ((p[:, 1] - 1.643) / 0.011) ** 2) * (p[:, 2] > 0.09)
    face.move["browInnerUp"][:, 1] += INNER_BROW_M * inner
    join(face.move)
    seal(face, ring, [n for n in face.move if n.startswith(("mouthSmile", "mouthFrown"))])


def mouth_faces(face):
    """The flat faces that closed the mouth: long in the texture, but without any height at rest."""
    me = face.obj.data
    loops = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", loops)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.uv.foreach_get("vector", uv)
    uv, p = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2), face.p[face.f]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    flat = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    real = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    long = np.linalg.norm(uv - np.roll(uv, 1, 1), axis=-1).max(1)
    c = p.mean(1)
    near = (np.abs(c[:, 1] - 1.556) < 0.012) & (np.abs(c[:, 0]) < 0.036) & (c[:, 2] > 0.08)
    return np.where(near & (real < 0.045 * flat) & (long > 0.012))[0]


# --- mouth, teeth and tongue ---------------------------------------------------------------------

#: Linear colours, and where the small texture holds how much light and shine each of them takes.
ENAMEL, GUM, INSIDE, THROAT = (0.66, 0.61, 0.52), (0.30, 0.090, 0.082), (0.17, 0.034, 0.030), (0.020, 0.004, 0.004)
HARD, WET, HOLLOW = (0.125, 0.5), (0.5, 0.5), (0.875, 0.5)
#: Width and height (m) of the teeth from the middle outwards.
UPPER = ((8.6, 10.9), (6.8, 9.5), (7.7, 10.4), (7.0, 8.2), (6.8, 7.4), (9.5, 6.8))
LOWER = ((5.4, 8.4), (6.0, 8.4), (6.9, 9.4), (7.0, 8.2), (7.1, 7.6), (10.0, 6.8))


def arch(x_max, depth, front, n=400):
    """A dental arch seen from above: points and running length from the middle to one side."""
    t = np.linspace(0, 1, n)
    x = x_max * np.sin(t * np.pi / 2) ** 0.92
    z = front - depth * (1 - np.cos(t * np.pi / 2)) ** 1.05
    return x, z, np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])


def teeth(part, up, y_edge, line, moves):
    """One row of teeth with its gum. `up`: 1 for the upper row, -1 for the lower one."""
    x, z, run = line
    for s in (-1, 1):
        at = 0.0
        for k, (w, h) in enumerate(UPPER if up > 0 else LOWER):
            w, h = w / 1000, h / 1000
            rows, cols = 7, 9
            u, v = np.meshgrid(np.linspace(-1, 1, cols), np.linspace(0, 1, rows))  # v: biting edge to gum
            thick = 0.0034 if k < 3 else 0.0060
            across = u * w / 2 * (0.985 - 0.055 * v**2 - 0.05 * (1 - v) ** 6)
            centre = np.interp(at + w / 2, run, np.arange(len(run)))
            here = lambda a: np.interp(centre, np.arange(len(run)), a)  # noqa: E731
            cx, cz = here(x), here(z)
            i = int(centre)
            tx, tz = unit(np.array([x[min(i + 4, len(x) - 1)] - x[max(i - 4, 0)], z[min(i + 4, len(x) - 1)] - z[max(i - 4, 0)]]))
            # The face of a tooth bulges in both directions and turns in at its sides.
            out = 0.0011 * (1 - np.abs(u) ** 3.2) - 0.0022 * np.abs(u) ** 5 + 0.0009 * np.sin(np.pi * np.clip(v * 0.9, 0, 1))
            out = out - 0.0012 * (1 - v) ** 5
            edge = {0: 0.0, 1: 0.0005, 2: -0.0004}.get(k, 0.0002) + 0.0004 * np.abs(u) ** 4 * (k < 4) + (0.0011 * np.abs(u) ** 1.4 if k == 2 else 0)
            y = y_edge + up * (v * h + edge * (1 - v) ** 3)
            p = np.stack([s * (cx + across * tx + out * tz * -1), y, cz + across * tz + out * tx], -1).reshape(-1, 3)
            flat = lambda drop: np.stack([s * (cx + across[0] * tx + thick * tz), y[0] + up * drop, cz + across[0] * tz - thick * tx], -1)  # noqa: E731
            back = np.concatenate([flat(0), flat(0.6 * h)])
            shade = np.array(ENAMEL) * (1 - 0.10 * np.clip(k - 1, 0, 3) / 3 - 0.10 * v[..., None] ** 2 - 0.06 * np.abs(u[..., None]) ** 6)
            shade = shade * np.where(v[..., None] < 0.1, 0.97, 1) - np.array([0, 0.02, 0.05]) * v[..., None]
            shade = shade * (1 - 0.11 * k)  # deeper in the mouth, less light
            f = grid(rows, cols)
            nrm = np.broadcast_to(np.array([-s * tz, 0, tx]), p.shape)
            nrm = nrm if nrm[0] @ (p.mean(0) - np.array([0, y_edge, 0.10])) > 0 else -nrm
            part.add(p, facing(p, f, nrm), uv=HARD, colour=shade.reshape(-1, 3), moves={n: m(p) for n, m in moves.items()})
            rim = np.concatenate([p[:cols], back])  # the biting edge, and the side towards the tongue
            part.add(rim, facing(rim, grid(3, cols), np.repeat([[0.0, -up, 0], -0.4 * nrm[0] + [0, -up, 0], -nrm[0]], cols, 0)), uv=HARD, colour=np.array(ENAMEL) * 0.85 * (1 - 0.11 * k), moves={n: m(rim) for n, m in moves.items()})
            at += w
        if up < 0:  # the side towards the tongue shows when the mouth is wide open: no gaps between the teeth there
            b = np.linspace(0, at, 24)
            bx, bz = np.interp(b, run, x), np.interp(b, run, z)
            along = unit(np.stack([np.gradient(bx), np.gradient(bz)], 1))
            deep = np.interp(b, (0, 0.018, 0.024, at), (0.0031, 0.0031, 0.0056, 0.0056))
            tall = np.interp(b, np.cumsum([w / 1000 for w, _ in LOWER]), [h / 1000 for _, h in LOWER])
            p = np.concatenate([np.stack([s * (bx + deep * along[:, 1]), y_edge - y, bz - deep * along[:, 0]], 1) for y in (0 * b + 0.0012, 0.75 * tall, tall + 0.0035)])
            tone = np.repeat([np.array(ENAMEL) * 0.8, np.array(GUM), np.array(GUM) * 0.7], len(b), 0) * np.tile(1 - 0.4 * b / at, 3)[:, None]
            inner = np.tile(np.stack([s * along[:, 1], 0 * b, -along[:, 0]], 1), (3, 1))
            part.add(p, facing(p, grid(3, len(b)), inner), uv=HARD, colour=tone, moves={k: d(p) for k, d in moves.items()})
        # Gum: a rounded band behind and above the necks of the teeth, scalloped around them.
        n, m = 110, 6
        a = np.linspace(0, at, n)
        gx, gz = np.interp(a, run, x), np.interp(a, run, z)
        tan = unit(np.stack([np.gradient(gx), np.gradient(gz)], 1))
        tan[0] = 1, 0
        widths = np.array([w / 1000 for w, _ in (UPPER if up > 0 else LOWER)])
        starts = np.concatenate([[0], np.cumsum(widths)])
        kth = np.clip(np.searchsorted(starts, a, side="right") - 1, 0, len(widths) - 1)
        phase = (a - starts[kth]) / widths[kth]
        height = np.interp(a, (starts[:-1] + starts[1:]) / 2, [h / 1000 for _, h in (UPPER if up > 0 else LOWER)])
        low = height * 0.93 - 0.0021 * np.abs(2 * phase - 1) ** 5
        pts = []
        for j in range(m):
            q = j / (m - 1)
            bulge = 0.0019 * np.sin(np.pi * min(1, 0.18 + 0.75 * q)) + 0.0002 - (0 if up > 0 else 0.0042 * q**1.5)
            pts.append(np.stack([s * (gx - bulge * tan[:, 1]), y_edge + up * (low + q * ((0.0075 if up > 0 else 0.0035) + height - low)), gz + bulge * tan[:, 0]], 1))
        p = np.concatenate(pts)
        nrm = np.tile(np.stack([-s * tan[:, 1], 0 * a, tan[:, 0]], 1), (m, 1))
        part.add(p, facing(p, grid(m, n), nrm), uv=WET, colour=np.array(GUM) * np.tile(1 - 0.5 * a / at, m)[:, None], moves={k: d(p) for k, d in moves.items()})


def mouth(face, sheet):
    """Mouth cavity, teeth and gums as one mesh, and the tongue; both follow the jaw."""
    p = face.p
    chin = (p[:, 1] < 1.538) & (p[:, 1] > 1.513) & (p[:, 2] > 0.105) & (np.abs(p[:, 0]) < 0.022)
    jaw = {n: rigid(p[chin], face.move[n][chin]) for n in ("jawOpen", "jawForward", "jawLeft", "jawRight")}
    jaw["tongueOut"] = lambda x, m=jaw["jawOpen"]: 0.28 * m(x)
    ring = max(edge_rings(face.f[sheet]), key=len)
    names = [n for n in face.move if np.abs(face.move[n][ring]).max() > 1e-4]
    part = Part(*names)

    # The cavity starts exactly on the inner edge of the lips and widens behind them.
    lower = face.move["jawOpen"][ring, 1] < 0.5 * face.move["jawOpen"][ring, 1].min()
    c = p[ring].mean(0)
    # It opens up right behind the corners of the mouth, or it would cut through the side teeth.
    out = np.where(lower, -1.0, 1.0) * smoothstep(0.0, 0.0045, np.abs(p[ring, 0]).max() - np.abs(p[ring, 0]))
    steps = ((0.0, 0.0, 1.0), (0.0022, 0.0012, 1.0), (0.0050, 0.011, 1.02), (0.020, 0.0165, 0.93), (0.042, 0.0165, 0.75), (0.055, 0.008, 0.45), (0.058, 0.0, 0.05))
    rows, moved = [], {n: [] for n in names}
    for deep, high, wide in steps:
        q = p[ring].copy()
        q[:, 0] = c[0] + (q[:, 0] - c[0]) * wide
        q[:, 1] += out * high
        q[:, 2] = np.minimum(q[:, 2], 0.139) - deep if deep else q[:, 2]
        rows.append(q)
        loose = smoothstep(0.022, 0.002, deep)
        for n in names:
            held = np.where(lower[:, None], jaw[n](q), 0) if n in jaw else np.zeros_like(q)
            back = smoothstep(0.058, 0.046, deep)  # the floor goes down with the teeth that stand on it
            moved[n].append(face.move[n][ring] * loose + held * (1 - loose) * back)
    q = np.concatenate(rows)
    shade = np.concatenate([np.broadcast_to(np.array(INSIDE) + (np.array(THROAT) - INSIDE) * smoothstep(0.006, 0.046, d), (len(ring), 3)) for d, _, _ in steps])
    inward = np.array([0, c[1], 0.095]) - q
    part.add(q, facing(q, grid(len(steps), len(ring), True), inward), uv=HOLLOW, colour=shade, moves={n: np.concatenate(m) for n, m in moved.items()})

    teeth(part, 1, 1.5507, arch(0.0270, 0.036, 0.1312), {})
    teeth(part, -1, 1.5532, arch(0.0245, 0.034, 0.1268), {n: jaw[n] for n in names if n in jaw})

    tongue = Part("jawOpen", "jawForward", "jawLeft", "jawRight", "tongueOut")
    cols = 20
    t = np.concatenate([np.linspace(0, 0.76, 12), 0.76 + 0.24 * np.sin(np.linspace(0, np.pi / 2, 13)[1:])])[:, None]  # root to tip
    rows = len(t)
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)[None]
    round_tip = np.sqrt(np.clip(1 - np.clip((t - 0.76) / 0.24, 0, 1) ** 2, 0, 1))
    width = (0.0165 + 0.0022 * np.sin(np.pi * t)) * np.maximum(round_tip, 0.02)
    thick = (0.0075 - 0.0030 * t) * np.maximum(round_tip, 0.02)
    ca, sa = np.cos(a), np.sin(a)
    groove = 0.0016 * np.exp(-((ca / 0.22) ** 2)) * (sa > 0) * np.sin(np.pi * np.clip(t * 1.05, 0, 1))
    shape = lambda cy, cz, w: np.stack([ca * w, cy + sa * thick - groove, np.broadcast_to(cz, (rows, cols))], -1).reshape(-1, 3)  # noqa: E731
    rest = shape(1.5405 + 0.0035 * np.sin(np.pi * t), 0.078 + 0.0475 * t, width)
    long = 0.078 + 0.0475 * t + 0.043 * t**1.3
    drop = 1.5405 + 0.0035 * np.sin(np.pi * t) + 0.007 * smoothstep(0.35, 0.65, t) - 0.022 * smoothstep(0.62, 1.05, t) ** 1.3
    outside = shape(drop, long, width * (1 - 0.12 * smoothstep(0.4, 0.7, t)))
    f = facing(rest, grid(rows, cols, True), rest - np.repeat(rest.reshape(rows, cols, 3).mean(1), cols, 0))
    top = np.clip(sa, 0, 1) * np.ones_like(t)
    shade = np.array([0.270, 0.082, 0.076]) * (0.72 + 0.34 * top[..., None]) * (1 - 0.35 * smoothstep(0.5, 0.0, t)[..., None])
    moves = {n: m(rest) for n, m in jaw.items()}
    moves["tongueOut"] = outside - rest
    tongue.add(rest, f, uv=np.stack(np.broadcast_arrays(a / (2 * np.pi), t), -1).reshape(-1, 2), colour=shade.reshape(-1, 3), moves=moves)

    # The two shapes of the face that were missing.
    lips = smoothstep(0.024, 0.007, np.abs(p[:, 1] - c[1] + 0.001)) * smoothstep(0.045, 0.03, np.abs(p[:, 0])) * (p[:, 2] > 0.09)
    face.move["mouthClose"] = -face.move["jawOpen"] * lips[:, None]
    face.move["tongueOut"] = 0.28 * face.move["jawOpen"] + 0.35 * face.move["mouthLowerDownLeft"] + 0.35 * face.move["mouthLowerDownRight"]
    fades = [smoothstep(0.022, 0.002, deep) for deep, _, _ in steps]
    pieces = part.moves["jawOpen"][1:]
    for n, share in (("mouthClose", 0.0), ("tongueOut", 0.28)):  # the lips' own move, then teeth and gums with the jaw
        part.moves[n] = [np.concatenate([face.move[n][ring] * k for k in fades]), *(share * m for m in pieces)]
    return part.build("teeth", "teeth"), tongue.build("tongue", "tongue")


# --- eyes ----------------------------------------------------------------------------------------

EYE, EYE_R, IRIS_R = np.array([0.0324, 1.6256, 0.1050]), 0.0159, 0.0066
#: Where the pupils of woman-a point when she looks ahead (degrees down and outwards). The lids are modelled around
#: this: eyes that point straight ahead disappear under the upper lid and make every expression look drowsy.
EYE_DOWN, EYE_OUT = 10.7, 3.55


def eyes(face):
    """Eyeballs with a cornea; UVs are polar around the pupil."""
    part = Part()
    rows, cols = 26, 44
    polar = np.concatenate([np.linspace(0, 0.50, 15), np.linspace(0.58, 1.75, rows - 15)])
    a = np.linspace(0, 2 * np.pi, cols + 1)
    edge = np.arcsin(IRIS_R / EYE_R)
    lids, turned = tree_of((face.p, face.f)), []
    for s, bone in ((-1, "r_eye"), (1, "l_eye")):
        c = EYE * [s, 1, 1]
        x, y = np.radians(EYE_DOWN), np.radians(EYE_OUT) * s
        down = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        look = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ down
        th, ph = np.meshgrid(polar, a, indexing="ij")
        r = EYE_R + 0.00012 * np.clip(1 - (th / (edge * 1.12)) ** 2, 0, 1) ** 1.2
        d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        p = (c + (d @ look.T) * r[..., None]).reshape(-1, 3)
        # Lids and lashes keep light from the eyeball near them, most of all the upper lid.
        dark = np.ones(len(p))
        # The cornea is rounder than the eyeball: it catches the light as real eyes do.
        bent = th * (1 + 0.60 * np.clip(1 - (th / (edge * 1.1)) ** 2, 0, 1))
        # In the corners the eyeball is wet skin and not a mirror: its edge must not catch the light from the side.
        bent = np.where(th > 0.6, 0.6 + 0.4 * (th - 0.6), bent)
        turned.append((np.stack([np.sin(bent) * np.cos(ph), np.sin(bent) * np.sin(ph), np.cos(bent)], -1) @ look.T).reshape(-1, 3))
        for i, x in enumerate(p):
            if x[2] < c[2] + 0.004:  # behind the lids, where hardly any light gets
                dark[i] = 0.45
                continue
            blocked = 0.0
            for up, share in (((0, 1, 0.55), 0.42), ((0, 0.6, 1), 0.22), ((0.8, 0.3, 0.8), 0.12), ((-0.8, 0.3, 0.8), 0.12), ((0, -0.5, 1), 0.08)):
                far = lids.ray_cast(Vector(x + unit(x - c) * 0.0003), Vector(up).normalized(), 0.012)[3]
                if far is not None:
                    blocked += share * (1 - 0.6 * far / 0.012)
            dark[i] = 1 - blocked
        dark = dark.reshape(rows, cols + 1)
        dark[:, :-1] = (dark[:, :-1] + np.roll(dark[:, :-1], 1, 1) + np.roll(dark[:, :-1], -1, 1)) / 3
        dark[:, -1] = dark[:, 0]
        dark[1:-1] = (dark[:-2] + 2 * dark[1:-1] + dark[2:]) / 4
        dark = np.clip(dark, 0, 1) ** 1.3
        away = np.minimum(th / 1.75, 1) * 0.5
        uv = np.stack([0.5 + away * np.cos(ph), 0.5 - away * np.sin(ph)], -1).reshape(-1, 2)
        part.add(p, facing(p, grid(rows, cols + 1), p - c), uv=uv, colour=np.repeat(dark.reshape(-1, 1), 3, 1), bone=bone)
    return part.build("eyes", "eyes", normals=np.concatenate(turned))


# --- hair ----------------------------------------------------------------------------------------

#: Middle of the head, and the point where all hair comes together under the bun.
CORE, KNOT = np.array([0, 1.645, 0.016]), np.array([0, 1.7200, -0.0440])
AROUND, ALONG = 168, 22
#: The combed hair reaches this far (rad) over the open edge of the face.
RIM_OVERLAP = 0.055


class Scalp:
    """The outer surface of the head as a distance from its middle, by direction."""

    def __init__(self, cap, face, overlap):
        self.tree = tree_of(cap, face)
        self.d = unit(KNOT - CORE)
        self.x = np.array([1.0, 0, 0])
        self.y = np.cross(self.d, self.x)  # towards the forehead for a positive sine
        if self.y[2] < 0:
            self.y = -self.y
        ring = np.concatenate([r for r in edge_rings(cap[1]) if len(r) > 20])  # the forehead and the neck
        th, ph = self.angles(cap[0][ring])
        # The hairline as one smooth curve: the furthest the old hair reached in every direction.
        grid_ph = np.linspace(-np.pi, np.pi, 361)[:-1]
        far = np.array([th[np.abs((ph - q + np.pi) % (2 * np.pi) - np.pi) < 0.09].max(initial=-1.0) for q in grid_ph])
        ok = far > 0
        far = np.interp(grid_ph, grid_ph[ok], far[ok], period=2 * np.pi)
        far = 0.5 * (far + far[(180 * 1 - np.arange(360)) % 360])  # same on both sides of the head
        k = np.exp(-0.5 * (np.arange(-24, 25) / 7.0) ** 2)
        smooth = lambda x: np.convolve(np.concatenate([x[-24:], x, x[:24]]), k / k.sum(), "valid")  # noqa: E731
        far = smooth(far)
        # The cap starts further back than the old one did, where the hair painted on the skin is already dense: the
        # painted hairline is what shows. It always covers the open edge of the face.
        ring = max(edge_rings(face[1]), key=lambda r: face[0][r, 1].max())
        th, ph = self.angles(face[0][ring])
        rim = np.array([th[np.abs((ph - q + np.pi) % (2 * np.pi) - np.pi) < 0.12].max(initial=0.0) for q in grid_ph])
        rim = np.maximum(rim, rim[(180 - np.arange(360)) % 360])
        self.ph, self.edge = grid_ph, np.minimum(far, smooth(rim) + overlap)

    def angles(self, p):
        q = unit(p - CORE)
        return np.arccos(np.clip(q @ self.d, -1, 1)), np.arctan2(q @ self.y, q @ self.x)

    def hairline(self, ph):
        return np.interp(ph, self.ph, self.edge, period=2 * np.pi)

    def direction(self, th, ph):
        th, ph = np.asarray(th)[..., None], np.asarray(ph)[..., None]
        return np.cos(th) * self.d + np.sin(th) * (np.cos(ph) * self.x + np.sin(ph) * self.y)

    def radius(self, th, ph, tree=None):
        d = self.direction(th, ph)
        out = np.empty(d.shape[:-1])
        for i in np.ndindex(out.shape):
            hit = (tree or self.tree).ray_cast(Vector(CORE + d[i] * 0.25), Vector(-d[i]), 0.25)
            out[i] = 0.25 - hit[3] if hit[3] is not None else np.nan
        return out if tree else np.where(np.isfinite(out), out, np.nanmedian(out))


def blur_grid(r, times):
    for _ in range(times):
        r = 0.5 * r + 0.25 * (np.roll(r, 1, 1) + np.roll(r, -1, 1))
        q = r.copy()
        q[1:-1] = 0.5 * r[1:-1] + 0.25 * (r[:-2] + r[2:])
        r = q
    return r


#: The hair texture is repeated this often around the head, so that single hairs stay fine.
SECTORS = 4
#: Curly puff at the back of the head: middle and half sizes (m).
PUFF, PUFF_R = np.array([0.0, 1.7415, -0.0370]), np.array([0.0590, 0.0520, 0.0560])


def bumps(d):
    """Soft lumps of the puff by direction: how far its surface lies out."""
    out = np.zeros(d.shape[:-1])
    r = np.random.default_rng(3)
    for freq, size in ((3.1, 0.035), (6.3, 0.035), (12.0, 0.045)):
        for _ in range(4):
            w = unit(r.standard_normal(3)) * freq
            out += size / 2 * np.sin(d @ w + r.uniform(0, 6))
    return 1 + out


def add_strip(loose, turned, points, across, width, field, normal, shade=1.0):
    """A strip with loose hairs painted on it. The texture has eight fields (see `strand_texture`)."""
    k = len(points)
    w = np.asarray(width) * np.ones(k)
    q = np.stack([points - across * w[:, None] / 2, points + across * w[:, None] / 2], 1).reshape(-1, 3)
    x0, y0 = (field % 4) / 4, (field // 4) / 2
    s = np.linspace(0.004, 0.496, k)
    uv = np.stack([np.stack([np.full(k, x0 + 0.004), y0 + s], 1), np.stack([np.full(k, x0 + 0.246), y0 + s], 1)], 1).reshape(-1, 2)
    loose.add(q, facing(q, grid(k, 2), np.repeat(normal, 2, 0)), uv=uv, colour=(shade,) * 3)
    turned.append(np.repeat(normal, 2, 0))


def cap_grid(cap, face, overlap=RIM_OVERLAP, crown=0.10, line=None):
    """The scalp as rows of points from the crown to the hairline: directions, distance from CORE and to the hairline."""
    c = face[0][face[1]].mean(1)  # hair runs behind the ears, not over them
    ear = (np.abs(c[:, 0]) > 0.0715) & (np.linalg.norm(c * [0, 1, 1] - [0, 1.612, 0.022], axis=1) < 0.036)
    face = face[0], face[1][~ear]
    scalp = Scalp(cap, face, overlap)
    if line:
        scalp.edge = line(scalp, face)
    ph = np.linspace(-np.pi, np.pi, AROUND + 1)
    v = np.linspace(0.0, 1.0, ALONG) ** 0.9
    edge = scalp.hairline(ph)
    th = crown + (edge - crown) * v[:, None]
    r = scalp.radius(th[:, :-1], np.broadcast_to(ph[:-1], (ALONG, AROUND)))
    r = blur_grid(r, 6)
    run = (1 - v[:, None]) * edge[None] * 0.095  # distance from the hairline (m)
    # The old hair stood off the skin where the new edge is: come down to the skin there.
    gap = r - scalp.radius(th[:, :-1], np.broadcast_to(ph[:-1], (ALONG, AROUND)), tree_of(face))
    for i in range(ALONG - 2, -1, -1):
        gap[i] = np.where(np.isfinite(gap[i]), gap[i], gap[i + 1])
    gap = blur_grid(np.nan_to_num(gap), 2)
    r = r - np.clip(gap, 0, 0.02) * smoothstep(0.055, 0.004, run[:, :-1])
    return scalp, face, ph, v, edge, th, r, run


def hair(cap, face, keep):
    """Hair combed back tightly into a curly puff, and loose strands along the hairline and on the puff."""
    scalp, face, ph, v, edge, th, r, run = cap_grid(cap, face)
    # Hair has thickness: none at the hairline, where it dives into the skin, then slowly some.
    r = r - 0.0007 * smoothstep(0.010, 0.0, run[:, :-1]) + 0.0024 * smoothstep(0.004, 0.040, run[:, :-1])
    r = np.concatenate([r, r[:, :1]], 1)
    p = CORE + scalp.direction(th, np.broadcast_to(ph, th.shape)) * r[..., None]
    part = Part()
    wide = AROUND // SECTORS
    for k in range(SECTORS):
        q = p[:, k * wide : (k + 1) * wide + 1].reshape(-1, 3)
        uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, wide + 1)[None], 0.62 * v[:, None]), -1).reshape(-1, 2)
        part.add(q, facing(q, grid(ALONG, wide + 1), q - CORE), uv=uv)

    scalp.tree = tree_of((np.concatenate(part.p), np.concatenate(part.f)), face)

    # The puff: a lumpy ball that the curls sit on.
    rows, cols = 26, 45
    a, b = np.meshgrid(np.linspace(0.02, np.pi - 0.02, rows), np.linspace(0, 2 * np.pi, cols), indexing="ij")
    axis = unit(PUFF - KNOT + np.array([0, 0.004, 0]))
    ex = unit(np.cross(axis, [1.0, 0, 0]))
    ey = np.cross(axis, ex)
    d = np.cos(a)[..., None] * axis + np.sin(a)[..., None] * (np.cos(b)[..., None] * ex + np.sin(b)[..., None] * ey)
    q = (PUFF + d * PUFF_R * (0.84 * bumps(d))[..., None]).reshape(-1, 3)
    uv = np.stack([b / (2 * np.pi), 0.66 + 0.34 * a / np.pi], -1).reshape(-1, 2)
    part.add(q, facing(q, grid(rows, cols), d.reshape(-1, 3)), uv=uv)
    solid = part.build("hair", "hair")

    loose, turned = Part(), []
    strip = lambda *a: add_strip(loose, turned, *a)  # noqa: E731

    # Along the hairline: from the skin back over the edge of the cap, the lowest layer first.
    for count, ahead, behind, lift_mm in ((126, 0.0085, 0.010, 0.25),):
        for i in range(count):
            a = -np.pi + 2 * np.pi * (i + rng.uniform(0.2, 0.8)) / count
            e = scalp.hairline(a)
            reach = ahead + rng.uniform(-0.0025, 0.0015)
            s = np.linspace(-reach, behind, 7) / 0.095
            at, turn = e - s, a + rng.normal(0, 0.05) * np.linspace(1, 0, 7) ** 2
            rad = scalp.radius(at, turn) + lift_mm / 1000
            q = CORE + scalp.direction(at, turn) * rad[:, None]
            if keep(q[0]):
                n = unit(q - CORE)
                strip(q[::-1], np.cross(unit(np.gradient(q, axis=0)), n)[::-1], 0.0145, i % 3, n[::-1])
    for _ in range(30):  # fine hairs that stand off the combed surface
        a, e0 = rng.uniform(-np.pi, np.pi), rng.uniform(0.35, 0.85)
        at = scalp.hairline(a) * (e0 + np.linspace(0, 0.22, 5))
        turn = a + rng.normal(0, 0.06) * np.linspace(0, 1, 5) ** 2
        rad = scalp.radius(at, turn) + 0.0003 + rng.uniform(0.0008, 0.0026) * np.sin(np.pi * np.linspace(0.05, 0.95, 5))
        q = CORE + scalp.direction(at, turn) * rad[:, None]
        n = unit(q - CORE)
        strip(q, unit(np.cross(unit(np.gradient(q, axis=0)), n) + 0.8 * n), 0.006, 3, n)
    # Curls of the puff: small cards that lean in all directions, the outer ones last.
    count = 1150
    k = np.arange(count) + 0.5
    up, turn = 1 - 2 * k / count, k * np.pi * (3 - 5**0.5)
    ball = np.stack([np.sqrt(1 - up**2) * np.cos(turn), up, np.sqrt(1 - up**2) * np.sin(turn)], -1)
    order = rng.permutation(count)
    for i, o in enumerate(ball[order]):
        depth = 0.86 + 0.13 * i / count
        c = PUFF + o * PUFF_R * bumps(o) * depth
        if np.linalg.norm(c - CORE) < scalp.radius(*scalp.angles(c[None]))[0] + 0.002:
            continue
        clump = np.clip((bumps(o) - 1) / 0.09, -1, 1)  # light on the tufts, dark between them
        lean = unit(o + 0.85 * unit(rng.standard_normal(3)))  # the way the card faces
        x = unit(np.cross(lean, rng.standard_normal(3)))
        y = np.cross(lean, x)
        size = rng.uniform(0.0090, 0.0135)
        strip(np.stack([c - y * size, c + y * size]), x, 2 * size, 4 + i % 4, np.stack([unit(o + 0.5 * lean)] * 2), rng.uniform(0.75, 1.2) * (0.95 + 0.55 * clump) * (0.65 + 0.45 * i / count))
    fine = loose.build("strands", "strands", normals=np.concatenate(turned))
    return solid, fine


# --- the stage -----------------------------------------------------------------------------------


def drop_faces(obj, rows):
    """Marks triangles that must not be exported; keeps the mesh, its shape keys and normals as they are."""
    flag = obj.data.attributes.new("hidden", "BOOLEAN", "FACE")
    polygon = np.empty(len(obj.data.loop_triangles), np.int32)
    obj.data.loop_triangles.foreach_get("polygon_index", polygon)
    hide = np.zeros(len(obj.data.polygons), bool)
    hide[polygon[rows]] = True
    flag.data.foreach_set("value", hide)


def head(meshes, _poses, make_hair=None):
    face = Face(meshes["face"])
    sheet = mouth_faces(face)
    change_shapes(face, max(edge_rings(face.f[sheet]), key=len))
    lashes = Face(meshes["lashes"])  # they sit on the lids and move as much as these
    for name in lashes.move:
        lashes.move[name] = lashes.move[name] * gain_of(name)
    join(lashes.move)
    lashes.store()
    meshes["teeth"], meshes["tongue"] = mouth(face, sheet)
    face.store()
    drop_faces(face.obj, sheet)
    print(f"HEAD {len(sheet)} faces closed the mouth, rims {[len(r) for r in edge_rings(face.f[sheet])]}")

    old = meshes.pop("eyes")
    old.name = old.data.name = "old_eyes"
    meshes["eyes"] = eyes(face)
    meshes["eyes"].name = "eyes"

    # The old hair is part of the outfit mesh: everything above the collar.
    outfit = meshes["outfit"]
    q, t = to_gltf(positions(outfit.data)), triangles(outfit.data)
    high = q[:, 1] > 1.55
    rows = np.where(high[t].all(1))[0]
    _, first, place = np.unique(q.round(5), axis=0, return_index=True, return_inverse=True)
    shell = place.reshape(-1)[t[rows]]
    link = np.arange(len(first))
    while True:  # the cap and the old bun are two pieces
        low = link[shell].min(1)
        new = link.copy()
        np.minimum.at(new, shell.reshape(-1), np.repeat(low, 3))
        if (new == link).all():
            break
        link = new
    pieces = [shell[link[shell[:, 0]] == k] for k in np.unique(link[shell[:, 0]])]
    cap = min(pieces, key=lambda s: q[first][s][:, :, 1].min())
    drop_faces(outfit, rows)
    ears = np.array([[0.073, 1.625, 0.022], [-0.073, 1.625, 0.022]])
    clear = lambda x: np.linalg.norm(ears - x, axis=1).min() > 0.024 and x[1] > 1.57  # noqa: E731
    used = np.unique(cap)
    small = np.zeros(len(first), int)
    small[used] = np.arange(len(used))
    meshes["hair"], strands = (make_hair or hair)((q[first][used], small[cap]), (face.p, face.f), clear)
    meshes.pop("strands").name = "old_strands"
    meshes.pop("hairline").name = "old_hairline"
    strands.name = "strands"
    meshes["strands"] = strands

    skin = meshes["skin"]
    sp, st = to_gltf(positions(skin.data)), triangles(skin.data)
    p, f = np.concatenate([face.raw, sp]), np.concatenate([face.all, st + len(face.raw)])
    _, weld = np.unique(p.round(6), axis=0, return_inverse=True)
    n = smooth_normals(p, f, weld.reshape(-1))
    shade = occlusion(p, n, f, np.arange(len(face.raw)))[: len(face.raw)]
    face.obj.data.attributes.new("occlusion", "FLOAT", "POINT").data.foreach_set("value", shade.astype(np.float32))
    print("HEAD " + ", ".join(f"{k} {len(triangles(meshes[k].data))}" for k in ("teeth", "tongue", "eyes", "hair", "strands")) + " triangles")
