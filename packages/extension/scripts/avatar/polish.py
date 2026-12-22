"""Adds the fine detail that makes `woman-a.glb` look real, without touching body, skeleton or face shapes.

    uv run --no-project --with numpy --with scipy --with pillow python polish.py IN.glb OUT.glb

IN is the avatar before polishing (git show 9f0efcf:packs/asl-starter/avatars/woman-a.glb).
Adds fingernails and eyelashes (new meshes that follow the surface they sit on) and normal and roughness
maps for skin and outfit, with fabric folds, collar and cuffs, and evens out light painted into the textures.
"""

import io
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from glb import Glb

FLOAT, U8, I8, U16, U32 = 5126, 5121, 5120, 5123, 5125
rng = np.random.default_rng(7)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Surface:
    """A mesh that rays can hit and new vertices can be attached to."""

    def __init__(self, g, name):
        p = g.mesh(name)
        a = p["attributes"]
        self.P, self.N, self.UV = (g.get(a[k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
        self.J, self.W = g.raw(a["JOINTS_0"]).astype(int), g.get(a["WEIGHTS_0"])
        self.I = g.raw(p["indices"]).reshape(-1, 3).astype(int)
        self.T, self.ids = self.P[self.I], None

    def near_to(self, centre, radius):
        """Limits the rays to the triangles around a point, which makes them much faster."""
        self.ids = np.where((np.linalg.norm(self.P[self.I] - centre, axis=-1) < radius).any(1))[0]
        self.T = self.P[self.I[self.ids]]

    def hit(self, o, d, front=True):
        """First triangle hit by the ray: (distance, triangle, barycentric) or None."""
        a, b, c = self.T[:, 0], self.T[:, 1], self.T[:, 2]
        e1, e2 = b - a, c - a
        h = np.cross(d, e2)
        det = (e1 * h).sum(1)
        ok = det > 1e-14 if front else np.abs(det) > 1e-14
        inv = 1 / np.where(ok, det, 1)
        s = o - a
        u = (s * h).sum(1) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = (e2 * q).sum(1) * inv
        ok &= (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0)
        if not ok.any():
            return None
        k = np.where(ok)[0][t[ok].argmin()]
        return t[k], k if self.ids is None else self.ids[k], np.array([1 - u[k] - v[k], u[k], v[k]])

    def near(self, p):
        """Vertex nearest to `p`, in the form of a hit."""
        v = ((self.P - p) ** 2).sum(1).argmin()
        k, c = np.argwhere(self.I == v)[0]
        return 0.0, k, np.eye(3)[c]

    def skinning(self, hit):
        _, k, bary = hit
        w = {}
        for v, b in zip(self.I[k], bary):
            for j, x in zip(self.J[v], self.W[v]):
                w[j] = w.get(j, 0) + b * x
        top = sorted(w.items(), key=lambda x: -x[1])[:4] + [(0, 0.0)] * 4
        j, x = np.array([t[0] for t in top[:4]]), np.array([t[1] for t in top[:4]])
        return j, x / x.sum()

    def normal(self, hit):
        return unit(hit[2] @ self.N[self.I[hit[1]]])


class Part:
    """Vertices and faces of a new mesh."""

    def __init__(self):
        self.p, self.n, self.uv, self.c, self.j, self.w, self.f = [], [], [], [], [], [], []

    def vertex(self, p, n, skinning, colour=(1, 1, 1), uv=(0, 0)):
        self.p.append(p), self.n.append(n), self.c.append(colour), self.uv.append(uv)
        self.j.append(skinning[0]), self.w.append(skinning[1])
        return len(self.p) - 1

    def grid(self, rows, cols, base, closed=False):
        for r in range(rows - 1):
            for c in range(cols if closed else cols - 1):
                a, b = base + r * cols + c, base + r * cols + (c + 1) % cols
                self.f += [(a, b, a + cols), (b, b + cols, a + cols)]

    def smooth_normals(self, first, outward):
        """Normals of the faces, turned towards `outward`; flips the winding to match."""
        p, f = np.array(self.p), np.array(self.f)
        mine = f.min(1) >= first
        t = p[f[mine]]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        centre = np.array([self.n[k] for k in f[mine][:, 0]])
        if ((fn * centre).sum(1)).sum() < 0:
            f[mine] = f[mine][:, ::-1]
            fn = -fn
        n = np.zeros_like(p)
        for k in range(3):
            np.add.at(n, f[mine][:, k], fn)
        for i in range(first, len(p)):
            self.n[i] = unit(n[i]) if np.linalg.norm(n[i]) > 0 else outward
        self.f = [tuple(x) for x in f]

    def write(self, g, name, material, targets=None):
        w = np.round(np.array(self.w) * 255).astype(int)
        w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1)
        n = np.concatenate([np.round(unit(np.array(self.n)) * 127), np.zeros((len(self.n), 1))], 1)[:, :3]
        prim = {
            "attributes": {
                "POSITION": g.add(self.p, "VEC3", FLOAT, target=34962, minmax=True),
                "NORMAL": g.add(n, "VEC3", I8, True, 34962),
                "TEXCOORD_0": g.add(np.round(np.array(self.uv) * 65535), "VEC2", U16, True, 34962),
                "COLOR_0": g.add(np.concatenate([np.round(np.array(self.c) * 255), np.full((len(self.c), 1), 255)], 1), "VEC4", U8, True, 34962),
                "JOINTS_0": g.add(self.j, "VEC4", U8, target=34962),
                "WEIGHTS_0": g.add(w, "VEC4", U8, True, 34962),
            },
            "indices": g.add(np.array(self.f).reshape(-1), "SCALAR", U16, target=34963),
            "material": material,
        }
        mesh = {"name": name, "primitives": [prim]}
        if targets:
            prim["targets"] = [{"POSITION": g.add(d, "VEC3", FLOAT, target=34962, minmax=True)} for d in targets.values()]
            mesh["extras"] = {"targetNames": list(targets)}
            mesh["weights"] = [0] * len(targets)
        g.j["meshes"].append(mesh)
        g.j["nodes"].append({"name": name, "mesh": len(g.j["meshes"]) - 1, "skin": 0})
        face = next(i for i, x in enumerate(g.j["nodes"]) if x.get("name") == "face")
        siblings = next((x["children"] for x in g.j["nodes"] if face in x.get("children", [])), g.j["scenes"][0]["nodes"])
        siblings.append(len(g.j["nodes"]) - 1)


def material(g, name, **pbr):
    g.j["materials"].append({"name": name, "pbrMetallicRoughness": {"metallicFactor": 0, **pbr}})
    return len(g.j["materials"]) - 1


def joints(g):
    sk = g.j["skins"][0]
    ib = g.get(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    return {g.j["nodes"][i]["name"]: np.linalg.inv(m)[:3, 3] for i, m in zip(sk["joints"], ib)}


# --- fingernails --------------------------------------------------------------------

BED, EDGE, MOON = np.array([0.50, 0.245, 0.175]), np.array([0.66, 0.44, 0.34]), np.array([0.58, 0.33, 0.25])


def nails(g, skin, at):
    part = Part()
    for s in ("r", "l"):
        along = unit(at[f"{s}_middle1"] - at[f"{s}_wrist"])
        across = at[f"{s}_index1"] - at[f"{s}_pinky1"]
        back = unit(np.cross(along, across))
        back *= np.sign(back[0]) * (-1 if s == "r" else 1)
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            base, tip = at[f"{s}_{finger}3"], at[f"{s}_{finger}_null"]
            d = unit(tip - base)
            r = skin.P - base
            x = r @ d
            near = (np.linalg.norm(r - x[:, None] * d, axis=1) < 0.014) & (x > 0.002) & (x < 0.045)
            end = x[near].max()
            up = back
            if finger == "thumb":  # its nail faces the short side of the flattened tip
                q = (r - x[:, None] * d)[near & (x > end - 0.02)]
                flat = np.linalg.eigh(np.cov((q - q.mean(0)).T))[1]
                axes = [a for a in flat.T if abs(a @ d) < 0.7]
                away = unit(1.5 * back + 0.7 * unit(at[f"{s}_thumb2"] - at[f"{s}_index1"]))
                up = min(axes, key=lambda a: np.var(q @ a))
                up = up * np.sign(up @ away)
                up = unit(up + 0.5 * away)
            up = unit(up - (up @ d) * d)
            side = np.cross(d, up)
            ring = (r - x[:, None] * d)[near & (np.abs(x - (end - 0.009)) < 0.004)]
            mid, half = (ring @ side).mean(), np.ptp(ring @ side) / 2
            length = {"thumb": 0.0135, "index": 0.0118, "middle": 0.0122, "ring": 0.0115, "pinky": 0.0095}[finger]
            width, start = half * (0.68 if finger == "thumb" else 0.74), end - length - (0.0036 if finger == "thumb" else 0.0014)
            samples = []
            for v in np.linspace(0.0, 0.72, 6):
                for u in np.linspace(-0.85, 0.85, 7):
                    o = base + d * (start + v * length) + side * (mid + u * width) + up * 0.03
                    h = skin.hit(o, -up)
                    if h:
                        samples.append((u, v, 0.03 - h[0]))
            u, v, z = np.array(samples).T
            fit = np.linalg.lstsq(np.stack([np.ones_like(u), u, u * u, v, v * v * 0.3], 1), z, rcond=None)[0]
            rows, cols, first = 12, 11, len(part.p)
            for v in np.linspace(0, 1, rows):
                # rounded cuticle, straight sides, soft oval free edge
                shape = min(1.0, 0.62 + 1.5 * np.sqrt(max(v, 0)) * 0.6) * (1 - 0.34 * smoothstep(0.7, 1.0, v) ** 1.4)
                for u in np.linspace(-1, 1, cols):
                    bow = 0.10 * (1 - u * u)
                    vv = v + (bow - 0.05) * smoothstep(0.55, 1, v) - 0.6 * bow * (1 - smoothstep(0, 0.4, v))
                    uu = u * shape
                    height = fit @ [1, uu, uu * uu * 1.12, vv, vv * vv * 0.3]
                    rim = max(abs(u), 0.0) ** 6
                    lift = 0.00055 * (1 - rim) - 0.0005 * rim - (0.0009 if v == 0 else 0)
                    p = base + d * (start + vv * length) + side * (mid + uu * width) + up * (height + lift)
                    h = skin.hit(base + d * min(start + vv * length, end - 0.003) + side * (mid + uu * width * 0.8) + up * 0.03, -up) or skin.near(p)
                    colour = BED + (MOON - BED) * (1 - smoothstep(0.1, 0.24, v + 0.16 * u * u)) * 0.7
                    colour = colour + (EDGE - colour) * smoothstep(0.84, 0.9, v - 0.05 * u * u)
                    part.vertex(p, up, skin.skinning(h), colour * (1 - 0.25 * rim))
            part.grid(rows, cols, first)
            part.smooth_normals(first, up)
    part.write(g, "nails", material(g, "nails", roughnessFactor=0.28))


# --- eyelashes ----------------------------------------------------------------------


def lashes(g, face, eyes):
    prim = g.mesh("face")
    names = next(m for m in g.j["meshes"] if m["name"] == "face")["extras"]["targetNames"]
    moves = {n: g.get(t["POSITION"]) for n, t in zip(names, prim["targets"]) if n.startswith(("eye", "brow", "cheekSquint", "noseSneer"))}
    part, roots = Part(), []
    for s in (-1, 1):
        centre = eyes.P[np.sign(eyes.P[:, 0]) == s].mean(0)
        face.near_to(centre, 0.03)
        for lid, count, length in ((1, 50, 0.0072), (-1, 26, 0.0030)):
            edge = []
            for x in np.linspace(-0.0172, 0.0172, 60):
                last = None
                for y in np.arange(0.014, -0.004, -0.0002):
                    o = np.array([centre[0] + x, centre[1] + lid * y, 0.3])
                    f, e = face.hit(o, np.array([0, 0, -1.0])), eyes.hit(o, np.array([0, 0, -1.0]))
                    if f is None or (e is not None and e[0] < f[0]):
                        break
                    last = (o + np.array([0, 0, -f[0]]), f)
                    if y < 0:
                        last = None
                if last:
                    edge.append((x, *last))
            if len(edge) < 10:
                raise SystemExit("lid edge not found")
            xs = np.array([e[0] for e in edge])
            ps = np.array([e[1] for e in edge])
            smooth = np.stack([np.polyval(np.polyfit(xs, ps[:, k], 6), xs) for k in range(3)], 1)
            for k in range(count):
                t = (k + rng.uniform(-0.3, 0.3) + 0.5) / count
                x = xs[0] + t * (xs[-1] - xs[0])
                i = int(np.abs(xs - x).argmin())
                root = np.array([np.interp(x, xs, smooth[:, c]) for c in range(3)])
                out = (x * s) / 0.017  # -1 at the nose, 1 at the temple
                if lid < 0 and out < -0.35:
                    continue
                size = length * (0.62 + 0.38 * smoothstep(-1, 0.55, out)) * rng.uniform(0.82, 1.08) * (0.7 if abs(out) > 0.93 else 1)
                aim = unit(np.array([s * (0.75 * out + 0.2) + rng.normal(0, 0.12), lid * ((-0.12 if lid > 0 else 0.45) + rng.normal(0, 0.05)), 1.0]))
                curl = np.array([0, lid * (0.72 if lid > 0 else 0.2), -0.1])
                across, first, skinning = unit(np.cross(aim, [0, 1, 0])), len(part.p), face.skinning(edge[i][2])
                thick = 0.00016 if lid > 0 else 0.00009
                for q in (0, 0.35, 0.7, 1):
                    p = root + aim * 0.0002 + size * (q * aim + 0.62 * q * q * curl)
                    for w in (-1, 1) if q < 1 else (0,):
                        part.vertex(p + across * w * thick * (1 - 0.75 * q), unit(np.array([0, 0.5, 1.0])), skinning)
                        roots.append((edge[i][2], root))
                part.f += [(first, first + 1, first + 2), (first + 1, first + 3, first + 2), (first + 2, first + 3, first + 4), (first + 3, first + 5, first + 4), (first + 4, first + 5, first + 6)]
    P = np.array(part.p)

    def frame(tri):
        x = unit(tri[1] - tri[0])
        z = unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
        return np.stack([x, np.cross(z, x), z], 1)

    targets = {}
    for n, delta in moves.items():
        d = np.zeros_like(P)
        for i, ((_, k, bary), root) in enumerate(roots):
            v = face.I[k]
            shift = bary @ delta[v]
            if np.abs(delta[v]).max() < 1e-5:
                continue
            turn = frame(face.P[v] + delta[v]) @ frame(face.P[v]).T
            d[i] = shift + (turn @ (P[i] - root) - (P[i] - root)) * 0.75
        if np.abs(d).max() > 1e-4:
            targets[n] = d
    m = material(g, "lashes", roughnessFactor=0.55, baseColorFactor=[0.012, 0.008, 0.006, 1])
    g.j["materials"][m].update(doubleSided=True, extensions={"KHR_materials_unlit": {}})
    g.j["extensionsUsed"].append("KHR_materials_unlit")
    part.write(g, "lashes", m, targets)


# --- collar and cuffs ---------------------------------------------------------------------------


def loops(s):
    """Open edges of a mesh as ordered rings of points."""
    _, w = np.unique(s.P.round(5), axis=0, return_inverse=True)
    w = w.reshape(-1)
    pos = np.zeros((w.max() + 1, 3))
    pos[w] = s.P
    e = w[s.I][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    key, count = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    link = {}
    for a, b in key[count == 1]:
        link.setdefault(a, []).append(b), link.setdefault(b, []).append(a)
    out, seen = [], set()
    for start in link:
        if start in seen:
            continue
        ring, at = [start], start
        seen.add(start)
        while True:
            nxt = [x for x in link[at] if x not in seen]
            if not nxt:
                break
            at = nxt[0]
            seen.add(at), ring.append(at)
        out.append(pos[ring])
    return out


def openings(cloth):
    """Points along the collar and the two sleeve ends, a few mm inside the visible edge."""
    out = []
    for ring in loops(cloth):
        lo, hi = ring.min(0), ring.max(0)
        if (lo[1] > 1.4 and hi[1] < 1.5) or (lo[1] > 1.28 and hi[1] < 1.37):
            closed = np.vstack([ring, ring[:1]])
            out.append(np.concatenate([a + (b - a) * np.linspace(0, 1, 12, endpoint=False)[:, None] for a, b in zip(closed, closed[1:])]))
    return cKDTree(np.concatenate(out))


# --- textures -----------------------------------------------------------------------


def bake(s, size, *values):
    """Per-texel interpolation of vertex values over the UV layout, and which texels are used."""
    out, used = [np.zeros((size, size, v.shape[1])) for v in values], np.zeros((size, size), bool)
    uv = s.UV * size - 0.5
    for tri in s.I:
        a, b, c = uv[tri]
        x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 2, size)
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-9 or x1 <= x0 or y1 <= y0:
            continue
        x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        v = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det
        w = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det
        pad = 0.6 / np.sqrt(abs(det)) if abs(det) > 1 else 0.6
        ok = (v >= -pad) & (w >= -pad) & (v + w <= 1 + pad)
        bary = np.stack([1 - v - w, v, w], -1)[ok]
        for o, val in zip(out, values):
            o[y[ok], x[ok]] = bary @ val[tri]
        used[y[ok], x[ok]] = True
    return (*out, used)


def fill(img, used, sigmas=(1, 2, 4, 8, 16, 32)):
    """Grows used texels outwards so that filtering never picks up the gaps."""
    img, have = img * used[..., None], used.astype(float)
    out, known = img.copy(), used.copy()
    for s in sigmas:
        w = gaussian_filter(have, s)
        b = np.stack([gaussian_filter(img[..., k], s) for k in range(img.shape[2])], -1) / np.maximum(w, 1e-6)[..., None]
        new = ~known & (w > 0.004)
        out[new], known[new] = b[new], True
    return out


def blur(img, used, sigma):
    w = np.maximum(gaussian_filter(used.astype(float), sigma), 1e-5)
    if img.ndim == 2:
        return gaussian_filter(img * used, sigma) / w
    return np.stack([gaussian_filter(img[..., k] * used, sigma) / w for k in range(img.shape[2])], -1)


def noise(p, freq, seed, octaves=3):
    """Smooth value noise in [-1, 1] at 3D points."""
    if p.ndim == 3:  # a texture: skip the empty texels
        used, out = p.any(-1), np.zeros(p.shape[:-1], np.float32)
        out[used] = noise(p[used], freq, seed, octaves)
        return out
    r, out, amp = np.random.default_rng(seed), np.zeros(p.shape[:-1], np.float32), 1.0
    for _ in range(octaves):
        table = r.uniform(-1, 1, (64, 64, 64)).astype(np.float32)
        q = (p * freq + r.uniform(0, 64, 3)).astype(np.float32)
        i = np.floor(q).astype(int)
        f = q - i
        f = f * f * (3 - 2 * f)
        v = 0
        for c in np.ndindex(2, 2, 2):
            w = np.prod([f[..., k] if c[k] else 1 - f[..., k] for k in range(3)], 0)
            v = v + w * table[tuple((i[..., k] + c[k]) % 64 for k in range(3))]
        out, amp, freq = out + amp * v, amp * 0.5, freq * 2
    return out


def normal_map(height, pos, used, strength=1.0):
    """Tangent-space normals of a height field in metres, using the true size of each texel."""
    du = np.maximum(np.linalg.norm(np.gradient(pos, axis=1), axis=-1), 1e-5)
    dv = np.maximum(np.linalg.norm(np.gradient(pos, axis=0), axis=-1), 1e-5)
    sane = used & (du < 0.004) & (dv < 0.004)
    size = blur(np.stack([du, dv], -1), sane, 6)
    gx, gy = np.gradient(height, axis=1) / np.maximum(size[..., 0], 1e-5), np.gradient(height, axis=0) / np.maximum(size[..., 1], 1e-5)
    edge = gaussian_filter(sane.astype(float), 2) > 0.97
    n = np.stack([-gx * strength * edge, gy * strength * edge, np.ones_like(gx)], -1)
    n[..., :2] = np.clip(n[..., :2], -1.2, 1.2)
    return unit(n) * 0.5 + 0.5


def image(g, i):
    return np.asarray(Image.open(io.BytesIO(g.views[g.j["images"][i]["bufferView"]])).convert("RGB"), float) / 255


def jpeg(img, quality, size=None):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8))
    if size:
        im = im.resize((size, size), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality, optimize=True, subsampling=0 if quality > 88 else 2)
    return b.getvalue()


def add_texture(g, data):
    g.j["images"].append({"bufferView": g.view(data), "mimeType": "image/jpeg"})
    g.j["textures"].append({"source": len(g.j["images"]) - 1, "sampler": 0})
    return len(g.j["textures"]) - 1


def merge(*s):
    m = object.__new__(Surface)
    off = np.cumsum([0] + [len(x.P) for x in s])
    for k in ("P", "N", "UV"):
        setattr(m, k, np.concatenate([getattr(x, k) for x in s]))
    m.I = np.concatenate([x.I + o for x, o in zip(s, off)])
    return m


def skin_maps(g, face, skin, at):
    img = image(g, 0)
    size = len(img)
    pos, nor, used = bake(merge(face, skin), size, *(np.concatenate([getattr(face, k), getattr(skin, k)]) for k in ("P", "N")))
    y, ax = pos[..., 1], np.abs(pos[..., 0])
    lum = img @ [0.3, 0.59, 0.11]
    head = used & (y > 1.44) & (ax < 0.1)
    plain = used & (lum > 0.26) & (img[..., 0] > img[..., 2] * 1.35)

    # Light and shade that were painted in move with the arm: keep the detail, even out the rest.
    wrist = np.minimum(np.linalg.norm(pos - at["r_wrist"], axis=-1), np.linalg.norm(pos - at["l_wrist"], axis=-1))
    hand = smoothstep(0.03, -0.02, y - at["r_wrist"][1]) * (ax > 0.4)
    arm = used & ~head & (ax > 0.14) & (y > 0.9)
    tone = np.median(img[arm & plain], axis=0)
    neck_tone = np.median(img[head & plain & (y < 1.52)], axis=0)
    tone = 0.5 * tone + 0.5 * neck_tone
    low = blur(img, arm & (lum > 0.12), 7) * (1 - hand[..., None]) + blur(img, plain, 20) * hand[..., None]
    keep = 0.05 + 0.33 * hand
    even = tone + (low - tone) * keep[..., None]
    out = np.where(arm[..., None], img * even / np.maximum(low, 0.03), img)
    # Palms and finger pads stay a little lighter, as on real hands.
    broad = blur(img, head & plain, 90)
    face_even = broad * 0.72 + np.median(img[head & plain], axis=0) * 0.28
    soft = head & plain
    mask = gaussian_filter(soft.astype(float), 6)[..., None] * head[..., None]
    out = out * (1 - mask) + mask * out * face_even / np.maximum(broad, 0.03)
    # Less orange.
    grey = (out @ [0.3, 0.59, 0.11])[..., None]
    skinlike = gaussian_filter((plain | arm).astype(float), 3)[..., None]
    out = out + skinlike * (grey - out) * 0.13
    # Whites of the eyes that are painted around the eyeballs.
    for s in (-1, 1):
        d = np.linalg.norm(pos - [s * 0.0324, 1.6256, 0.116], axis=-1)
        sat = img.max(-1) - img.min(-1)
        white = head & (d < 0.024) & (lum > 0.5) & (sat < 0.2)
        w = gaussian_filter(white.astype(float), 1.5)[..., None]
        out = out * (1 - w) + w * out * np.array([0.74, 0.69, 0.66])
    out = np.where(used[..., None], out, 0)

    # Relief: what is painted darker than its surroundings lies lower, plus pores and fine lines.
    l2 = np.log(np.maximum(out @ [0.3, 0.59, 0.11], 0.02))
    fine = np.clip(l2 - blur(l2, used, 5), -0.35, 0.35)
    wide = np.clip(blur(l2, used, 2.2) - blur(l2, used, 14), -0.3, 0.3)
    hair = 1 - gaussian_filter(plain.astype(float), 3)
    lips = head & (np.abs(y - 1.565) < 0.018) & (ax < 0.03) & (pos[..., 2] > 0.11)
    pores = noise(pos, 900, 3, 2) * np.where(head, 0.000028, 0.00003) + noise(pos, 2100, 5, 1) * 0.000016
    height = 0.00038 * fine * np.where(head, 0.7, 1.15) + 0.00085 * wide * np.where(head, 0.15, 1.0) * (1 - 0.8 * hair) + pores * (1 - hair)
    normals = normal_map(height, pos, used)

    rough = 0.60 + 0.05 * noise(pos, 60, 9, 2) + 0.9 * np.clip(-fine, -0.05, 0.12)
    front = head * smoothstep(0.09, 0.14, pos[..., 2])
    tzone = front * np.exp(-((pos[..., 0] / 0.017) ** 2)) * smoothstep(1.53, 1.6, y)
    cheek = front * np.exp(-(((ax - 0.045) / 0.02) ** 2) - ((y - 1.60) / 0.02) ** 2)
    rough = rough - 0.13 * tzone - 0.09 * cheek - 0.20 * gaussian_filter(lips.astype(float), 4)
    rough = np.where(arm, rough - 0.05, rough) + 0.18 * hair * head
    orm = np.stack([np.ones_like(rough), np.clip(rough, 0.28, 0.95), np.zeros_like(rough)], -1)
    return fill(out, used), fill(normals, used), fill(orm, used)


def tuck_inner_edges(g, cloth):
    """Moves the inside of the folded edges away from the outside, which it pierced in places."""
    p = cloth.P.copy()
    near = openings(cloth).query(p)[0] < 0.009
    for s in (-1, 1):
        sleeve = near & (p[:, 0] * s > 0.15)
        centre = p[sleeve].mean(0)
        inside = sleeve & (((p - centre) * cloth.N).sum(1) < -0.005)
        # Nothing moves at the fold itself, where inside and outside share an edge.
        gap = cKDTree(cloth.P[sleeve & ~inside]).query(cloth.P[inside])[0]
        p[inside] += cloth.N[inside] * np.minimum(0.0018, 0.5 * gap)[:, None]
    a = g.mesh("outfit")["attributes"]
    a["POSITION"] = g.add(p, "VEC3", FLOAT, target=34962, minmax=True)


#: Width of the collar and cuff bands, from the hidden edge of the cloth.
HEM_M = 0.017


def directions(s):
    """Unit surface directions of increasing u and v at every vertex."""
    e1, e2 = s.T[:, 1] - s.T[:, 0], s.T[:, 2] - s.T[:, 0]
    a, b = s.UV[s.I[:, 1]] - s.UV[s.I[:, 0]], s.UV[s.I[:, 2]] - s.UV[s.I[:, 0]]
    det = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    det = np.where(np.abs(det) < 1e-12, 1, det)[:, None]
    out = []
    for t in ((e1 * b[:, 1:] - e2 * a[:, 1:]) / det, (e2 * a[:, :1] - e1 * b[:, :1]) / det):
        sums = np.zeros_like(s.P)
        for k in range(3):
            np.add.at(sums, s.I[:, k], unit(t))
        out.append(unit(sums))
    return out


def folds(p, edges):
    if p.ndim == 3:  # a texture: skip the empty texels
        used, out = p.any(-1), np.zeros(p.shape[:-1])
        out[used] = folds(p[used], edges)
        return out
    """Height (m) of the folds of a fitted T-shirt, tucked in at the waist."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    ax = np.abs(x)
    warp = np.stack([noise(p, 7, 21, 2), noise(p, 7, 22, 2), noise(p, 7, 23, 2)], -1) * 0.018
    q = p + warp

    def creases(stretch, seed, sharp=1.6):
        n = noise(q * stretch, 1.0, seed, 2)
        return (1 - np.abs(np.clip(n * 1.5, -1, 1))) ** sharp

    tuck = smoothstep(1.17, 1.02, y) * creases(np.array([26.0, 6.0, 26.0]), 31)
    side = smoothstep(0.06, 0.15, ax) * smoothstep(1.02, 1.08, y) * smoothstep(1.24, 1.14, y) * (ax < 0.18)
    waist = side * creases(np.array([9.0, 34.0, 9.0]), 32)
    # from the armpit towards the chest
    ox, oy = ax - 0.165, y - 1.345
    r = np.hypot(ox, oy)
    angle = np.arctan2(oy, -ox)
    fan = np.stack([angle * 1.5, r * 9.0, np.sign(x) * 3.0 + z * 9.0], -1)
    pit = np.exp(-((r / 0.07) ** 2)) * smoothstep(0.012, 0.05, r) * (ax < 0.18) * (1 - np.abs(np.clip(noise(fan, 1.0, 33, 2) * 1.6, -1, 1))) ** 1.5
    sleeve = smoothstep(0.17, 0.21, ax) * creases(np.array([15.0, 15.0, 22.0]) , 34)
    chest = smoothstep(1.2, 1.3, y) * (ax < 0.17) * noise(q * [9, 5, 9], 1.0, 35, 2) * 0.35
    # collar and cuffs: a band of doubled cloth, stitched down along its inner side
    d = edges.query(p, workers=-1)[0]
    band = 1 - smoothstep(HEM_M, HEM_M + 0.0012, d)
    stitch = np.exp(-(((d - HEM_M + 0.0022) / 0.0006) ** 2))
    calm = smoothstep(HEM_M, HEM_M + 0.02, d)
    return calm * (0.0036 * tuck + 0.0026 * waist + 0.0020 * pit + 0.0022 * sleeve + 0.0022 * chest) + 0.0007 * band - 0.0003 * stitch


def outfit_maps(g, cloth):
    img = image(g, 1)
    size = len(img)
    pos, du, dv, used = bake(cloth, size, cloth.P, *directions(cloth))
    v, u = np.mgrid[0:size, 0:size] / size
    lum = img @ [0.3, 0.59, 0.11]
    shirt = used & (u < 0.5) & (v < 0.5)
    trousers = used & (u >= 0.5) & (v < 0.5)
    hair = used & (v >= 0.5) & (pos[..., 1] > 1.4)
    shoes = used & (pos[..., 1] < 0.2) & ~trousers

    out = img.copy()
    # The shirt had seams and specks painted on in the wrong places: one clean, slightly warm cloth.
    ivory = np.array([0.815, 0.803, 0.785])
    edges = openings(cloth)
    pos_shirt = np.where(shirt[..., None], pos, 0)
    h = folds(pos_shirt, edges)
    grain = noise(pos, 700, 41, 2)
    valley = np.clip((blur(h, shirt, 14) - h) / 0.0016, 0, 1)
    out[shirt] = (ivory * (1 + 0.012 * grain[..., None]) * (1 - 0.05 * valley[..., None]))[shirt]
    out[hair] *= np.array([0.92, 0.88, 0.86])

    l2 = np.log(np.maximum(lum, 0.015))
    detail = np.clip(l2 - blur(l2, used, 10), -0.6, 0.6)
    height = np.where(shirt, h + 0.00003 * grain, 0)
    height = np.where(trousers, 0.0011 * blur(detail, used, 1.5) + 0.000025 * grain, height)
    height = np.where(hair, 0.00016 * np.clip(l2 - blur(l2, used, 5), -0.5, 0.5), height)
    normals = normal_map(height, pos, used)
    # The folds cross the seams of the layout, so their slope comes from the fold function itself.
    step = 0.0004
    slope = [(folds(np.where(shirt[..., None], pos + step * d, 0), edges) - h) / step for d in (du, dv)]
    n = unit(np.stack([-slope[0], slope[1], np.ones_like(h)], -1)) * 0.5 + 0.5
    normals[shirt] = n[shirt]
    rough = np.where(shirt, 0.88, 0.82)
    rough = np.where(hair, 0.66, rough)
    rough = np.where(shoes, 0.55, rough)
    orm = np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], -1)
    cloth_side = (u < 0.5) & (v < 0.5)
    colour = np.where(cloth_side[..., None], fill(out, shirt), np.where(used[..., None], out, img))
    return colour, fill(normals, used), fill(orm, used)


def main(src, dst):
    g = Glb(src)
    at = joints(g)
    face, skin, cloth, eyes = (Surface(g, n) for n in ("face", "skin", "outfit", "eyes"))
    mats = {m["name"]: m for m in g.j["materials"]}

    with ProcessPoolExecutor(2) as pool:
        jobs = pool.submit(skin_maps, g, face, skin, at), pool.submit(outfit_maps, g, cloth)
        maps = [j.result() for j in jobs]
    for name, k, (colour, normals, orm) in (("skin", 0, maps[0]), ("outfit", 1, maps[1])):
        g.views[g.j["images"][k]["bufferView"]] = jpeg(colour, 90 if k == 0 else 86)
        m = mats[name]
        m["normalTexture"] = {"index": add_texture(g, jpeg(normals, 88, 2048 if k == 0 else 1024))}
        m["pbrMetallicRoughness"].update(roughnessFactor=1, metallicRoughnessTexture={"index": add_texture(g, jpeg(orm, 80, 512))})
    # The upper lid shades the eyeball.
    p = g.mesh("eyes")
    shade = np.ones((len(eyes.P), 4))
    for s in (-1, 1):
        mine = np.sign(eyes.P[:, 0]) == s
        c = eyes.P[mine]
        dy = c[:, 1] - 1.6256
        side = np.abs(c[:, 0] - s * 0.0324)
        shade[mine, :3] = (1 - 0.62 * smoothstep(0.0005, 0.0075, dy) - 0.34 * smoothstep(0.006, 0.0125, side))[:, None].clip(0.25, 1)
    p["attributes"]["COLOR_0"] = g.add(np.round(shade * 255), "VEC4", U8, True, 34962)

    tuck_inner_edges(g, cloth)
    nails(g, skin, at)
    lashes(g, face, eyes)
    g.save(dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
