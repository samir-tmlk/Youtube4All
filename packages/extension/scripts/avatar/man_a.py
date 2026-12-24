"""Models `man-a`. Runs inside Blender, like woman_b.py, with the same arguments.

He is made with the stages of `woman-b`, in her body: hands, mouth, eyes and face shapes are worked out there. Only
then does everything take on his shape (`man_shape.py`), on the same skeleton. So signs, expressions and texture
layout stay the same. Vertices remember where they were (`canon`), because his skin is painted in that space too.
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from blender_mesh import from_gltf, smooth_normals, to_gltf  # noqa: E402
from hands import hands_and_arms, positions, smoothstep, triangles  # noqa: E402
from head import CORE, EYE, SECTORS, AROUND, ALONG, Part, add_strip, blur_grid, cap_grid, facing, grid, head, tree_of, unit  # noqa: E402
from woman_b import main  # noqa: E402

rng = np.random.default_rng(23)
#: Eyeballs stay round and where the joints turn them: nothing moves this close to their middle (m).
EYE_STILL, EYE_FREE = 0.0145, 0.026
#: Whether v counts from the upper edge, as in glTF.
UV_FROM_TOP = False
#: The collar moves towards this point, by this much at the back and in front (m).
COLLAR, COLLAR_IN = np.array([0, 1.500, 0.015]), (0.016, 0.027)
#: Room between body and shirt (m): what it has at least, at chest, waist and sleeves, and how much more it may have.
CHEST_ROOM, WAIST_ROOM, SLEEVE_ROOM, MORE_ROOM = 0.005, 0.011, 0.010, 0.008
#: His hair starts this far (rad) in front of the open edge of the face, hers further back.
HAIR_AHEAD = 0.135
#: His hairline: straight over the forehead, a corner at the temple, then down to the ear (m, one side).
HAIRLINE = (
    (0.0, 1.6930, 0.115), (0.015, 1.6930, 0.113), (0.030, 1.6925, 0.106), (0.042, 1.6905, 0.097), (0.0505, 1.6850, 0.089),
    (0.0590, 1.6720, 0.081), (0.0650, 1.6560, 0.073), (0.0690, 1.6410, 0.064), (0.0710, 1.6260, 0.052), (0.0710, 1.6225, 0.040),
)  # fmt: skip
#: His lashes are shorter than hers.
LASHES = 0.55


# --- short hair ----------------------------------------------------------------------------------


def skull(d):
    """Distance of the bare head from CORE in the directions `d`."""
    at = Shape().at.astype(float)
    x, y, z = np.abs(at[:, 0]), at[:, 1], at[:, 2]
    at = at[(y > 1.54) & (x < 0.1) & ~((x > 0.0715) & (np.hypot(y - 1.612, z - 0.022) < 0.040))]  # no ears
    r = np.linalg.norm(at - CORE, axis=1)
    way = (at - CORE) / r[:, None]
    out = np.empty(len(d))
    for i in range(0, len(d), 1000):
        near = d[i : i + 1000] @ way.T
        k = np.argpartition(-near, 8, 1)[:, :8]
        w = 1 / (1e-5 + 1 - np.take_along_axis(near, k, 1))
        out[i : i + 1000] = (r[k] * w).sum(1) / w.sum(1)
    return out


def hairline(scalp, face):
    """Where his hair ends, by direction: `HAIRLINE` in front, further back the line that Scalp found."""
    tree = tree_of(face)
    p = np.array([tree.find_nearest(x)[0] for x in HAIRLINE])
    th, ph = scalp.angles(p)
    # Angles run from the middle of the forehead (pi / 2) to both sides.
    off = np.abs((scalp.ph - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi)
    side = np.abs((ph - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi)
    o = np.argsort(side)
    mine = np.interp(off, side[o], th[o])
    edge = np.where(off < side.max(), np.maximum(mine, scalp.edge * (off > side[o][-2])), scalp.edge)
    k = np.exp(-0.5 * (np.arange(-8, 9) / 2.5) ** 2)
    edge = np.convolve(np.concatenate([edge[-8:], edge, edge[:8]]), k / k.sum(), "valid")
    print("HEAD hairline", ", ".join(f"{a:.2f}:{b:.2f}" for a, b in zip(side[o], th[o])))
    return edge + np.convolve(rng.normal(0, 0.006, len(edge) + 2), [0.25, 0.5, 0.25], "valid") * (off < side.max())


def short_hair(cap, face, keep):
    """Short curly hair: close at the sides, fuller on top."""
    scalp, face, ph, v, edge, th, r, run = cap_grid(cap, face, HAIR_AHEAD, 0.002, hairline)
    # Short hair shows the shape of the skull, so it stands on that and not on the hairdo of woman-a.
    d = scalp.direction(th, np.broadcast_to(ph, th.shape))
    bare = blur_grid(skull(d[:, :-1].reshape(-1, 3)).reshape(r.shape), 2)
    skin = scalp.radius(th[:, :-1], np.broadcast_to(ph[:-1], r.shape), tree_of(face))
    print(f"HEAD hair of woman-a is {np.median(r - bare) * 1000:.1f} mm above the skull, {np.abs(r - bare).max() * 1000:.1f} at most")
    r = np.where(np.isfinite(skin), np.maximum(bare, np.nan_to_num(skin)), bare)
    r[1:] = blur_grid(r, 1)[1:]
    r = np.where(np.isfinite(skin), np.maximum(r, np.nan_to_num(skin)), r)
    r = np.concatenate([r, r[:, :1]], 1)
    y = (CORE + d * r[..., None])[..., 1]
    lumps = sum(np.sin(d @ (unit(rng.standard_normal(3)) * f) + rng.uniform(0, 6)) for f in (9, 14, 23, 31) for _ in range(3)) / 6
    top = smoothstep(1.668, 1.728, y)
    thick = 0.0030 * smoothstep(0.0, 0.012, run) + 0.0100 * top * smoothstep(0.000, 0.026, run)
    r = r - 0.0005 * smoothstep(0.0025, 0.0, run) + thick * (1 + 0.12 * lumps)
    p = CORE + d * r[..., None]
    part, wide = Part(), AROUND // SECTORS
    for k in range(SECTORS):
        q = p[:, k * wide : (k + 1) * wide + 1].reshape(-1, 3)
        uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, wide + 1)[None], v[:, None]), -1).reshape(-1, 2)
        part.add(q, facing(q, grid(ALONG, wide + 1), q - CORE), uv=uv)
    scalp.tree = tree_of((np.concatenate(part.p), np.concatenate(part.f)))
    solid = part.build("hair", "hair")

    # Curls that stand off the surface: small cards that lean in all directions, most of them on top.
    loose, turned = Part(), []
    count = 0
    while count < 2100:
        o = unit(rng.standard_normal(3))
        at, turn = (x[0] for x in scalp.angles((CORE + o)[None]))
        back = (scalp.hairline(turn) - at) * 0.095
        if back < 0.0025:
            continue
        rad = scalp.radius(np.array([at]), np.array([turn]))[0]
        c = CORE + o * rad
        high = smoothstep(1.675, 1.725, c[1])
        if rng.uniform() > 0.30 + 0.70 * high or not keep(c):
            continue
        size = (0.0024 + 0.0024 * high) * (0.55 + 0.45 * smoothstep(0.002, 0.014, back)) * rng.uniform(0.8, 1.2)
        lean = unit(o + 0.9 * unit(rng.standard_normal(3)))
        x = unit(np.cross(lean, rng.standard_normal(3)))
        w = np.cross(lean, x)
        c = c + o * size * rng.uniform(0.05, 0.40)
        add_strip(loose, turned, np.stack([c - w * size, c + w * size]), x, 2 * size, 4 + count % 4, np.stack([unit(o + 0.4 * lean)] * 2), rng.uniform(0.7, 1.15))
        count += 1
    # Along the hairline they lie on the skin and get smaller to the front, so that hair does not end in a line.
    for i in range(640):
        turn = np.pi / 2 + rng.uniform(-1.62, 1.62)
        back = 0.0075 * rng.uniform(-0.18, 1.0)
        at = scalp.hairline(turn) - back / 0.095
        rad = scalp.radius(np.array([at]), np.array([turn]))[0]
        o = scalp.direction(at, turn)
        c = CORE + o * (rad + 0.0006 + 0.0008 * rng.uniform())
        if not keep(c):
            continue
        x = unit(np.cross(o, rng.standard_normal(3)))
        w = unit(np.cross(o, x) + 0.45 * o)
        size = rng.uniform(0.0016, 0.0024) * (0.7 + 0.5 * smoothstep(0.0, 0.006, back))
        add_strip(loose, turned, np.stack([c - w * size * 0.6, c + w * size]), x, 2 * size, 4 + i % 4, np.stack([o] * 2), rng.uniform(0.7, 1.1))
    return solid, loose.build("strands", "strands", normals=np.concatenate(turned))


# --- his shape -----------------------------------------------------------------------------------


class Shape:
    """The difference between her surface and his, for any point near it."""

    def __init__(self):
        z = np.load(Path(__file__).with_name("man_shape.bin"))
        self.at, self.move = z["at"].astype(np.float32), z["move"].astype(np.float32)
        self.normal = z["normal"].astype(np.float32) / 127
        self.now = self.at + self.move

    def near(self, p, at, k):
        """The `k` closest samples of every point, and smooth weights for them."""
        p, index, weight = p.astype(np.float32), [], []
        for part in np.array_split(p, max(1, len(p) // 1500)):
            d = np.maximum((part**2).sum(1)[:, None] + (at**2).sum(1)[None] - 2 * part @ at.T, 0)
            i = np.argpartition(d, k, 1)[:, : k + 1]
            d = np.sqrt(np.maximum(((at[i] - part[:, None]) ** 2).sum(-1), 0))
            w = np.maximum(1 - d / np.maximum(d.max(1, keepdims=True), 1e-9), 0) ** 1.5
            index.append(i), weight.append(w / w.sum(1, keepdims=True))
        return np.concatenate(index), np.concatenate(weight)

    def __call__(self, p, k=14):
        i, w = self.near(p, self.at, k)
        d = (self.move[i] * w[..., None]).sum(1).astype(float)
        far = np.linalg.norm(p * [1, 1, 1] - EYE * np.stack([np.where(p[:, 0] < 0, -1, 1), np.ones(len(p)), np.ones(len(p))], 1), axis=1)
        return d * smoothstep(EYE_STILL, EYE_FREE, far)[:, None]

    def room(self, p):
        """Distance of points from his body, and the direction away from it."""
        i, w = self.near(p, self.now, 24)
        n = unit((self.normal[i] * w[..., None]).sum(1).astype(float))
        return ((p - (self.now[i] * w[..., None]).sum(1)) * n).sum(1), n


def dress(shape, p, d, edge):
    """Where the clothes go: along with the body, but never into it and not tighter than cloth hangs."""
    q = p + d
    edge = edge * smoothstep(0.0, 0.05, p[:, 2])  # only in front, where hands come close to it
    shirt = (q[:, 1] > 0.965) & (q[:, 1] < 1.52)
    for _ in range(3):
        room, n = shape.room(q)
        waist = smoothstep(1.27, 1.14, q[:, 1])
        sleeve = smoothstep(0.17, 0.21, np.abs(q[:, 0]))
        least = np.where(shirt, CHEST_ROOM + (WAIST_ROOM - CHEST_ROOM) * waist + (SLEEVE_ROOM - CHEST_ROOM) * sleeve, 0.0035) * (1 - 0.6 * edge)
        chest = smoothstep(1.27, 1.33, q[:, 1]) * smoothstep(0.02, 0.06, q[:, 2])  # hands pass close to it
        most = np.where(shirt & (np.abs(q[:, 0]) < 0.16), least + MORE_ROOM * (1 - 0.9 * np.maximum(edge, chest)), 1.0)
        held = smoothstep(1.07, 1.13, p[:, 1])  # the hem is tucked in: shirt and trousers move together there
        q += n * (np.clip(room, least, most) - room)[:, None] * 0.8 * held[:, None]
    return q - p


def shirt_of(me):
    """Which vertices belong to the shirt: it has the first quarter of the texture."""
    uv, vertex = np.empty(len(me.loops) * 2, np.float32), np.empty(len(me.loops), np.int32)
    me.uv_layers.active.uv.foreach_get("vector", uv), me.loops.foreach_get("vertex_index", vertex)
    uv, out = uv.reshape(-1, 2), np.zeros(len(me.vertices), bool)
    out[vertex] = (uv[:, 0] < 0.5) & ((uv[:, 1] if UV_FROM_TOP else 1 - uv[:, 1]) < 0.5)
    return out


def crew_neck(p, tris, shirt):
    """Closes the wide collar of woman-a around the neck: how vertices move, and how close they are to its edge."""
    weld = np.unique(p.round(5), axis=0, return_inverse=True)[1].reshape(-1)
    t = weld[tris[shirt[tris].all(1)]]
    sides = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    pairs, uses = np.unique(sides, axis=0, return_counts=True)
    place = np.zeros((weld.max() + 1, 3))
    place[weld] = p
    rim = place[np.unique(pairs[uses == 1])]
    rim = rim[(np.abs(rim[:, 0]) < 0.12) & (rim[:, 1] > 1.36)]
    print(f"SHAPE collar: {len(rim)} points, {np.ptp(rim[:, 0]) * 1000:.0f} mm wide, y {rim[:, 1].min():.3f} to {rim[:, 1].max():.3f}")
    gap = np.array([np.linalg.norm(rim - x, axis=1).min() for x in p])
    front = smoothstep(0.02, 0.09, p[:, 2])
    goal = unit(COLLAR - p) * (COLLAR_IN[0] + (COLLAR_IN[1] - COLLAR_IN[0]) * front)[:, None]
    return goal * (smoothstep(0.058, 0.010, gap) * shirt)[:, None], smoothstep(0.045, 0.022, gap) * shirt


def even(d, tris, weld, times):
    """Averages moves over neighbours."""
    e = np.unique(np.sort(np.concatenate([weld[tris[:, [0, 1]]], weld[tris[:, [1, 2]]], weld[tris[:, [2, 0]]]]), 1), axis=0)
    m = np.zeros((weld.max() + 1, 3))
    m[weld] = d
    uses = np.maximum(np.bincount(e.reshape(-1), minlength=len(m)), 1)[:, None]
    for _ in range(times):
        s = np.zeros_like(m)
        np.add.at(s, e[:, 0], m[e[:, 1]]), np.add.at(s, e[:, 1], m[e[:, 0]])
        m = 0.5 * m + 0.5 * s / uses
    return m[weld]


def vertex_normals(me):
    exact = me.attributes.get("exact_normal")
    if exact:
        out = np.empty(len(me.vertices) * 3, np.float32)
        exact.data.foreach_get("vector", out)
        return to_gltf(out.reshape(-1, 3).astype(float))
    corner, vertex = np.empty(len(me.loops) * 3, np.float32), np.empty(len(me.loops), np.int32)
    me.corner_normals.foreach_get("vector", corner), me.loops.foreach_get("vertex_index", vertex)
    out = np.zeros((len(me.vertices), 3))
    out[vertex] = corner.reshape(-1, 3)
    return to_gltf(out)


def reshape(meshes, _poses):
    """Moves every mesh from her shape into his. Eyes stay; face shapes move as far as before."""
    shape = Shape()
    old, new = {}, {}
    for name, obj in meshes.items():
        p = old[name] = to_gltf(positions(obj.data)).astype(float)
        d = np.zeros_like(p) if name == "eyes" else shape(p)
        if name in ("teeth", "tongue"):  # the edge of the mouth goes with the lips, everything behind it in one piece
            lips = tree_of((old["face"], triangles(meshes["face"].data)))
            deep = np.array([lips.find_nearest(x)[3] for x in p])
            front = (old["face"][:, 2] > 0.115) & (np.abs(old["face"][:, 0]) < 0.02) & (np.abs(old["face"][:, 1] - 1.556) < 0.012)
            whole = shape(old["face"][front]).mean(0)
            d = whole + (d - whole) * smoothstep(0.006, 0.0005, deep)[:, None]
        if name == "outfit":
            shirt = shirt_of(obj.data)
            tris = triangles(obj.data)
            weld = np.unique(p.round(5), axis=0, return_inverse=True)[1].reshape(-1)
            pull, edge = crew_neck(p, tris, shirt)
            d[shirt] = dress(shape, p[shirt], (d + pull)[shirt], edge[shirt])
            d = even(d, tris, weld, 6)
            # The collar has a lining: both layers move together, or one would show through the other.
            near = np.where(edge > 0)[0]
            space = np.linalg.norm(p[near][:, None] - p[near][None], axis=2)
            w = np.exp(-((space / 0.006) ** 2))
            d[near] += edge[near][:, None] * (w @ d[near] / w.sum(1, keepdims=True) - d[near])
            # The shirt is tucked in: at the waistband it stays behind the trousers.
            tucked = shirt * smoothstep(1.078, 1.066, p[:, 1])
            d -= 0.004 * tucked[:, None] * unit(p * [1, 0, 1])
        new[name] = p + d
    face = tree_of((old["face"], triangles(meshes["face"].data)))
    roots = np.array([face.find_nearest(x)[0] for x in old["lashes"]])
    new["lashes"] = new["lashes"] - (1 - LASHES) * (old["lashes"] - roots)

    for group in (("face", "skin"), *((n,) for n in meshes if n not in ("face", "skin", "eyes"))):
        first = np.cumsum([0, *(len(old[n]) for n in group)])
        tris = np.concatenate([triangles(meshes[n].data) + at for n, at in zip(group, first)])
        a, b = (np.concatenate([x[n] for n in group]) for x in (old, new))
        weld = np.unique(a.round(5), axis=0, return_inverse=True)[1].reshape(-1)
        turn = smooth_normals(b, tris, weld) - smooth_normals(a, tris, weld)
        for n, at in zip(group, first):
            me = meshes[n].data
            normal = unit(vertex_normals(me) + turn[at : at + len(old[n])])
            attribute = me.attributes.get("exact_normal") or me.attributes.new("exact_normal", "FLOAT_VECTOR", "POINT")
            attribute.data.foreach_set("vector", from_gltf(normal).astype(np.float32).reshape(-1))
    for name, obj in meshes.items():
        me, d = obj.data, from_gltf(new[name] - old[name]).astype(np.float32)
        me.attributes.new("canon", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", from_gltf(old[name]).astype(np.float32).reshape(-1))
        for block in me.shape_keys.key_blocks if me.shape_keys else []:
            co = np.empty(len(d) * 3, np.float32)
            block.data.foreach_get("co", co)
            block.data.foreach_set("co", (co.reshape(-1, 3) + d).reshape(-1))
        me.vertices.foreach_set("co", from_gltf(new[name]).astype(np.float32).reshape(-1))
        me.update()
    print("SHAPE " + ", ".join(f"{n} {np.linalg.norm(new[n] - old[n], axis=1).max() * 1000:.1f}" for n in meshes) + " mm at most")


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1 :], stages=(hands_and_arms, partial(head, make_hair=short_hair), reshape))
