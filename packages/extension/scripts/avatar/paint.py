"""Textures of woman-b that depend on its shape: hands and arms (stage 2).

Everything is placed from the joints and the surface itself, in metres: creases where the joints fold, lines of
the palm, wrinkles and darker skin on the knuckles, tendons and veins on the back of the hand. The colour holds
no light or shade; the darkness between fingers goes to the occlusion channel, which only dims ambient light.
"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree

from polish import bake, blur, joints, noise, normal_map, smoothstep, unit

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
LUMA = np.array([0.3, 0.59, 0.11])
SIZE, ORM_SIZE = 2048, 1024

#: Lines of the palm: points as (from the index to the little finger, from the wrist to the knuckles), depth, width (m).
PALM_LINES = (
    ([(1.12, 0.74), (0.85, 0.77), (0.58, 0.83), (0.36, 0.93), (0.26, 1.03)], 0.00042, 0.0009),
    ([(-0.16, 0.80), (0.12, 0.77), (0.40, 0.69), (0.68, 0.58), (0.92, 0.45)], 0.00040, 0.0009),
    ([(-0.16, 0.79), (0.08, 0.72), (0.27, 0.56), (0.36, 0.36), (0.36, 0.17), (0.31, 0.04)], 0.00046, 0.0010),
    ([(0.50, 0.14), (0.52, 0.34), (0.49, 0.55), (0.51, 0.74)], 0.00016, 0.0007),
    ([(-0.05, -0.02), (0.30, 0.01), (0.65, 0.00), (1.00, -0.03)], 0.00030, 0.0008),
    ([(-0.02, -0.09), (0.35, -0.07), (0.70, -0.08), (0.98, -0.11)], 0.00020, 0.0008),
)
VEINS = (
    [(0.18, 0.86), (0.25, 0.64), (0.40, 0.46), (0.42, 0.22), (0.34, -0.05), (0.30, -0.45)],
    [(0.62, 0.84), (0.60, 0.66), (0.42, 0.46)],
    [(0.90, 0.80), (0.82, 0.58), (0.86, 0.34), (0.74, 0.10), (0.78, -0.30)],
)


def curve(points, step=0.01):
    """A smooth line through the points (Catmull-Rom)."""
    p = np.array(points, float)
    p = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.arange(0, 1, step)[:, None]
    out = [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        for a, b, c, d in zip(p, p[1:], p[2:], p[3:])
    ]
    return np.concatenate(out)


def together(work, items):
    """Runs `work` on all items at once; numpy and scipy leave Python's lock while they compute."""
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(work, items))


def grow(img, used, sigmas=(1, 2, 4, 8)):
    """Extends the used texels outwards, so that filtering never picks up the gaps."""
    have, img = used.astype(np.float32), (img * used[..., None]).astype(np.float32)
    out, known = img.copy(), used.copy()
    for s in sigmas:
        w, *channels = together(lambda x: gaussian_filter(x, s), [have, *np.moveaxis(img, -1, 0)])
        new = ~known & (w > 0.004)
        out[new], known[new] = np.stack(channels, -1)[new] / w[new][:, None], True
    return out


class Paint:
    """Relief (m), colour factors and roughness of the used texels, in one flat list."""

    def __init__(self, pos):
        self.pos = pos
        self.height, self.rough = np.zeros(len(pos)), np.zeros(len(pos))
        self.colour = np.ones((len(pos), 3))
        self.wobble = np.stack(together(lambda s: noise(pos, 130, s, 2), (61, 62, 63)), -1) * 0.0006
        self.uneven = 0.75 + 0.35 * noise(pos, 150, 71, 2)

    def tint(self, amount, factor):
        """Multiplies the colour by `factor` where `amount` is 1."""
        self.colour *= 1 + np.clip(amount, 0, 1)[:, None] * (np.array(factor) - 1)

    def groove(self, amount, depth, factor=(0.80, 0.70, 0.68)):
        amount = amount * self.uneven
        self.height -= amount * depth
        self.tint(amount * depth / 0.0006, factor)
        self.rough += 0.08 * amount


def finger_details(paint, at, s, f, up, mine):
    """Creases on the inside and wrinkles on the back of one finger."""
    j = [at[f"{s}_{f}{k}"] for k in (1, 2, 3)] + [at[f"{s}_{f}_null"]]
    rows = np.where(mine > 0.02)[0]
    p, mine = paint.pos[rows] + paint.wobble[rows], mine[rows]
    grain = noise(p, 420, 64, 2)
    add = Paint.__new__(Paint)
    add.height, add.rough, add.colour, add.uneven = np.zeros(len(rows)), np.zeros(len(rows)), np.ones((len(rows), 3)), paint.uneven[rows]

    def around(centre, d):
        r = p - centre
        t = r @ d
        q = r - t[:, None] * d
        u = unit(up - (up @ d) * d)
        size = np.maximum(np.linalg.norm(q, axis=1), 1e-6)
        return t, (q @ u) / size, q @ np.cross(d, u)

    folds = [(j[1], unit(j[2] - j[0]), (-0.0010, 0.0009), 0.00042), (j[2], unit(j[3] - j[1]), (-0.0008,), 0.00036)]
    if f != "thumb":  # where the finger meets the palm, about half-way along the first bone
        folds.append((j[0] + 0.50 * (j[1] - j[0]), unit(j[1] - j[0]), (-0.0009, 0.0012), 0.00034))
    for centre, d, lines, depth in folds:
        t, facing, across = around(centre, d)
        inside = smoothstep(0.0, -0.5, facing) * mine
        for k, line in enumerate(lines):
            bow = 0.0016 * (across / 0.008) ** 2 * (1 if k else -0.4)
            add.groove(np.exp(-(((t - line - bow) / 0.00062) ** 2)) * inside, depth * (1 if k == 0 else 0.7))
    for centre, d, length, depth, dark in ((j[1], unit(j[2] - j[0]), 0.0066, 0.00030, 0.90), (j[2], unit(j[3] - j[1]), 0.0034, 0.00019, 0.94)):
        if f == "thumb":  # its skin lies flatter, most of all at the base
            depth, dark = 0.6 * depth, 0.5 + 0.5 * dark
        t, facing, across = around(centre, d)
        back = smoothstep(0.0, 0.55, facing) * mine
        spread = np.exp(-((t / length) ** 2) - (across / 0.0075) ** 2)
        # Wrinkles bend around the knuckle, away from its middle.
        lines = (0.5 + 0.5 * np.cos((t * (1 + 0.4 * (across / 0.008) ** 2) + 0.0007 * grain) * 2 * np.pi / 0.0023)) ** 2.5
        add.height -= back * spread * depth * lines * add.uneven
        add.tint(back * spread, (dark, dark - 0.04, dark - 0.03))
        add.tint(back * spread * lines * depth / 0.00030, (0.88, 0.81, 0.80))
        add.rough += 0.07 * back * spread
    # Fine lines across the back of the whole finger, much longer than they are wide.
    t, facing, across = around(j[1], unit(j[3] - j[0]))
    fine = noise(np.stack([t * 620, across * 90, np.full(len(t), 0.5)], -1), 1, 72, 2)
    add.height += 0.00006 * fine * smoothstep(0.0, 0.5, facing) * mine
    # Pads are a little pinker than the rest of the inside.
    t, facing, _ = around(j[3] + 0.35 * (j[2] - j[3]), unit(j[3] - j[2]))
    add.tint(smoothstep(0.1, -0.6, facing) * mine * np.exp(-((t / 0.009) ** 2)), (1.05, 0.96, 0.96))
    paint.height[rows] += add.height
    paint.rough[rows] += add.rough
    paint.colour[rows] *= add.colour


def hand_details(paint, normal, at, s, palm, hand):
    """Lines of the palm and tendons and veins on its back; returns how much each texel faces the palm side."""
    wrist, knuckle = at[f"{s}_wrist"], at[f"{s}_middle1"]
    along, across = knuckle - wrist, at[f"{s}_pinky1"] - at[f"{s}_index1"]
    back = np.cross(along, across)
    back = unit(back * np.sign(back[1]))  # palms face down in the resting pose
    across = across - (across @ unit(along)) * unit(along)
    origin = wrist + (at[f"{s}_index1"] - knuckle) @ unit(across) * unit(across)
    scale = np.array([np.linalg.norm(across), np.linalg.norm(along)])
    r = paint.pos + paint.wobble - origin
    plane = np.stack([r @ unit(across), r @ unit(along)], -1)
    facing = normal @ back
    inside, outside = smoothstep(-0.05, -0.55, facing) * palm, smoothstep(0.15, 0.6, facing) * palm
    for points, depth, width in PALM_LINES:
        line = curve(points)
        d = cKDTree(line * scale).query(plane, distance_upper_bound=0.004)
        ends = np.clip(np.minimum(d[1], len(line) - d[1]) / (0.12 * len(line)), 0, 1)
        paint.groove(np.where(np.isfinite(d[0]), np.exp(-((np.minimum(d[0], 1) / width) ** 2)), 0) * inside * ends, depth)
    for f in FINGERS[1:]:
        head = np.array([(at[f"{s}_{f}1"] - origin) @ unit(across), (at[f"{s}_{f}1"] - origin) @ unit(along)])
        foot = np.array([0.5 * scale[0] + 0.25 * (head[0] - 0.5 * scale[0]), 0.08 * scale[1]])
        axis = head - foot
        t = np.clip(((plane - foot) @ axis) / (axis @ axis), 0, 1)
        d = np.linalg.norm(plane - foot - t[:, None] * axis, axis=1)
        paint.height += 0.00050 * np.exp(-((d / 0.0024) ** 2)) * outside * smoothstep(0.1, 0.45, t) * smoothstep(1.02, 0.86, t)
        paint.tint(np.exp(-((np.linalg.norm(plane - head, axis=1) / 0.0075) ** 2)) * outside, (0.88, 0.85, 0.86))
    for points in VEINS:
        d = cKDTree(curve(points) * scale).query(plane, distance_upper_bound=0.008)[0]
        vein = np.where(np.isfinite(d), np.exp(-((np.minimum(d, 1) / 0.0021) ** 2)), 0) * outside * np.clip(paint.uneven, 0, 1)
        paint.height += 0.00016 * vein
        paint.tint(vein, (0.975, 0.99, 0.995))
    return smoothstep(0.12, -0.45, facing + 0.10 * noise(paint.pos, 70, 65, 2)) * hand


def paint_arms(g, data, others, look):
    """Repaints hands and arms; `others()` gives colour, relief and ORM of the rest of the skin. Returns all three."""
    mesh = SimpleNamespace(UV=data["skin/uv"], I=data["skin/indices"])
    names, held = data["skin/joint_names"], np.zeros((len(data["skin/position"]), len(data["skin/joint_names"])))
    np.put_along_axis(held, data["skin/joints"], data["skin/weights"], 1)
    share = lambda test: held[:, [test(n) for n in names]].sum(1)  # noqa: E731
    groups = [share(lambda n, s=s, f=f: n.startswith(f"{s}_{f}")) for s in "rl" for f in FINGERS]
    groups += [share(lambda n, s=s: n == f"{s}_wrist" or n[2:] in ("thumb0", "pinky0") and n[0] == s) for s in "rl"]
    groups.append(share(lambda n: "arm" in n or "wrist" in n or n[2:].startswith(FINGERS)))
    pos, nor, own, used = bake(mesh, SIZE, before(data, "skin"), data["skin/normal"], np.stack([*groups, data["skin/occlusion"]], 1))
    used &= own[..., 12] > 0.02
    limb = smoothstep(0.35, 0.65, own[..., 12]) * used
    at = joints(g)

    p, n, part = pos[used], unit(nor[used]), own[used]
    paint = Paint(p)
    lighter = np.zeros(len(p))
    nails, nail_normal = before(data, "nails"), data["nails/normal"]
    for i, s in enumerate("rl"):
        fingers = part[:, 5 * i : 5 * i + 5]
        palm = np.clip(part[:, 10 + i] + 0.6 * fingers.sum(1), 0, 1)
        lighter += hand_details(paint, n, at, s, palm * smoothstep(-0.6, 0.0, (p - at[f"{s}_wrist"]) @ unit(at[f"{s}_middle1"] - at[f"{s}_wrist"]) / 0.05 + 0.9), np.clip(part[:, 10 + i] + fingers.sum(1), 0, 1))
        for k, f in enumerate(FINGERS):
            nail = np.linalg.norm(nails - 0.5 * (at[f"{s}_{f}3"] + at[f"{s}_{f}_null"]), axis=1) < 0.012
            finger_details(paint, at, s, f, unit(nail_normal[nail].mean(0)), fingers[:, k])
        # The point of the elbow: darker, with loose folds.
        e = at[f"{s}_lowarm"]
        out = -unit(unit(at[f"{s}_uparm"] - e) + unit(at[f"{s}_wrist"] - e))
        d = unit(at[f"{s}_wrist"] - at[f"{s}_uparm"])
        tip = np.exp(-((np.linalg.norm(p - e - out * 0.035, axis=1) / 0.026) ** 2))
        ripple = np.abs(np.sin(((p - e) @ d + 3 * paint.wobble[:, 0]) * 2 * np.pi / 0.0085))
        paint.height += tip * 0.00045 * (ripple**0.6 - 0.6)
        paint.tint(tip, (0.88, 0.85, 0.85))
    lighter = np.clip(lighter, 0, 1)

    mottle, red = noise(p, 45, 66, 3), noise(p, 95, 67, 2)
    base = np.array(look.tone) * np.array(look.skin) * np.array([1.0, 0.985, 0.975]) * (1 + lighter[:, None] * (np.array([1.19, 1.24, 1.25]) - 1))
    # Light from all around, as the arms turn: shade between the fingers and where an arm meets the sleeve.
    around = light_of(data, "light/skin", used)[1][used]
    base = base * np.clip(around / np.percentile(around, 80, axis=0), 0.25, 1.05) ** 0.45
    base = base * (1 + 0.022 * mottle[:, None]) * (1 + red[:, None] * np.array([0.012, -0.012, -0.010]))
    freckle = smoothstep(0.78, 1.0, noise(p, 380, 68, 1)) * (1 - lighter)
    paint.tint(freckle * 0.5, (0.90, 0.86, 0.85))
    colour = np.zeros((SIZE, SIZE, 3))
    colour[used] = np.clip(base * paint.colour, 0, 1)

    # Fine skin texture: pores, and on the back of hand and arm the small diamonds between them.
    fine = noise(p, 900, 3, 2) * 0.000034 + noise(p, 2100, 5, 1) * 0.00002
    mesh_lines = np.minimum(np.abs(noise(p, 520, 69, 1)), np.abs(noise(p, 520, 70, 1)))
    fine -= 0.00006 * (1 - lighter) * smoothstep(0.16, 0.0, mesh_lines)
    height = np.zeros((SIZE, SIZE))
    height[used] = paint.height + fine
    relief = normal_map(height, pos, used)
    rough = np.zeros((SIZE, SIZE))
    rough[used] = np.clip(0.52 + 0.05 * lighter + paint.rough + 0.04 * noise(p, 60, 9, 2), 0.35, 0.9)
    open_space = np.ones((SIZE, SIZE))
    open_space[used] = np.clip(part[:, 13], 0, 1) ** 1.35

    m = limb[..., None]
    grown = grow(np.concatenate([colour, relief, np.stack([open_space, rough, np.zeros_like(rough)], -1)], -1), used)
    near = ~used & (gaussian_filter(used.astype(np.float32), 4) > 0.01) & ~shared(data, used)
    maps = []
    face, bumps, rest = others()
    for old, new in ((face, grown[..., :3]), (bumps, grown[..., 3:6])):
        maps.append(old * (1 - m) + new * m)
        maps[-1][near] = new[near]
    step = SIZE // ORM_SIZE
    halve = lambda x: x.reshape(ORM_SIZE, step, ORM_SIZE, step, -1).mean((1, 3))  # noqa: E731
    mine = halve((used | near).astype(float))
    mean = halve(grown[..., 6:] * (used | near)[..., None]) / np.maximum(mine, 1e-6)
    return maps[0], maps[1], rest + (mine > 0.5) * (mean - rest)


def before(data, name):
    """Where the vertices of a mesh are on the body that the textures are painted on."""
    return data.get(f"{name}/canon", data[f"{name}/position"])


def light_of(data, name, used):
    """What Blender traced, at the size of the skin textures: light of the lamps and light from all around.

    Light that enters skin comes out again a little further on, red the furthest: shade gets soft, warm edges.
    """
    out = []
    for image in data[name].astype(np.float32):
        have = image[..., 3] > 0.5
        full = zoom(grow(image[..., :3], have), 2, order=1)
        out.append(np.stack(together(lambda c: blur(full[..., c[0]], used, c[1]), ((0, 7.0), (1, 3.0), (2, 2.0))), -1))
    return out


def shared(data, arms):
    """Texels that other parts of the skin use."""
    out = np.zeros((SIZE, SIZE), bool)
    for name in ("face", "skin"):
        uv = data[f"{name}/uv"]
        tris = data[f"{name}/indices"].reshape(-1, 3)
        x, y = np.moveaxis((uv[tris].mean(1) * SIZE).astype(int).clip(0, SIZE - 1), -1, 0)
        out |= bake(SimpleNamespace(UV=uv, I=tris[~arms[y, x]]), SIZE)[-1]
    return out & ~arms


def resize(img, size):
    from PIL import Image

    return np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).resize((size, size), Image.BICUBIC), float) / 255
