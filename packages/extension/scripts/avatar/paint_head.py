"""Textures and materials of the head of woman-b: skin of face and neck, lips, eyes, mouth and hair.

The skin is the face texture of woman-a with better light in it. Eyes and hair are drawn from nothing.
"""

import io
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from paint import LUMA, ORM_SIZE, SIZE, before, grow, light_of, resize
from paint_man import ahead, finish
import paint_man
from polish import add_texture, bake, blur, image, jpeg, noise, normal_map, smoothstep, unit

#: Edge of the lips, in mm: distance from the middle, height above the ground.
LIP_TOP = ((0, 1566.0), (3, 1566.7), (6, 1567.1), (9, 1566.8), (13, 1565.4), (17, 1563.5), (21, 1561.2), (25, 1558.8), (28, 1556.9), (30, 1555.8))
LIP_LOW = ((0, 1541.4), (5, 1541.6), (10, 1542.4), (15, 1544.3), (19, 1546.9), (23, 1550.4), (26, 1553.4), (28, 1555.2), (30, 1555.8))
LIP_WET = np.array([0.60, 0.335, 0.298])
#: Middle of the brows: distance from the middle of the face, height above the ground (m).
BROW = (0.013, 0.020, 0.034, 0.045, 0.053, 0.060), (1.6385, 1.6425, 1.6470, 1.6490, 1.6455, 1.6380)
HAIR = np.array([0.205, 0.165, 0.150])
EYES = np.array([[-0.0324, 1.6256, 0.1050], [0.0324, 1.6256, 0.1050]])


def blob(p, x, y, sx, sy):
    """A soft spot on both sides of the face, seen from the front."""
    return np.exp(-(((np.abs(p[:, 0]) - x) / sx) ** 2) - ((p[:, 1] - y) / sy) ** 2)


def lips(p):
    """1 on the lips, and the distance (m) inside their edge."""
    x = np.abs(p[:, 0]) * 1000
    top, low = (np.interp(x, *np.array(line).T) for line in (LIP_TOP, LIP_LOW))
    inside = np.minimum(top - p[:, 1] * 1000, p[:, 1] * 1000 - low) / 1000
    inside = np.where(p[:, 2] > 0.095, np.minimum(inside, 0.0295 - x / 1000), -1)
    return smoothstep(-0.0011, 0.0013, inside), inside


def pores(p, seed, spacing=0.00075):
    """Small pits, irregularly spread over the skin: 1 in the middle of one, 0 between them."""
    cell = np.floor(p / spacing)
    keys = np.unique(cell, axis=0)
    r = np.random.default_rng(seed)
    centres = (keys + r.uniform(0.15, 0.85, keys.shape)) * spacing
    size = r.uniform(0.5, 1.15, len(keys))
    d, i = cKDTree(centres).query(p, workers=-1)
    return np.exp(-((d / (0.00019 * size[i])) ** 2)) * size[i]


def paint_face(g, data, look):
    """Finishes everything in the skin textures that belongs to head, neck and chest.

    The skin of woman-a looks like a photograph and stays. Its light, which came from one side, is evened out and
    deepened with the light that Blender traced; pores, roughness and relief are made for the extension's lamps.
    """
    parts, first = [], 0
    for name in ("face", "skin"):
        parts.append((data[f"{name}/uv"], data[f"{name}/indices"].reshape(-1, 3) + first, before(data, name), data[f"{name}/occlusion"]))
        first += len(parts[-1][0])
    uv, tris, p, shade = (np.concatenate(x) for x in zip(*parts))
    is_face = np.arange(first) < len(parts[0][0])
    pos, own, used = bake(SimpleNamespace(UV=uv, I=tris), SIZE, p, np.stack([shade, is_face], 1))
    old = image(g, 0)
    lum = old @ LUMA
    head = used & (pos[..., 1] > 1.25) & (np.abs(pos[..., 0]) < 0.16)

    # Light is what changes slowly over plain skin. Brows, lashes, nostrils and hair are much darker than
    # their surroundings: they do not count as light.
    warm = old[..., 0] > old[..., 2] * 1.25
    height, side, deep = pos[..., 1], np.abs(pos[..., 0]), pos[..., 2]
    arc = np.interp(side, *BROW)
    brow = (np.abs(height - arc) < 0.0065) & (side > 0.012) & (side < 0.062) & (deep > 0.06)
    lid = np.min([np.linalg.norm(pos - c, axis=-1) for c in EYES], axis=0) < 0.0225
    crown = ((height > 1.672 - 0.4 * np.maximum(side - 0.045, 0)) | (deep < 0.062)) & (height > 1.5)
    dark = head & ((lum < 0.15) | ((brow | crown) & ((lum < 0.27) | ~warm)))
    wide = blur(lum, head & ~dark, 45)
    dark |= head & np.where(brow | crown, lum < 0.72 * wide, np.where(lid, lum < 0.45 * wide, lum < 0.68 * blur(lum, head, 9)))
    hairs = gaussian_filter((brow | crown).astype(np.float32) + 0.3 * (lid & ~brow), 5)
    plain = head & ~(gaussian_filter(dark.astype(np.float32), 2.5) > 0.12)
    slow = np.stack([blur(old[..., k], plain, 26) for k in range(3)], -1)
    near_dark = gaussian_filter(dark.astype(np.float32), 5)
    ratio = lum / np.maximum(blur(lum, head, 7), 0.02)

    q, shade, face = pos[head], own[head][:, 0], own[head][:, 1] > 0.5
    ratio, slow, y, z, ax = ratio[head], slow[head], q[:, 1], q[:, 2], np.abs(q[:, 0])
    front = smoothstep(0.03, 0.09, z)
    lip, inside = lips(q)
    lip *= face
    eye = np.min([np.linalg.norm(q - c, axis=1) for c in EYES], axis=0)
    ear = face * smoothstep(0.066, 0.072, ax) * smoothstep(1.575, 1.59, y) * smoothstep(1.655, 1.64, y) * (z < 0.055)
    hairy = np.clip(near_dark[head] * 1.4, 0, 1) * np.clip(hairs[head], 0, 1)

    # The painted light came from one side. Heads turn: both sides get what they have in common.
    some = np.arange(0, len(q), 17)
    other = cKDTree(q[some]).query(q * [-1, 1, 1], workers=-1)
    twin = np.where(other[0][:, None] < 0.004, slow[some][other[1]], slow)
    even = np.sqrt(np.maximum(twin, 0.02) / np.maximum(slow, 0.02)) ** (smoothstep(1.45, 1.52, y) * (1 - 0.6 * hairy))[:, None]
    lamps, sky = (x[head] for x in light_of(data, "light/skin", used))
    traced = lamps * 0.75 + sky * 0.45
    traced = traced / np.median(traced[face & (ax < 0.03) & (y > 1.66) & (y < 1.69) & (z > 0.08)], axis=0)
    deepen = (0.22 + 0.16 * smoothstep(1.53, 1.49, y)) * (1 - 0.7 * hairy) * (1 - 0.6 * lip)
    gain = np.clip(traced, 0.12 + 0.25 * smoothstep(1.50, 1.44, y)[:, None], 1.25) ** deepen[:, None] * np.clip(even, 0.75, 1.33) * 1.03
    colour = old[head] * gain

    def tint(amount, factor):
        colour[:] *= 1 + np.clip(amount, 0, 1)[:, None] * (np.array(factor) - 1)

    # Blood shows where skin is thin; the photograph is a little even there.
    tint(front * blob(q, 0.043, 1.590, 0.019, 0.014) * (1 - hairy), (1.01, 0.985, 0.98))
    tint(front * blob(q, 0.0, 1.592, 0.012, 0.011) * (z > 0.12), (1.02, 0.955, 0.945))
    tint(ear, (1.04, 0.93, 0.91))
    colour *= 1 + noise(q, 95, 67, 2)[:, None] * np.array([0.010, -0.012, -0.010])

    # The painted hair is thin at the temples. It gets denser towards the combed hair, along the same strands.
    rim = before(data, "hair")[np.abs(data["hair/uv"][:, 1] - (1.0 if look.man else 0.62)) < 1e-3]
    far = cKDTree(rim).query(q, workers=-1)[0]
    if look.man:
        far = ahead(q, before(data, "hair"), data["hair/uv"])
    skull = smoothstep(0.0755, 0.0735, ax) * (y > 1.52)
    strand = np.clip(1 - 2.2 * (ratio - 0.92), 0, 1.6)
    dense = 0 * far if look.man else np.clip(smoothstep(0.024, 0.002, far) * (0.35 + 0.65 * strand) + smoothstep(0.007, 0.0, far), 0, 1) * skull
    colour += 0.88 * dense[:, None] * (HAIR * 0.80 * np.clip(ratio, 0.6, 1.3)[:, None] - colour)
    hairy = np.maximum(hairy, dense)

    # The inside of the lips only shows when they part. It was painted black, like a shut mouth.
    fold = noise(np.stack([q[:, 0] * 900, q[:, 1] * 130, z * 130], 1), 1, 81, 2)
    flat = lambda v: _put(np.zeros((SIZE, SIZE)), head, v)  # noqa: E731
    mouth = face * (np.abs(y - 1.5555) < 0.0125) * (ax < 0.0315) * (z > 0.09)
    black = gaussian_filter(flat((lum[head] < 0.17) * mouth), 4)[head] > 0.10
    black |= cKDTree(q[black]).query(q * [-1, 1, 1], distance_upper_bound=0.0005, workers=-1)[0] < 0.0005  # the same on both sides
    wet = np.clip(gaussian_filter(flat(black.astype(float)), 1.5)[head] * 1.15, 0, 1) * mouth
    within = smoothstep(0.55, 1.0, gaussian_filter(flat(black.astype(float)), 9)[head])
    image_now = _put(np.zeros((SIZE, SIZE, 3)), head, colour)
    lips_only = head & (flat(mouth) > 0) & (flat(wet) < 0.02)
    around = np.stack([blur(image_now[..., k], lips_only, 9) for k in range(3)], -1)[head]
    fill = around * (1 - 0.20 * within[:, None]) + within[:, None] * 0.75 * (LIP_WET - around)
    colour += wet[:, None] * (np.clip(fill, 0, 1) - colour)
    lip = np.maximum(lip, wet)
    # Rims of the lids and the pocket around the eyeball.
    socket = smoothstep(0.0174, 0.0163, eye) * face
    white = (old[head][:, 2] > 0.70 * old[head][:, 0]) & (lum[head] > 0.34) & (y < 1.6250) & (eye < 0.0192)  # eye white, painted over the rim
    socket = np.maximum(socket, np.clip(1.6 * gaussian_filter(_put(np.zeros((SIZE, SIZE)), head, white * face), 1.5)[head], 0, 1))
    colour += socket[:, None] * (np.array([0.47, 0.275, 0.230]) - colour)
    above = smoothstep(1.6235, 1.6275, y)
    line = smoothstep(0.0016, 0.0005, cKDTree(before(data, "lashes")).query(q, workers=-1)[0]) * face * (0.20 + (0.20 if look.man else 0.55) * above)
    colour += line[:, None] * (np.array([0.105, 0.062, 0.052]) - colour)

    extra, stubble = 0.0, 0.0
    if look.man:
        gone = gaussian_filter(dark.astype(np.float32), 2)[head] > 0.10
        hairy, extra, stubble = finish(q, colour, lum[head], slow * gain, gone, lip, far, crown[head] * face)
        ratio = np.where(hairs[head] > 0.2, 1, ratio)  # no relief of the hair that is gone
    colour *= np.array(look.skin)

    soft = 1 - np.maximum(np.maximum(hairy, lip), socket)
    pit = pores(q, 5)
    more = 0.45 + 0.75 * front * (blob(q, 0.030, 1.590, 0.025, 0.022) + blob(q, 0, 1.60, 0.014, 0.02) + 0.5 * blob(q, 0, 1.67, 0.05, 0.02))
    colour *= 1 - 0.07 * (pit * more * soft)[:, None]
    ratio = np.where(wet > 0.02, 1, ratio)
    grain = np.clip(ratio, 0.80, 1.15) - 1
    fine = np.clip(np.log(np.maximum(ratio, 0.05)), -0.30, 0.12)
    calm = 1 - 0.35 * front * smoothstep(1.645, 1.665, y)
    calm *= 1 - 0.95 * smoothstep(0.025, 0.021, eye)  # lids are thin and smooth
    height = 0.00026 * fine * soft * calm - 0.000055 * pit * more * soft
    height += (0.000030 * noise(q, 900, 3, 2) + 0.000018 * noise(q, 2100, 5, 1)) * soft * calm
    height += lip * (0.000060 * fold + 0.00026 * grain)
    height += hairy * 0.00022 * np.clip(ratio - 1, -0.6, 0.6) + extra
    # Skin is oily down the middle of the face and on top of the cheeks: that is where it shines.
    oily = np.clip(1.1 * blob(q, 0, 1.605, 0.012, 0.035) + blob(q, 0, 1.68, 0.045, 0.022) + 0.9 * blob(q, 0.043, 1.606, 0.018, 0.012) + 0.6 * blob(q, 0, 1.528, 0.012, 0.010), 0, 1)
    rough = 0.55 + 0.10 * smoothstep(0.045, 0.012, far) + 0.045 * noise(q, 60, 9, 2) + 0.05 * pit * more - 0.17 * front * oily
    rough = rough + lip * ((0.54 if look.man else 0.33) + 0.05 * fold - rough) + 0.32 * hairy + 0.10 * stubble + socket * (0.30 - rough)

    full = lambda v, empty=0.0: _put(np.full((SIZE, SIZE, *v.shape[1:]), empty, float), head, v)  # noqa: E731
    relief = normal_map(full(height), pos, head)
    maps = np.concatenate([full(np.clip(colour, 0, 1)), relief, full(np.stack([np.clip(shade, 0, 1) ** 0.7, np.clip(rough, 0.25, 0.95), 0 * rough], 1))], -1)
    grown = grow(maps, head, (1, 2, 4, 8, 16))
    near = ~used & (gaussian_filter(head.astype(np.float32), 6) > 0.002)
    take = (head | near)[..., None]
    colour = np.where(take, grown[..., :3], old)
    relief = np.where(take, grown[..., 3:6], image(g, 4))
    old = resize(image(g, 5), SIZE)
    orm = np.where(take, grown[..., 6:], np.stack([np.ones_like(lum), old[..., 1], old[..., 2]], -1))
    step = SIZE // ORM_SIZE
    return colour, relief, orm.reshape(ORM_SIZE, step, ORM_SIZE, step, 3).mean((1, 3))


def _put(out, where, values):
    out[where] = values
    return out


# --- eyes ----------------------------------------------------------------------------------------


def eye_texture(size=1024):
    """The eyeball around the pupil: the distance from the middle is the angle (0.5 = 1.75 rad)."""
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size - 0.5
    r, a = np.hypot(x, y) / 0.5 * 1.75, np.arctan2(y, x)
    iris = np.arcsin(0.0066 / 0.0159)
    k = r / iris
    ring = lambda freq, along, seed, octaves=3: noise(np.stack([np.cos(a) * freq, np.sin(a) * freq, k * along], -1).reshape(-1, 3) + 9, 1, seed, octaves).reshape(size, size)  # noqa: E731
    fibre, broad = ring(26, 1.6, 91), ring(5, 1.2, 92)
    wavy = k + 0.03 * ring(9, 0.4, 93)
    brown = np.array([0.190, 0.105, 0.064]) + smoothstep(0.95, 0.42, wavy)[..., None] * np.array([0.105, 0.062, 0.036])
    brown = brown * (1 + 0.42 * fibre + 0.16 * broad)[..., None]
    brown = brown * (1 - 0.72 * smoothstep(0.80, 1.0, wavy))[..., None]
    pupil = smoothstep(0.375, 0.335, k + 0.006 * fibre)
    brown = brown * (1 - pupil)[..., None] + np.array([0.008, 0.007, 0.007]) * pupil[..., None]
    white = np.ones((size, size, 3)) * np.array([0.775, 0.735, 0.700])
    corner = smoothstep(0.55, 1.25, r)
    white *= 1 - corner[..., None] * np.array([0.05, 0.16, 0.17])
    vein = np.zeros((size, size))
    for seed, wide in ((94, 0.045), (95, 0.03)):
        wander = noise(np.stack([np.cos(a) * 7, np.sin(a) * 7, r * 4.5], -1).reshape(-1, 3) + 5, 1, seed, 3).reshape(size, size)
        vein = np.maximum(vein, smoothstep(wide, 0.0, np.abs(wander)))
    white *= 1 - (vein * smoothstep(0.62, 1.1, r) * 0.5)[..., None] * np.array([0.10, 0.42, 0.40])
    edge = smoothstep(0.955, 1.085, k)[..., None]
    out = np.clip(brown, 0, 1) * (1 - edge) + white * edge
    return np.where((r < 1.76)[..., None], out, white * 0.8)


# --- hair ----------------------------------------------------------------------------------------


def streaks(h, w, seed, scales, wrap):
    """Fine lines that run down the image: narrow across, long along."""
    r, out = np.random.default_rng(seed), np.zeros((h, w))
    for across, along, amount in scales:
        layer = gaussian_filter(r.standard_normal((h, w)), (along, across), mode=("nearest", "wrap" if wrap else "nearest"))
        out += amount * layer / layer.std()
    return out / sum(s[2] for s in scales)


def curls(size, count, seed, thick, tile=False, area=None):
    """Small spirals drawn as fine lines: how much hair covers each texel, and how light that hair is."""
    r = np.random.default_rng(seed)
    cover, light = np.zeros((size, size)), np.ones((size, size))
    for _ in range(count):
        n = 420
        t = np.linspace(0, 1, n)
        x, y = r.uniform(0, 1, 2) if tile else r.uniform(0.24, 0.76, 2)
        heading, bend = r.uniform(0, 2 * np.pi), r.normal(0, 1.4)
        length, wide, turns = r.uniform(0.25, 0.55), r.uniform(0.030, 0.060), r.uniform(3.0, 6.5)
        if area:
            length, wide = length * area, wide * area
        way = heading + bend * t
        along = np.stack([np.cumsum(np.cos(way)), np.cumsum(np.sin(way))]) * length / n
        along -= along.mean(1, keepdims=True)
        spin = 2 * np.pi * turns * t + r.uniform(0, 6)
        px = (x + along[0] + wide * (np.cos(spin) * -np.sin(way) + 0.55 * np.sin(spin) * np.cos(way))) * size
        py = (y + along[1] + wide * (np.cos(spin) * np.cos(way) + 0.55 * np.sin(spin) * np.sin(way))) * size
        tone = r.uniform(0.45, 1.75) * (1 + 0.40 * np.cos(spin + 0.8))
        width = thick * r.uniform(0.75, 1.15) * smoothstep(0, 0.05, t) * smoothstep(1, 0.95, t)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                ix, iy = np.floor(px).astype(int) + dx, np.floor(py).astype(int) + dy
                a = np.clip(width - np.hypot(ix + 0.5 - px, iy + 0.5 - py) + 0.5, 0, 1)
                if tile:
                    ix, iy, ok = ix % size, iy % size, a > 0.3
                else:
                    ok = (a > 0) & (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
                light[iy[ok], ix[ok]] = np.where(a[ok] > 0.45, tone[ok], light[iy[ok], ix[ok]])
                np.maximum.at(cover, (iy[ok], ix[ok]), a[ok])
    return cover, light


def combed(h, w):
    """Height of tightly combed curly hair: short, slightly wavy strands that begin and end everywhere."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    r = np.random.default_rng(20)
    sway = gaussian_filter(r.standard_normal((h, w)), (26, 14), mode=("nearest", "wrap"))
    drift = gaussian_filter(r.standard_normal((h, w)), (70, 40), mode=("nearest", "wrap"))
    bend = 3.2 * sway / sway.std() + 5.0 * drift / drift.std()
    along = lambda layer: map_coordinates(layer, [y, x + bend], order=1, mode="grid-wrap")  # noqa: E731
    strands = along(streaks(h, w, 21, ((0.7, 13, 0.8), (1.2, 22, 0.8), (2.2, 30, 0.4)), True))
    locks = along(streaks(h, w, 22, ((6.0, 45, 0.7), (13.0, 70, 0.7)), True))
    frizz = gaussian_filter(r.standard_normal((h, w)), 0.8, mode=("nearest", "wrap"))
    return 0.50 * strands + 0.20 * locks + 0.16 * frizz / frizz.std()


def hair_colours(data, skin, look):
    """Colour factors per vertex of the hair: at its edge the cap takes on the hair that is painted on the skin."""
    p, v = data["hair/position"], data["hair/uv"][:, 1]
    uv = data["face/uv"]
    at = skin[(uv[:, 1] * SIZE).astype(int).clip(0, SIZE - 1), (uv[:, 0] * SIZE).astype(int).clip(0, SIZE - 1)]
    scalp = (at @ LUMA < 0.42) & (data["face/position"][:, 1] > 1.52)
    near, i = cKDTree(data["face/position"][scalp]).query(p, k=12, workers=-1)
    w = np.exp(-((near / 0.006) ** 2)) + 1e-9
    painted = (at[scalp][i] * w[..., None]).sum(1) / w.sum(1)[:, None]
    linear = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)  # noqa: E731
    match = linear(painted) / linear(HAIR * 1.0)
    edge = smoothstep(0.36, 0.60, v) * (v < 0.63) * np.exp(-((near[:, 0] / 0.02) ** 2))
    up = 0.5 + 0.5 * data["hair/normal"][:, 1]
    if look.man:
        edge = smoothstep(0.70, 0.95, v)
        rest = (0.30 + 0.30 * up)[:, None] * np.ones(3)
        return np.concatenate([np.clip(rest + edge[:, None] * (1.6 * match - rest), 0.05, 1), np.ones((len(p), 1))], 1)
    ball = p[v > 0.63]
    under = np.exp(-((np.linalg.norm(p - ball.mean(0), axis=1) / (0.62 * np.ptp(ball[:, 0]))) ** 4))  # the puff shades the head
    rest = np.where(v < 0.63, 0.62 * (1 - 0.55 * under), 0.22 + 0.34 * up**1.5)[:, None] * np.ones(3)
    return np.concatenate([np.clip(rest + edge[:, None] * (match - rest), 0.05, 1), np.ones((len(p), 1))], 1)


def hair_textures(look, size=1024):
    """Colour, relief and roughness of the combed cap (above) and the curly puff (below)."""
    if look.man:
        return paint_man.hair_textures(curls, HAIR, None, size)
    split = int(0.64 * size)
    height = np.zeros((size, size))
    height[:split] = combed(split, size)
    cover, light = curls(size, 1500, 13, 1.25, True, 0.16)
    puff = np.where(cover > 0.3, 2.2 * (light - 0.75), -1.6)
    puff = gaussian_filter(puff, 0.6, mode="wrap")
    height[split:] = puff[split:]
    # What shows of the ball between the curls lies deep in the hair.
    tone = np.where(np.arange(size)[:, None] < split, np.clip(0.86 + 0.75 * height, 0.16, 2.3), np.clip(0.5 + 0.22 * height, 0.12, 1.2))[..., None]
    out = HAIR * tone * (1 + np.clip(height, 0, 2)[..., None] * np.array([0.14, 0.07, 0.04]))
    # Relief is given in texels here: strands lie in every direction of the head.
    gy, gx = np.gradient(height)
    normal = unit(np.stack([-gx, gy, np.ones_like(gx)], -1)) * 0.5 + 0.5
    rough = np.where(np.arange(size)[:, None] < split, 0.68, 0.70) - 0.07 * height
    rough = np.clip(rough, 0.40, 0.95)
    orm = np.stack([np.clip(1 + 0.25 * np.minimum(height, 0), 0.35, 1), rough, 0 * rough], -1)
    return np.clip(out, 0, 1), normal, orm


def strand_texture(w=1024, h=512, over=2):
    """Strips with single hairs: three fields of growing hair, one of loose hairs, and below them four of curls."""
    r = np.random.default_rng(21)
    W, H = w * over, h * over
    alpha, light = np.zeros((H, W)), np.ones((H, W))
    fw, fh = W // 4, H // 2
    rows = np.arange(fh)
    t = rows / fh
    for field in range(4):
        hairs = 34 if field < 3 else 3
        for _ in range(hairs):
            x0 = r.uniform(0.07, 0.93)
            bend, wave, phase = r.normal(0, 0.05), r.uniform(0, 0.018), r.uniform(0, 6)
            root = r.uniform(0.55, 0.99) if field < 3 else r.uniform(0.7, 0.99)
            start = 0.0 if field < 3 else r.uniform(0.0, 0.1)
            x = x0 + bend * t**2 + wave * np.sin(phase + 5 * t)
            thick = (r.uniform(1.1, 2.0) if field < 3 else r.uniform(0.9, 1.4)) * over * 0.62
            solid = smoothstep(root, root - 0.10, t) * smoothstep(start, start + (0.10 if field < 3 else 0.03), t)
            solid *= r.uniform(0.75, 1.0) if field < 3 else 0.8
            tone = r.uniform(0.7, 1.35)
            centre = field * fw + np.clip(x, 0.02, 0.98) * fw
            for dx in range(-5, 6):
                cols = np.clip(np.round(centre).astype(int) + dx, field * fw, (field + 1) * fw - 1)
                a = np.clip(thick - np.abs(cols + 0.0 - centre) + 0.5, 0, 1) * solid
                hit = a > alpha[rows, cols]
                light[rows[hit], cols[hit]] = tone
                alpha[rows, cols] = np.maximum(alpha[rows, cols], a)
    for field in range(4):
        cover, shine = curls(fw, 26, 40 + field, 1.25 * over * 0.62)
        at = np.s_[fh : fh + fw, field * fw : (field + 1) * fw]
        alpha[at], light[at] = cover, shine
    small = lambda x: x.reshape(h, over, w, over).mean((1, 3))  # noqa: E731
    a = small(alpha)
    tone = small(light * alpha) / np.maximum(a, 1e-3)
    tone = np.where(a > 0.004, tone, 1.0)
    rgba = np.concatenate([np.clip(HAIR * tone[..., None], 0, 1), a[..., None]], -1)
    b = io.BytesIO()
    Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA").save(b, "PNG", optimize=True)
    return b.getvalue()


# --- materials -----------------------------------------------------------------------------------


def head_materials(g, eye, strand, hair):
    """Materials and textures of everything on the head except its skin."""
    mats = {m["name"]: m for m in g.j["materials"]}
    g.j["materials"] = [m for m in g.j["materials"] if m["name"] != "hairline"]
    source = lambda m: g.j["images"][g.j["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]  # noqa: E731
    eyes, strands = mats["eyes"], mats["strands"]
    entry = source(eyes)
    g.views[entry["bufferView"]], entry["mimeType"] = jpeg(eye, 90), "image/jpeg"
    eyes["pbrMetallicRoughness"].update(roughnessFactor=0.12, metallicFactor=0)
    eyes["extensions"] = {"KHR_materials_clearcoat": {"clearcoatFactor": 1, "clearcoatRoughnessFactor": 0.04}, "KHR_materials_ior": {"ior": 1.38}}
    entry = source(strands)
    g.views[entry["bufferView"]], entry["mimeType"] = strand, "image/png"
    strands["pbrMetallicRoughness"].update(roughnessFactor=0.72, metallicFactor=0)
    strands["extensions"] = {"KHR_materials_specular": {"specularFactor": 0.6}}
    strands.update(alphaMode="BLEND", doubleSided=True)
    colour, normal, orm = hair
    index = add_texture(g, jpeg(orm, 82, 512))
    g.j["materials"].append({
        "name": "hair",
        "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1, "baseColorTexture": {"index": add_texture(g, jpeg(colour, 88))}, "metallicRoughnessTexture": {"index": index}},
        "normalTexture": {"index": add_texture(g, jpeg(normal, 88))},
        "occlusionTexture": {"index": index},
        "extensions": {"KHR_materials_specular": {"specularFactor": 0.6}},
    })
    # Teeth, gums and the hollow of the mouth in one small strip: occlusion and roughness.
    strip = np.repeat(np.array([[[1, 0.24, 0], [0.8, 0.40, 0], [0.8, 0.40, 0], [0, 1, 0]]]), 16, 1).repeat(64, 0)
    wet = add_texture(g, jpeg(strip, 95))
    g.j["materials"] += [
        {"name": "teeth", "doubleSided": True, "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1, "metallicRoughnessTexture": {"index": wet}}, "occlusionTexture": {"index": wet}},
        {"name": "tongue", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.48}},
    ]
    used = set(g.j.get("extensionsUsed", [])) | {"KHR_materials_clearcoat", "KHR_materials_ior", "KHR_materials_specular"}
    g.j["extensionsUsed"] = sorted(used)


def paint_head(g, skin, textures):
    """Puts the painted skin and the other textures of the head into `g`."""
    for i, img, quality in zip((0, 4, 5), skin, (91, 89, 84)):
        g.views[g.j["images"][i]["bufferView"]] = jpeg(img, quality)
    head_materials(g, *textures)
