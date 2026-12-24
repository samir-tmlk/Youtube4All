"""What the skin and hair of `man-a` have of their own: brows, stubble, lips and a short haircut.

All places are given on the head of `woman-a`, where his texture is painted too (see man_a.py). Distances in metres.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from paint import LUMA
from polish import noise, smoothstep

#: Middle of the brows and half their height: distance from the middle of the face, height above the ground, half height.
BROW_X = (0.0095, 0.014, 0.022, 0.034, 0.045, 0.054, 0.061)
BROW_Y = (1.6365, 1.6380, 1.6402, 1.6438, 1.6455, 1.6428, 1.6385)
BROW_H = (0.0026, 0.0045, 0.0050, 0.0046, 0.0038, 0.0025, 0.0009)
#: Upper edge of the beard on the cheek.
CHEEK_X, CHEEK_Y = (0.0, 0.015, 0.030, 0.045, 0.060, 0.070, 0.076), (1.5600, 1.5605, 1.5625, 1.5710, 1.5860, 1.6100, 1.6400)
DARK = np.array([0.092, 0.070, 0.064])
#: Texels per metre of the drawings that are projected from the front.
FINE = 11000


def ahead(q, p, uv):
    """How far points of the skin lie in front of the hair; 0 below it."""
    rows = np.unique(uv[:, 1].round(4))[-2:]
    inner, rim = (p[np.abs(uv[:, 1] - v) < 1e-3] for v in rows)
    # Both rows are in the same order: put points between their vertices too.
    t = np.linspace(0, 1, 9)[:-1, None, None]
    near = np.linalg.norm(np.diff(rim, axis=0), axis=1) < 0.012
    inner, rim = ((x[:-1][near] * (1 - t) + x[1:][near] * t).reshape(-1, 3) for x in (inner, rim))
    d, i = cKDTree(inner).query(q, workers=-1)
    return np.maximum(d - np.linalg.norm(rim - inner, axis=1)[i], 0)


def draw(hairs, x0, y0, wide, high):
    """Tapered fine lines as coverage. Every hair: root, tip (m), bend (m), thickness (texels), strength."""
    out = np.zeros((int(high * FINE), int(wide * FINE)))
    for root, tip, bend, thick, strong in hairs:
        t = np.linspace(0, 1, 90)
        d = np.subtract(tip, root)
        side = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-9)
        p = np.outer(1 - t, root) + np.outer(t, tip) + np.outer(np.sin(np.pi * t) * bend, side)
        x, y = (p[:, 0] - x0) * FINE, (p[:, 1] - y0) * FINE
        w = thick * (1 - 0.75 * t)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                i, j = np.floor(y).astype(int) + dy, np.floor(x).astype(int) + dx
                a = np.clip(w / 2 - np.hypot(j + 0.5 - x, i + 0.5 - y) + 0.5, 0, 1) * strong
                ok = (i >= 0) & (i < out.shape[0]) & (j >= 0) & (j < out.shape[1])
                np.maximum.at(out, (i[ok], j[ok]), a[ok])
    return out


def brows(q):
    """How much brow hair covers each point, and the soft shape of the whole brow."""
    r = np.random.default_rng(31)
    x0, y0, wide, high = 0.004, 1.625, 0.066, 0.034
    out = np.zeros(len(q))
    for s in (-1, 1):  # no two brows are the same
        hairs = []
        for _ in range(520):
            x = r.uniform(BROW_X[0], BROW_X[-1])
            y, h = np.interp(x, BROW_X, BROW_Y), np.interp(x, BROW_X, BROW_H)
            u = r.uniform(-1, 1)
            root = np.array([x + 0.0012 * u, y + 0.92 * u * h])
            # At the inner end hairs grow up, then more and more outwards; the upper ones lean down, the lower ones up.
            up = np.interp(x, (0.0095, 0.018, 0.032, 0.061), (82, 52, 22, -18)) - 16 * u + r.normal(0, 9)
            long = r.uniform(0.0040, 0.0070) * np.interp(x, (0.0095, 0.016, 0.05, 0.061), (0.75, 1, 1, 0.7))
            tip = root + long * np.array([np.cos(np.radians(up)), np.sin(np.radians(up))])
            hairs.append((root, tip, r.normal(-0.0002, 0.0003), r.uniform(1.5, 2.5), r.uniform(0.65, 1.0)))
        sheet = draw(hairs, x0, y0, wide, high)
        mine = (np.sign(q[:, 0]) == s) & (q[:, 2] > 0.05)
        at = [(q[mine, 1] - y0) * FINE - 0.5, (s * q[mine, 0] - x0) * FINE - 0.5]
        out[mine] = map_coordinates(sheet, at, order=1, cval=0)
    ax = np.abs(q[:, 0])
    y, h = np.interp(ax, BROW_X, BROW_Y), np.interp(ax, BROW_X, BROW_H)
    ends = smoothstep(0.0085, 0.014, ax) * smoothstep(0.0625, 0.056, ax) * (q[:, 2] > 0.05)
    soft = smoothstep(1.30, 0.55, np.abs(q[:, 1] - y) / h) * ends
    return out, soft


def beard(q, lip):
    """How densely stubble grows."""
    ax, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
    line = np.interp(ax, CHEEK_X, CHEEK_Y) + 0.0022 * noise(q, 160, 82, 2)
    jaw = smoothstep(0.0055, -0.0065, y - line)
    lip_top = np.interp(ax, (0, 0.006, 0.013, 0.021, 0.030), (1.5663, 1.5671, 1.5654, 1.5612, 1.5560))
    top = np.interp(ax, (0, 0.008, 0.016, 0.024, 0.032, 0.040), (1.5765, 1.5768, 1.5762, 1.5720, 1.5650, 1.5560)) + 0.0010 * noise(q, 260, 83, 2)
    moustache = smoothstep(-0.0005, 0.0015, y - lip_top) * smoothstep(0.0026, -0.0034, y - top) * smoothstep(0.041, 0.033, ax) * (z > 0.08)
    moustache *= 0.95 - 0.55 * np.exp(-((ax / 0.0030) ** 2))
    below = 1 - 0.55 * np.exp(-(((ax - 0.017) / 0.006) ** 2) - ((y - 1.5400) / 0.0045) ** 2)
    cheek = 1 - 0.30 * smoothstep(0.018, 0.0, line - y) * (ax > 0.03)
    neck = smoothstep(1.488, 1.508, y + 0.10 * np.maximum(0.06 - z, 0))
    side = smoothstep(-0.010, 0.020, z)
    ears = smoothstep(0.0785, 0.0745, ax)
    return np.clip(np.maximum(jaw * below * cheek * neck * side, moustache), 0, 1) * (1 - np.clip(lip * 1.5, 0, 1)) * ears


def specks(p, spacing, size, seed, long=2.6):
    """Short hairs seen from the front: dark points, irregularly spread."""
    cell = np.floor(p / spacing)
    keys = np.unique(cell, axis=0)
    r = np.random.default_rng(seed)
    centres = (keys + r.uniform(0.1, 0.9, keys.shape)) * spacing
    # Each hair lies along a direction of its own, mostly downwards.
    way = np.array([0, -1.0, 0]) + r.normal(0, 0.45, keys.shape)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    _, i = cKDTree(centres).query(p, k=3, workers=-1)
    d = p[:, None] - centres[i]
    along = (d * way[i]).sum(-1)
    across = np.sqrt(np.maximum((d**2).sum(-1) - along**2, 0))
    here = np.exp(-((across / size) ** 2) - (along / (long * size)) ** 2) * r.uniform(0.5, 1.0, len(keys))[i]
    return here.max(1)


def finish(q, colour, lum, slow, dark, lip, far, crown):
    """His face over hers: changes `colour` in place. Returns hair coverage and what to add to the relief."""
    ax, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
    toward = lambda amount, to: colour.__iadd__(np.clip(amount, 0, 1)[:, None] * (to - colour))  # noqa: E731

    # Her combed baby hair and the upper edge of her brows go: skin of the surroundings takes their place.
    arc = np.interp(ax, (0.013, 0.020, 0.034, 0.045, 0.053, 0.060), (1.6385, 1.6425, 1.6470, 1.6490, 1.6455, 1.6380))
    hers = smoothstep(0.0105, 0.0070, np.abs(y - arc)) * smoothstep(0.0075, 0.0110, ax) * smoothstep(0.068, 0.063, ax) * (z > 0.05)
    ear = smoothstep(0.0735, 0.0755, ax) * (y > 1.56) * (y < 1.68)
    toward(np.maximum(hers, crown * dark * (1 - ear)), slow)
    nape = (y > 1.475) & (y < 1.498) & (z < 0.0)
    if nape.any():  # her hairline in the neck was higher and pinned up
        neck = np.median(colour[nape], axis=0)
        toward(smoothstep(1.494, 1.508, y) * smoothstep(0.022, 0.002, z) * (1 - ear), neck * (1 + 0.03 * noise(q, 70, 38, 2))[:, None])
    lid = smoothstep(0.0225, 0.0180, np.linalg.norm(np.stack([ax, y, z], 1) - [0.0324, 1.6256, 0.105], axis=1))
    colour *= 1 - lid[:, None] * np.array([0.10, 0.09, 0.08])  # no make-up

    # Lips closer to the skin around them, and not glossy pink.
    grey = (colour @ LUMA)[:, None]
    toward(0.35 * lip, grey * np.array([1.22, 0.93, 0.83]))
    colour *= 1 - lip[:, None] * np.array([0.20, 0.18, 0.17])

    hair, soft = brows(q)
    toward(0.42 * soft, colour * np.array([0.50, 0.46, 0.46]))
    toward(0.88 * hair, DARK)

    grow = beard(q, lip)
    point = np.maximum(specks(q, 0.00082, 0.000150, 33, 3.4), 0.85 * specks(q, 0.00070, 0.000120, 34, 3.0))
    colour *= 1 - grow[:, None] * np.array([0.25, 0.22, 0.185])  # hair under the skin
    toward(0.88 * np.sqrt(grow) * smoothstep(0.02, 0.35, grow) * point, DARK)

    # The haircut: a clean line on the forehead; at the sides and in the neck it gets shorter and shorter.
    wave = noise(q, 300, 35, 2)
    long = 0.0065 + 0.012 * smoothstep(0.075, 0.045, z) + 0.012 * smoothstep(0.02, -0.02, z)
    fade = np.clip(1 - (far + 0.0008 * wave) / long, 0, 1)
    burn = smoothstep(0.0640, 0.0685, ax) * smoothstep(1.585, 1.625, y) * smoothstep(0.058, 0.050, z) * smoothstep(0.004, 0.012, z)
    cut = np.maximum(fade, 0.55 * burn) * (1 - ear) * (y > 1.49)
    single = np.maximum(specks(q, 0.00085, 0.00017, 37, 2.2), specks(q, 0.00070, 0.00015, 39, 2.2))
    curl = np.clip(0.55 + 0.5 * np.abs(noise(q, 800, 36, 2)) + 0.3 * single, 0, 1.3)
    inside = smoothstep(0.0014, 0.0, far + 0.0006 * wave)
    solid = np.clip(inside * (0.72 + 0.28 * curl) + 0.8 * smoothstep(0.45, 0.95, cut) * (z < 0.035) + 1.5 * smoothstep(0.0, 0.35, cut) * single + 0.35 * cut, 0, 1)
    toward(0.95 * solid, HAIR_ON_SKIN * (0.75 + 0.75 * curl * (0.4 + single))[:, None])
    relief = 0.00007 * grow * point + 0.00008 * hair + 0.00010 * solid * (curl - 0.7)
    return np.maximum(np.maximum(hair, 0.6 * soft), solid), relief, grow


HAIR_ON_SKIN = np.array([0.105, 0.082, 0.075])


def hair_textures(curls, colour, normal, size=1024):
    """Short curls, seen from above: colour, relief and roughness."""
    cover, light = curls(size, 2300, 14, 1.2, True, 0.13)
    more, shine = curls(size, 1500, 15, 1.2, True, 0.10)
    top = more > 0.4
    height = gaussian_filter(np.where(top, 2.4 * (shine - 0.7), np.where(cover > 0.3, 1.8 * (light - 0.85), -1.5)), 0.6, mode="wrap")
    tone = np.clip(0.62 + 0.26 * height, 0.14, 1.5)[..., None]
    out = colour * 0.85 * tone
    gy, gx = np.gradient(height)
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5
    orm = np.stack([np.clip(1 + 0.25 * np.minimum(height, 0), 0.35, 1), np.clip(0.74 - 0.05 * height, 0.5, 0.95), 0 * height], -1)
    return np.clip(out, 0, 1), n, orm
