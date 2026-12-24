"""Textures of the outfits: a plain matte tee and trousers, with the soft shade that Blender traced."""

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter

from paint import LUMA, grow, light_of, resize
from polish import HEM_M, bake, blur, image, noise, normal_map, openings, smoothstep, unit

SIZE = 2048


def paint_outfit(g, data, look):
    """Colour, relief and occlusion/roughness of the outfit."""
    cloth, trouser = np.array(look.shirt), np.array(look.trousers)
    P, UV, I = (data[f"outfit/{k}"] for k in ("position", "uv", "indices"))
    I = I.reshape(-1, 3)
    pos, used = bake(SimpleNamespace(UV=UV, I=I), SIZE, P)
    v, u = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    shirt = used & (u < 0.5) & (v < 0.5)
    trousers = used & (u >= 0.5) & (v < 0.5)
    p = pos[shirt]
    old = [resize(image(g, i), SIZE) for i in (1, 6, 7)]

    # Collar and cuffs: a band of doubled cloth, stitched down along its inner side. Then the grain of the knit.
    edges = openings(SimpleNamespace(P=P[np.unique(I)], I=np.searchsorted(np.unique(I), I)))
    d = edges.query(p, workers=-1)[0]
    band = 1 - smoothstep(HEM_M, HEM_M + 0.0014, d)
    stitch = np.exp(-(((d - HEM_M + 0.0024) / 0.0007) ** 2))
    knit = noise(p, 850, 41, 2)
    height = np.zeros((SIZE, SIZE))
    height[shirt] = 0.0007 * band - 0.00035 * stitch + 0.00004 * knit
    small, fold = normal_map(height, pos, shirt)[shirt] * 2 - 1, old[1][shirt] * 2 - 1
    relief = np.zeros((SIZE, SIZE, 3))
    relief[shirt] = unit(np.concatenate([fold[:, :2] + small[:, :2] / small[:, 2:], np.ones((len(p), 1))], 1)) * 0.5 + 0.5

    # Shade: small folds from the shirt of woman-a, the broad shape of the body from the traced light.
    lum = old[0] @ LUMA
    crease = np.clip(lum[shirt] / np.maximum(blur(lum, shirt, 40)[shirt], 0.05), 0.7, 1.15)
    lamps, sky = (x.mean(-1) for x in light_of(data, "light/outfit", used))

    def shade(where, k_lamps, k_sky):
        a, b = (np.clip(x[where] / np.percentile(x[where], 85), 0.45, 1.1) for x in (lamps, sky))
        return a**k_lamps * b**k_sky

    colour, orm = np.zeros((SIZE, SIZE, 3)), np.ones((SIZE, SIZE, 3))
    colour[shirt] = cloth * (crease**1.2 * shade(shirt, 0.10, 0.45) * (1 + 0.030 * knit) * (1 - 0.10 * stitch))[:, None]
    orm[shirt] = np.stack([1 + 0 * d, 0.88 + 0.03 * knit, 0 * d], 1)
    old[0][trousers] *= trouser * shade(trousers, 0.10, 0.40)[:, None]

    grown = grow(np.concatenate([colour, relief, orm], -1), shirt, (1, 2, 4, 8, 16))
    corner = ((u < 0.5) & (v < 0.5))[..., None]
    colour, relief, orm = (np.where(corner, grown[..., 3 * k : 3 * k + 3], old[k]) for k in range(3))
    empty = ~gaussian_filter(used.astype(np.float32), 6).astype(bool)[..., None]
    colour, relief = np.where(empty & corner, cloth, colour), np.where(empty & corner, (0.5, 0.5, 1), relief)
    # The hair of woman-a was painted here as well; woman-b has its own.
    bald = (v >= 0.5) & ~used
    colour[bald], relief[bald] = cloth, (0.5, 0.5, 1)
    return colour, relief, orm
