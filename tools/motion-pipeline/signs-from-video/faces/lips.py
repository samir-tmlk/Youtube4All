"""The avatar's mouth that has the measures of the signer's lips in the picture (how far open, how wide, how thick, where the corners are)
and moves in depth like the head that SHeaP reads. Fitted on the avatar's own points."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from faces import avatar as V

BOTH = ("Left", "Right")
PAIRS = ("mouthFrown", "mouthLowerDown", "mouthPress", "mouthSmile", "mouthStretch", "mouthUpperUp")
SINGLE = (
    "jawOpen",
    "mouthFunnel",
    "mouthPucker",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
)
UNITS = PAIRS + SINGLE
ROLLED = ("mouthRollLower", "mouthRollUpper", "mouthPress")
#: How much a millimetre of each measure counts, against the mean movement of the lips.
DEPTH, FLAT, GAP, JAW, EVEN = 1.0, 0.35, 3.0, 0.03, 0.012
MEASURES = np.array([0.8, 0.8, 2.0, 1.0])  # Upper lip, lower lip, width, corners.
SHUT = 0.012  # Lips closer than this share of the distance between the eyes still count as shut.
SOFT, FEW, MOST = 0.0022, 0.0006, 2.6


class Lips:
    def __init__(self, head, glb):
        self.head = head
        P, triangles, shapes = V.load(glb, "face")
        parts = lambda u: [u] if u in SINGLE else [u + s for s in BOTH]
        self.B = B = np.stack([sum(shapes[n] for n in parts(u)) for u in UNITS])
        f, a, fitted, self.scale = V.fit(
            head, P, triangles, V.load(glb, "eyes")[0], shapes["jawOpen"]
        )
        mine = np.isin(f, head.mask["lips"])
        self.f, self.a = f[mine], a[mine]
        front = np.where(P[:, 2] > P[:, 2].max() - 0.06)[0]
        spot = lambda m: front[np.linalg.norm(P[front] - head.at(m, fitted), axis=1).argmin()]
        top, bottom, one, two = (spot(m) for m in (0, 17, 61, 291))
        self.eyes = np.linalg.norm(P[spot(33)] - P[spot(263)])
        upper, lower, self.opening = self.meet(
            P, shapes["jawOpen"][:, 1], (P[one, 1] + P[two, 1]) / 2
        )
        right, left = (two, one) if P[two, 0] > P[one, 0] else (one, two)
        self.size = np.array(
            [P[top, 1] - P[upper, 1], P[lower, 1] - P[bottom, 1], P[right, 0] - P[left, 0]]
        )
        corners = (B[:, one, 1] + B[:, two, 1] - B[:, upper, 1] - B[:, lower, 1]) / 2
        self.measures = np.stack(
            [
                B[:, top, 1] - B[:, upper, 1],
                B[:, lower, 1] - B[:, bottom, 1],
                B[:, right, 0] - B[:, left, 0],
                corners,
            ],
            1,
        )
        self.rows = np.array([FLAT, FLAT, DEPTH]) / np.sqrt(len(self.a))
        jaw = UNITS.index("jawOpen")
        turn = np.linalg.norm(head.opened(head.rest, np.array([0.1, 0, 0])) - head.rest, axis=1)
        self.per_jaw = (
            turn[head.mask["lips"]].max()
            * self.scale
            / 0.1
            / np.linalg.norm(B[jaw], axis=1)[self.a].max()
        )
        only = lambda **w: np.array([[w.get(u, 0.0)] for u in UNITS])
        self.A = np.hstack(
            [
                (B[:, self.a] * self.rows).reshape(len(B), -1),
                self.measures * MEASURES,
                self.opening * GAP / np.sqrt(self.opening.shape[1]),
                only(jawOpen=JAW),
                # Bared teeth: both lips pull back, not one at full strength.
                only(mouthUpperUp=EVEN, mouthLowerDown=-0.7 * EVEN),
            ]
        )

    def meet(self, P, drop, height):
        """Where the lips meet, at three places: a point that stays and one that falls with the jaw. (upper, lower in the middle; opening)"""
        mouth = (P[:, 2] > P[:, 2].max() - 0.035) & (np.abs(P[:, 1] - height) < 0.008)
        out = {}
        for x in (-0.006, 0.0, 0.006):
            near = mouth & (np.abs(P[:, 0] - x) < 0.003)
            up, low = np.where(near & (drop > -0.008))[0], np.where(near & (drop < -0.015))[0]
            d = np.linalg.norm(P[up][:, None] - P[low][None], axis=2)
            i, j = np.unravel_index(d.argmin(), d.shape)
            out[x] = up[i], low[j]
        opening = np.array([self.B[:, i, 1] - self.B[:, j, 1] for i, j in out.values()]).T
        return *out[0.0], opening

    def wanted(self, z, rest):
        """The signer's mouth on the avatar's face, in metres: opening, the four other measures, movement of the lips; and the jaw's turn."""
        smooth = lambda x, s: gaussian_filter1d(x, s, axis=0, mode="nearest")
        lips = smooth(z["lips"], 0.5)
        share = lips / np.maximum(rest["lips"], 1e-3) - 1
        gap = np.maximum(lips[:, 0] - max(SHUT, min(rest["lips"][0], 0.03)), 0) * self.eyes
        m = np.c_[self.size * share[:, 1:4], (lips[:, 4] - rest["lips"][4]) * self.eyes]
        m[:, :2] = np.clip(m[:, :2], -0.6 * self.size[:2], 0.5 * self.size[:2])
        still = self.head.posed(rest["shape"], rest["jaw"])[self.f]
        moved = [
            self.head.posed(e, j)[self.f] - still for e, j in zip(z["shape"], z["jaw"], strict=True)
        ]
        turn = np.clip(smooth(z["jaw"][:, 0] - rest["jaw"][0], 0.7) * self.per_jaw, 0, 1)
        return gap, m, smooth(np.array(moved) * self.scale, 0.7), turn

    def solve(self, z, rest):
        """{shape: weight in each frame that was read}."""
        gap, m, v, turn = self.wanted(z, rest)
        k = self.opening.shape[1]
        y = [
            (v * self.rows).reshape(len(v), -1),
            m * MEASURES,
            np.tile(gap[:, None] * GAP / np.sqrt(k), (1, k)),
        ]
        c = np.hstack([*y, turn[:, None] * JAW, 0 * turn[:, None]]) @ self.A.T
        # Lips that are open or pushed out are not rolled in.
        may = np.ones_like(c)
        flat = np.clip((0.0025 - gap) / 0.0015, 0, 1) * (
            1 - np.clip(v[:, :, 2].mean(1) / 0.0015, 0, 1)
        )
        rolled = np.isin(UNITS, ROLLED)
        may[:, rolled] = flat[:, None]
        square, one = self.A @ self.A.T, np.eye(len(UNITS))
        # A price per shape keeps only the few that explain the sign; their strength is then set freely.
        x = descend(square + one * SOFT**2, c - FEW * SOFT * np.where(rolled, 1.6, 1), may)
        x = descend(square + one * (0.6 * SOFT) ** 2, c, (x.max(0) > 0.04) * may)
        x *= np.minimum(1, MOST / np.maximum(x.sum(1), 1e-6))[:, None]
        return dict(zip(UNITS, x.T, strict=True))


def descend(G, c, used):
    """The x between 0 and 1 (0 where not used) that is smallest in x G x / 2 - c x, for each row of c."""
    step, x, t = np.linalg.eigvalsh(G)[-1], np.zeros_like(c), 1.0
    z = x
    for _ in range(500):
        new = np.clip(z - (z @ G - c) / step, 0, 1) * used
        later = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = new + (t - 1) / later * (new - x)
        x, t = new, later
    return x
