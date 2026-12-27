"""Fingers that keep their shape. The camera misreads a finger that points at it: it seems to bend and stretch while the signer
holds it still. Where ASL-LEX says that the handshape does not change during the sign, one shape is kept from start to end.

It is an average of the signer's own fingers. The handshape only tells which readings to trust. A finger that is straight in it
(the index of 1) is trusted when its two outer joints are straight: a misread finger bends in all three joints at once. Its knuckle
may still bend slowly, as in STAND-UP. A closed finger is trusted when it is most bent, the others in the middle of their range.
Curved and loose handshapes (RAIN) are not held: there the signer's own fingers are the better source. Neither is a hand whose
fingers should be straight and never are: that signer uses another handshape than ASL-LEX."""

import numpy as np
from scipy.spatial.transform import Rotation as R

FINGERS = {"i": "Index", "m": "Middle", "r": "Ring", "p": "Little"}
PARTS = ("Proximal", "Intermediate", "Distal")
THUMB = ("ThumbMetacarpal", "ThumbProximal", "ThumbDistal")
#: Handshapes of ASL-LEX: straight fingers, closed fingers (index, middle, ring, pinky); the others are averaged. "flat" means
#: straight fingers bent at the knuckle. Handshapes that are not here are left as the signer made them.
SHAPES = {
    **dict.fromkeys(("5", "4", "b", "open_b", "closed_b"), ("imrp", "")),
    **dict.fromkeys(("s", "a"), ("", "imrp")),
    **dict.fromkeys(("1", "l"), ("i", "mrp")),
    **dict.fromkeys(("h", "v", "r", "3", "open_h"), ("im", "rp")),
    **dict.fromkeys(("i", "y"), ("p", "imr")),
    **dict.fromkeys(("horns", "ily"), ("ip", "mr")),
    **dict.fromkeys(("f", "open_f"), ("mrp", "")),
    **dict.fromkeys(("8", "open_8"), ("irp", "")),
    **dict.fromkeys(("flat_b", "flat_4"), ("imrp", "")),
    "flat_1": ("i", "mrp"),
    **dict.fromkeys(("flat_h", "flat_v"), ("im", "rp")),
    "flat_horns": ("ip", "mr"),
    "d": ("i", ""),
    "w": ("imr", ""),
}
MOST = np.radians([14, 9])  # Bend of the two outer joints of a straight finger
NEVER = np.radians(
    35
)  # Bend of the middle joint, at its straightest, of a finger that is not straight
LEFT = 0.1  # Share of the movement that is kept, so that the hand does not look frozen
SLOW = 4.0  # Frames: slower movements of the knuckle of a straight finger are real


def write(bones, name, mean, x):
    """The track of a joint that follows `mean`, with a little of its own movement x."""
    q = (mean * R.from_rotvec((mean.inv() * x).as_rotvec() * LEFT)).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] *= -1
    return [{**k, "q": [round(float(c), 6) for c in v]} for k, v in zip(bones[name], q)]


def hold(bones, names, frames, trust):
    """The joints of one finger in one pose: the mean of its readings between two percentiles of bend."""
    q = [R.from_quat([x["q"] for x in bones[n]]) for n in names]
    whole = q[0]
    for x in q[1:]:
        whole = whole * x
    bend = whole.magnitude()[frames]
    low, high = np.percentile(bend, trust)
    good = frames[(bend >= low) & (bend <= high)]
    return {n: write(bones, n, x[good].mean(), x) for n, x in zip(names, q)}


def straightest(bones, names, frames):
    """The frames where the two outer joints of a finger bend least, and how much the middle joint bends there."""
    middle, tip = [R.from_quat([x["q"] for x in bones[n]]).magnitude() for n in names[1:]]
    bend = (middle + tip)[frames]
    good = frames[bend <= np.percentile(bend, 35)]
    return good, float(np.median(middle[good]))


def straight(bones, names, frames):
    """The same for a finger that is straight in the handshape."""
    knuckle, *outer = [R.from_quat([x["q"] for x in bones[n]]) for n in names]
    good, _ = straightest(bones, names, frames)
    out = {}
    for n, x, most in zip(names[1:], outer, MOST):
        v = x[good].mean().as_rotvec()
        out[n] = write(bones, n, R.from_rotvec(v * min(1, most / max(np.linalg.norm(v), 1e-9))), x)
    near = np.exp(-((np.arange(len(knuckle))[:, None] - good) ** 2) / (2 * SLOW**2)) + 1e-6
    mean = R.concatenate([knuckle[good].mean(weights=w) for w in near])
    return {**out, names[0]: write(bones, names[0], mean, knuckle)}


def still(bones, fact, side, span):
    """Bones with the fingers held, for the hands that keep their shape. side: the signer's main hand. span: frames of the sign."""
    if not fact:
        return bones
    other = {"right": "left", "left": "right"}[side]
    shapes = {side: fact["shape"], other: fact["shape"] if fact["same"] else fact["base"]}
    frames = np.arange(span[0], span[1] + 1)
    new = dict(bones)
    for s, shape in shapes.items():
        if (shape or "").lower() not in SHAPES or s + "Hand" not in bones:
            continue
        open_, closed = SHAPES[shape.lower()]
        long = [straightest(bones, [s + FINGERS[k] + p for p in PARTS], frames)[1] for k in open_]
        if long and np.median(long) > NEVER:
            continue
        for k, f in FINGERS.items():
            names = [s + f + p for p in PARTS]
            if k in open_:
                new |= straight(bones, names, frames)
            else:
                new |= hold(bones, names, frames, (75, 100) if k in closed else (25, 75))
        if s + THUMB[0] in bones:
            new |= hold(bones, [s + p for p in THUMB], frames, (25, 75))
    return new
