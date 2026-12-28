"""Fingers from WiLoR for the avatar: match its hands to the SAM 3D Body arms, and turn them into joint rotations."""

import os

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d
from scipy.spatial.transform import Rotation as R

import paths

DATA = paths.RUN  # Folder with results/, and hands/ if the hands were read on their own
KEYS = ["thumb", "index", "middle", "ring", "pinky"]
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
# SAM 3D Body lists each finger from tip to base, then the wrist. WiLoR: wrist first, then base to tip.
SAM = {
    s: [w] + [b + 4 * f + 3 - j for f in range(5) for j in range(4)]
    for s, b, w in (("r", 21, 41), ("l", 42, 62))
}


def in_view(seen):
    """Frames where the hand is seen: gaps of up to 10 frames are filled, and glimpses of less than 4 frames do not count."""
    return binary_opening(binary_closing(np.pad(seen, 12), np.ones(11)), np.ones(4))[12:-12]


def palm(wrist, index, pinky, middle):
    x = unit(middle - wrist)
    z = index - pinky
    z = unit(z - np.sum(z * x, -1, keepdims=True) * x)
    return R.from_matrix(np.stack([x, np.cross(z, x), z], -1))


def load(name):
    """WiLoR's hands, from their own file or from the results zip of run_sam3d.sh; None if there are none."""
    if os.path.exists(DATA + f"hands/{name}.npz"):
        return dict(np.load(DATA + f"hands/{name}.npz"))
    z = np.load(DATA + f"results/{name}.npz")
    if "hands_frame" not in z.files or not len(z["hands_frame"]):
        return None
    return {k[6:]: z[k] for k in z.files if k.startswith("hands_")}


def match(name):
    """Per side: which frames WiLoR saw the hand, with its 3D points (y up, signer facing +z) and 2D points."""
    h = load(name)
    k2 = np.load(DATA + f"results/{name}.npz")["pred_keypoints_2d"]
    out = {}
    for s in "rl":
        n = len(k2)
        seen = np.zeros(n, bool)
        p3 = np.zeros((n, 21, 3))
        p2 = np.full((n, 21, 2), np.nan)
        px = np.full(n, np.nan)
        best = np.full(n, 1e9)
        for i in np.where(h["right"] == (s == "r"))[0]:
            f = int(h["frame"][i])
            box = h["box"][i]
            if f >= n:
                continue
            size = max(box[2] - box[0], box[3] - box[1])
            gap = np.linalg.norm(h["k2"][i].mean(0) - k2[f][SAM[s]].mean(0)) / size
            if gap < min(best[f], 0.6):
                best[f] = gap
                seen[f] = True
                p3[f] = h["k3"][i] * [1, -1, -1]
                p2[f] = h["k2"][i]
                # Pixels per metre at the hand, from the size WiLoR sees.
                px[f] = (
                    5000
                    / 256
                    * max(np.load(DATA + f"results/{name}.npz")["size"])
                    / h["cam"][i].reshape(-1)[2]
                )
        out[s] = {
            "seen": seen,
            "p3": p3,
            "p2": p2,
            "px": px,
            "sam2": k2[:, SAM[s]],
            "first": int(h["frame"].min()),
            "last": int(h["frame"].max()),
        }
    return out


PALM = [0, 5, 9, 13, 17]
TURN = np.radians(25)  # A larger difference is a misread hand


def turned(points, seen, trust):
    """Rotations in the plane of the picture that make the hand point where it does in the video. points: the avatar's knuckles
    from the wrist; seen: WiLoR's points in the picture. A hand that points at the camera has no direction there: it is left alone."""
    there = (seen[:, PALM[1:]].mean(1) - seen[:, 0]) * [1, -1]
    angle = np.arctan2(there[:, 1], there[:, 0]) - np.arctan2(points[:, 1], points[:, 0])
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    flat = np.linalg.norm(points[:, :2], axis=1) / np.linalg.norm(points, axis=1)
    w = np.clip((flat - 0.35) / 0.3, 0, 1) * trust[:, 0]
    angle = gaussian_filter1d(np.clip(angle, -TURN, TURN) * w, 1.5)
    return np.outer(angle, [0, 0, 1])


def correct(name, P, turn, N, P0):
    """Tilt the palms and move the hands to where WiLoR sees them; the fingers follow. Changes P and turn in place."""
    z = np.load(DATA + f"results/{name}.npz")
    high, wide = z["size"]
    f = z["focal_length"].reshape(-1)
    depth = lambda i: z["pred_cam_t"].reshape(-1, 3)[:, 2] - P[:, i, 2]
    sides = match(name)
    for s, m in sides.items():
        seen = m["seen"]
        if seen.sum() < 3:
            continue
        at = np.where(seen)[0]
        idx = np.arange(len(seen))
        near = at[np.argmin(abs(at[:, None] - idx), 0)]
        trust = gaussian_filter1d((abs(near - idx) <= 4).astype(float), 2.0)[:, None]
        p, seen2 = m["p3"][near], m["p2"][near]
        w = N[s + "_wrist"]
        b = lambda k: P0[N[f"{s}_{k}"]]
        # WiLoR gives the tilt as seen along the line from the camera to the hand.
        c = (seen2.mean(1) - [wide / 2, high / 2]) / f[near, None]
        ray = unit(np.stack([c[:, 0], -c[:, 1], -np.ones(len(c))], -1))
        axis = np.cross([0, 0, -1.0], ray)
        tilt = R.from_rotvec(unit(axis) * np.arcsin(np.linalg.norm(axis, axis=1, keepdims=True)))
        ours = palm(P0[w], b("index1"), b("pinky1"), b("middle1"))
        want = tilt * palm(p[:, 0], p[:, 5], p[:, 17], p[:, 9]) * ours.inv()
        knuckles = np.mean([b(k + "1") for k in KEYS[1:]], 0) - P0[w]
        want = R.from_rotvec(turned(want.apply(knuckles), seen2, trust)) * want
        sam = turn[s + "_wrist"]
        turn[s + "_wrist"] = R.from_rotvec((want * sam.inv()).as_rotvec() * trust) * sam
        gap = (
            (seen2[:, PALM].mean(1) - m["sam2"][near][:, PALM].mean(1))
            * (depth(w) / f)[:, None]
            * [1, -1]
        )
        gap = np.stack([np.interp(idx, at, gap[at, k]) for k in (0, 1)], 1) * trust
        # Keep the middle of the palm in place while the palm tilts, then add the shift.
        middle = (
            np.mean([b(k) for k in ("index1", "middle1", "ring1", "pinky1")] + [P0[w]], 0) - P0[w]
        )
        move = sam.apply(middle) - turn[s + "_wrist"].apply(middle)
        move[:, :2] += gap
        joints = [
            i
            for n, i in N.items()
            if n == s + "_wrist" or (n.startswith(s + "_") and n[2:].startswith(tuple(KEYS)))
        ]
        P[:, joints] += move[:, None]
        turn.update(fingers(m, s, turn[s + "_wrist"], turn, P0, N))
        for key in KEYS:  # Finger positions, used to find the parts near the face
            for j in range(1, 4):
                a = N[f"{s}_{key}{j}"]
                nxt = f"{s}_{key}_null" if j == 3 else f"{s}_{key}{j + 1}"
                if j == 1:
                    P[:, a] = P[:, w] + turn[s + "_wrist"].apply(P0[a] - P0[w])
                P[:, N[nxt]] = P[:, a] + turn[f"{s}_{key}{j}"].apply(P0[N[nxt]] - P0[a])
    touch(P, sides, N, P0)


def touch(P, sides, N, P0):
    """Where the hands come close in the video, give the avatar's nearest finger points the same spacing in hand sizes."""
    r, l = sides["r"], sides["l"]
    both = np.where(r["seen"] & l["seen"])[0]
    if len(both) < 3:
        return
    J = {
        s: [N[s + "_wrist"]] + [N[f"{s}_{k}{x}"] for k in KEYS for x in ("1", "2", "3", "_null")]
        for s in "rl"
    }
    size = lambda p: sum(
        np.linalg.norm(p[..., 1 + 4 * f + j, :] - p[..., 2 + 4 * f + j, :], axis=-1)
        for f in range(1, 5)
        for j in range(3)
    )
    mine = size(P0[J["r"]])
    scale = np.mean([m["px"][both] * size(m["p3"][both]) / mine for m in (r, l)], 0)
    seen = (
        (l["p2"][both][:, None] - r["p2"][both][:, :, None]) / scale[:, None, None, None] * [1, -1]
    )
    have = P[both][:, J["l"]][:, None, :, :2] - P[both][:, J["r"]][:, :, None, :2]
    d = np.linalg.norm(seen, axis=-1)
    w = np.exp(-((d / 0.02) ** 2) + (d.min((1, 2)) / 0.02)[:, None, None] ** 2)
    fix = np.sum(w[..., None] * (seen - have), (1, 2)) / w.sum((1, 2))[:, None]
    x = np.clip((0.07 - d.min((1, 2))) / 0.05, 0, 1)
    idx = np.arange(len(P))
    fix = np.clip(fix, -0.08, 0.08) * (x * x * (3 - 2 * x))[:, None]
    full = np.stack([np.interp(idx, both, fix[:, k], 0, 0) for k in (0, 1)], 1)
    full = gaussian_filter1d(full, 1.5, axis=0)
    for s, sign in (("r", -0.5), ("l", 0.5)):
        joints = [
            i
            for n, i in N.items()
            if n == s + "_wrist" or (n.startswith(s + "_") and n[2:].startswith(tuple(KEYS)))
        ]
        P[:, joints, :2] += sign * full[:, None]


def between(a, b):
    a, b = np.atleast_2d(unit(a)), np.atleast_2d(unit(b))
    return R.from_quat(np.concatenate([np.cross(a, b), 1 + np.sum(a * b, -1, keepdims=True)], -1))


def fingers(m, s, hand_turn, turn, P0, N):
    """World rotation change of each finger joint. hand_turn is the wrist's, turn holds SAM's own finger rotations."""
    seen = m["seen"]
    if seen.sum() < 3:
        return {}
    idx = np.arange(len(seen))
    near = np.array([np.where(seen)[0][np.argmin(abs(np.where(seen)[0] - i))] for i in idx])
    p = m["p3"][near]
    w = P0[N[s + "_wrist"]]
    b = lambda k: P0[N[f"{s}_{k}"]]
    theirs = palm(p[:, 0], p[:, 5], p[:, 17], p[:, 9])
    ours = palm(w, b("index1"), b("pinky1"), b("middle1"))
    trust = gaussian_filter1d((abs(near - idx) <= 4).astype(float), 2.0)
    out = {}
    for f, key in enumerate(KEYS):
        parent = hand_turn
        for j in range(3):
            nxt = f"{key}_null" if j == 2 else f"{key}{j + 2}"
            local = unit(theirs.inv().apply(p[:, 2 + 4 * f + j] - p[:, 1 + 4 * f + j]))
            want = hand_turn.apply(ours.apply(local))
            parent = between(parent.apply(b(nxt) - b(f"{key}{j + 1}")), want) * parent
            sam = turn[f"{s}_{key}{j + 1}"]
            out[f"{s}_{key}{j + 1}"] = (
                R.from_rotvec((parent * sam.inv()).as_rotvec() * trust[:, None]) * sam
            )
    return out
