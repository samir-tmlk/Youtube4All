"""Turn SAM 3D Body poses into avatar clips. The avatar has the MHR neutral body, so joint rotations carry over as
they are; the wrists are then placed for the avatar's proportions, near the face relative to the head and elsewhere
relative to the shoulders."""

import os
import sys

import numpy as np
from motion_pipeline.retarget_vrm import _remove_head_neutral_pitch
from motion_pipeline.smoothing import (
    enforce_quaternion_continuity,
    fit_quaternion_track,
    fit_vec3_sequence,
)
from scipy.spatial.transform import Rotation as R

import hands
import paths

D = paths.DATA
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "../packs/asl-sam3d/"
PUSHES = D + os.environ.get("PUSHES", "pushes.json")
WINDOW = float(os.environ.get("WINDOW", "60"))
rest = np.load(D + "model/rest.npz")
N = {n: i for i, n in enumerate(rest["names"])}
P0, Q0 = rest["p0"], R.from_quat(rest["q0"])
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
FINGERS = {
    "Thumb": "thumb",
    "Index": "index",
    "Middle": "middle",
    "Ring": "ring",
    "Little": "pinky",
}
JOINTS = lambda f: (
    ("Metacarpal", "Proximal", "Distal") if f == "Thumb" else ("Proximal", "Intermediate", "Distal")
)


def between(a, b):
    """Shortest rotation from direction a to direction b (arrays of vectors)."""
    a, b = np.atleast_2d(unit(a)), np.atleast_2d(unit(b))
    q = np.concatenate([np.cross(a, b), 1 + np.sum(a * b, -1, keepdims=True)], -1)
    return R.from_quat(q)


def basis(x, z):
    return R.from_matrix(np.stack([x, np.cross(z, x), z], -1))


def rests(side):
    """Rest offsets of the engine's bones, as in mhrAvatar.ts buildProxy()."""
    s, m = side[0] + "_", 1 if side == "right" else -1
    out = np.array([-m, 0, 0.0])
    thumb = unit(np.array([-0.6, -0.15, 0.78])) * [m, 1, 1]
    d = lambda a, b: unit(P0[N[s + b]] - P0[N[s + a]])
    r = {
        side + "UpperArm": between(d("uparm", "lowarm"), out)[0],
        side + "LowerArm": between(d("lowarm", "wrist"), out)[0],
    }
    along = d("wrist", "middle1")
    across = d("pinky1", "index1")
    across = unit(across - across @ along * along)
    hand = basis(out, np.array([0, 0, 1.0])) * basis(along, across).inv()
    r[side + "Hand"] = hand
    for f, key in FINGERS.items():
        for j, name in enumerate(JOINTS(f)):
            nxt = f"{key}_null" if j == 2 else f"{key}{j + 2}"
            r[side + f + name] = (
                between(hand.apply(d(f"{key}{j + 1}", nxt)), thumb if f == "Thumb" else out)[0]
                * hand
            )
    return r


def smooth_rot(rot, t):
    return R.from_quat(
        np.array(fit_quaternion_track([tuple(q) for q in rot.as_quat()], t, window_ms=WINDOW))
    )


def smooth_vec(v, t):
    return np.array(fit_vec3_sequence([tuple(p) for p in v], t, window_ms=WINDOW))


def convert(path, push=None, moves=None):
    z = np.load(path)
    P = z["p"]
    t = [round(i * 1000 / float(z["fps"])) for i in range(len(P))]
    # MHR stores metres here with y up and the signer facing +z, like the avatar.
    turn = {n: R.from_quat(z["q"][:, i]) * Q0[i].inv() for n, i in N.items()}
    name = os.path.basename(path)[:-4]
    seen = os.environ.get("HANDS", "1") == "1" and hands.load(name) is not None
    if seen:  # Hands as WiLoR sees them
        P = P.copy()
        hands.correct(name, P, turn, N, P0)
    head_raw = smooth_rot(turn["c_head"], t)
    head = R.from_quat(
        np.array(
            [q for _, q in _remove_head_neutral_pitch(list(zip(t, map(tuple, head_raw.as_quat()))))]
        )
    )
    at = lambda n: P[:, N[n]]
    base = lambda n: P0[N[n]]
    length = lambda a, b: (
        np.linalg.norm(base(a) - base(b)) / np.median(np.linalg.norm(at(a) - at(b), axis=1))
    )
    shoulders = (at("r_uparm") + at("l_uparm")) / 2
    shoulders0 = (base("r_uparm") + base("l_uparm")) / 2
    face0 = (base("r_eye") + base("l_eye")) / 2 - base("c_head")
    arm = np.mean(
        [length(s + "_uparm", s + "_lowarm") for s in "rl"]
        + [length(s + "_lowarm", s + "_wrist") for s in "rl"]
    )
    face = at("c_head") + head_raw.apply(face0 * [1, 0.3, 0.6]) / length("c_head", "r_eye")
    near = {}
    for s in "rl":
        tips = np.stack(
            [at(f"{s}_{k}_null") for k in FINGERS.values()]
            + [at(s + "_wrist"), at(s + "_middle1")],
            1,
        )
        gap = np.linalg.norm(tips - face[:, None], axis=-1).min(1)
        x = np.clip((0.30 - gap) / 0.16, 0, 1)
        near[s] = x * x * (3 - 2 * x)
    apart = np.linalg.norm(at("r_middle1") - at("l_middle1"), axis=1)
    x = np.clip((0.30 - apart) / 0.18, 0, 1)
    joined = x * x * (3 - 2 * x)  # Hands that meet move as one.
    top = np.maximum(near["r"], near["l"])
    world, tracks, report = {}, {"head": head}, {}
    push = (
        push or {}
    )  # Metres found by the collision check: hands forward from the face, and away from each other.
    away = (
        unit(np.median((at("l_middle1") - at("r_middle1"))[joined > 0.5], 0))
        if (joined > 0.5).any()
        else np.array([1.0, 0, 0])
    )
    places = {}
    for side in ("right", "left"):
        s = side[0]
        w = near[s] + joined * (top - near[s])
        wrist = at(s + "_wrist")
        by_body = shoulders0 + (wrist - shoulders) * arm
        by_face = base("c_head") + (head * head_raw.inv()).apply(wrist - at("c_head")) * length(
            "c_head", "r_eye"
        )
        places[side] = by_body + w[:, None] * (by_face - by_body)
    if seen:  # Hands that meet keep the distance between them that the video shows.
        middle = (places["right"] + places["left"]) / 2
        half = (at("l_wrist") - at("r_wrist")) / 2
        for side, sign in (("right", -1), ("left", 1)):
            places[side] = places[side] + joined[:, None] * (middle + sign * half - places[side])
    for side in ("right", "left"):
        s = side[0]
        off = rests(side)
        w = near[s] + joined * (top - near[s])
        target = smooth_vec(places[side], t)
        target = target + smooth_vec(
            np.outer(w, [0, 0, push.get("face", 0)])
            + np.outer(joined, away * push.get("hands", 0) * (-0.5 if s == "r" else 0.5)),
            t,
        )
        if moves is not None:
            target = target + moves[0 if s == "r" else 1]  # Metres per frame, from the contact rule
        S = base(s + "_uparm")
        a = np.linalg.norm(base(s + "_lowarm") - S)
        b = np.linalg.norm(base(s + "_wrist") - base(s + "_lowarm"))
        reach = target - S
        dist = np.linalg.norm(reach, axis=1)
        far = np.clip(dist, 0.08, (a + b) * 0.998)
        report[side] = float((dist - far).max())
        u = unit(reach)
        elbow = smooth_vec(at(s + "_lowarm") - at(s + "_uparm"), t)
        pole = unit(elbow - np.sum(elbow * u, 1, keepdims=True) * u)
        cos = np.clip((a * a + far**2 - b * b) / (2 * a * far), -1, 1)
        E = S + a * (cos[:, None] * u + np.sqrt(1 - cos**2)[:, None] * pole)
        W = S + far[:, None] * u
        for bone, joint, seg in (
            (side + "UpperArm", "_uparm", E - S),
            (side + "LowerArm", "_lowarm", W - E),
        ):
            g = smooth_rot(turn[s + joint], t)
            nxt = "_lowarm" if joint == "_uparm" else "_wrist"
            now = g.apply(unit(base(s + nxt) - base(s + joint)))
            world[bone] = between(now, seg) * g * off[bone].inv()
        world[side + "Hand"] = smooth_rot(turn[s + "_wrist"], t) * off[side + "Hand"].inv()
        tracks[side + "UpperArm"] = world[side + "UpperArm"]
        tracks[side + "LowerArm"] = world[side + "UpperArm"].inv() * world[side + "LowerArm"]
        tracks[side + "Hand"] = world[side + "LowerArm"].inv() * world[side + "Hand"]
        for f, key in FINGERS.items():
            parent = world[side + "Hand"]
            for j, name in enumerate(JOINTS(f)):
                bone = side + f + name
                world[bone] = smooth_rot(turn[f"{s}_{key}{j + 1}"], t) * off[bone].inv()
                tracks[bone] = parent.inv() * world[bone]
                parent = world[bone]
        report[side + "W"] = W
    bones = {
        b: [
            {"t_ms": k, "q": [round(float(c), 6) for c in q]}
            for k, q in zip(t, enforce_quaternion_continuity([tuple(x) for x in r.as_quat()]))
        ]
        for b, r in tracks.items()
    }
    joints = {side + "Wrist": [tuple(v) for v in report[side + "W"]] for side in ("right", "left")}
    return bones, t, joints, report


def offset(old, bones):
    """When a trimmed clip starts within the full recording (ms), and how far apart the arms point there (degrees)."""
    sides = [
        x
        for x in ("right", "left")
        if x + "LowerArm" in old["bone_tracks"] and x + "LowerArm" in bones
    ]
    step = 1000 / 30
    end = max(x["t_ms"] for x in bones[sides[0] + "UpperArm"])

    def grid(track, times):
        k = np.array([x["t_ms"] for x in track])
        q = np.array(enforce_quaternion_continuity([tuple(x["q"]) for x in track]))
        return R.from_quat(np.stack([np.interp(times, k, q[:, i]) for i in range(4)], 1))

    def arms(b, times):
        out = []
        for x in sides:
            axis = [-1 if x == "right" else 1, 0, 0]
            u = grid(b[x + "UpperArm"], times)
            out += [u.apply(axis), (u * grid(b[x + "LowerArm"], times)).apply(axis)]
        return np.stack(out, 1)

    A = arms(old["bone_tracks"], np.arange(0, old["duration_ms"], step))
    B = arms(bones, np.arange(0, end, step))
    best = (1e9, 0)
    for k in range(max(1, len(B) - len(A) + 4)):
        n = min(len(A), len(B) - k)
        if n < len(A) * 0.9:
            break
        best = min(
            best,
            (
                np.degrees(np.arccos(np.clip(np.sum(A[:n] * B[k : k + n], -1), -1, 1))).mean(),
                k * step,
            ),
        )
    return best[1], best[0]
