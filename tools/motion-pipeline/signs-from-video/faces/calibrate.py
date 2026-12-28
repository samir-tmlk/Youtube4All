"""What SMIRK reads when the avatar itself moves its eyebrows. It sees them move less than they do, on people and on the avatar alike,
so the avatar is given the eyebrows that SMIRK reads like the signer's, and the error cancels out.

python -m faces.calibrate make FOLDER          a clip in which the avatar makes each face shape, one after the other, for filming
python -m faces.calibrate read FOLDER AVATAR   reads the film  -> run/faces/AVATAR.npz"""

import json
import os
import sys

import cv2
import numpy as np

import paths
from faces import read

BROWS = ("browDown", "browInnerUp", "browOuterUp")
STRENGTHS = (0.35, 0.7, 1.0)
HOLD = 200  # ms
SIGN = "PLEASE"  # Only the name of this clip is used.
#: Middle of the face and half the width of the picture around it, as shares of the square film of capture-avatar.mjs.
MIDDLE, HALF = np.array([0.5065, 0.3645]), 0.0815
#: Every face is shown twice, in another order: the avatar blinks now and then, and the time without a blink is kept.
ONCE = [(shape, v) for shape in BROWS for v in STRENGTHS]
STATES = ONCE + ONCE[::-1]


def names(shape):
    return [shape] if shape == "browInnerUp" else [shape + "Left", shape + "Right"]


def make(folder):
    pack = paths.REPO + "packs/asl-starter/"
    os.makedirs(folder + "/clips", exist_ok=True)
    with open(f"{pack}clips/{SIGN}.signclip.json") as f:
        clip = json.load(f)
    end = (2 * len(STATES) + 1) * HOLD  # The still face before, between and after.
    clip["duration_ms"], clip["stroke"] = end, {"start_ms": 0, "end_ms": end}
    ahead = {"q": [0, 0, 0, 1]}  # Looks straight at the camera, like most signers.
    clip["bone_tracks"] = {"head": [{"t_ms": 0, **ahead}, {"t_ms": end, **ahead}]}
    tracks = clip["expression_tracks"] = {}
    for i, (shape, v) in enumerate(STATES):
        a = (2 * i + 1) * HOLD
        for name in names(shape):
            tracks.setdefault(name, [{"t_ms": 0, "v": 0}]).extend(
                {"t_ms": t, "v": x}
                for t, x in ((a - 1, 0), (a, v), (a + HOLD - 2, v), (a + HOLD - 1, 0))
            )
    with open(f"{folder}/clips/{SIGN}.signclip.json", "w") as f:
        json.dump(clip, f)
    with open(pack + "manifest.json") as f:
        m = json.load(f)
    m["signs"] = [{**s, "duration_ms": end} for s in m["signs"] if s["sign_id"] == SIGN]
    with open(folder + "/manifest.json", "w") as f:
        json.dump(m, f)


def average(film):
    """{shape: the reading at full strength}, from the change against the still face just before and after."""
    with open(film + "/manifest.json") as f:
        start = json.load(f)["signs"][0]["stroke"]["start_ms"]
    video, pictures = cv2.VideoCapture(f"{film}/{SIGN}.mp4"), []
    fps = video.get(cv2.CAP_PROP_FPS)
    while True:
        ok, p = video.read()
        if not ok:
            break
        pictures.append(read.crop(p, MIDDLE * len(p), HALF * len(p)))
    slots = 2 * len(STATES) + 1
    at = [
        round((start + (j + a) * HOLD) * fps / 1000)
        for j in range(slots)
        for a in (0.45, 0.6, 0.75)
    ]
    pictures = np.array(pictures)[np.minimum(at, len(pictures) - 1)]
    face = np.median(read.smirk(pictures).reshape(slots, 3, -1), 1)
    change = face[1::2] - (face[:-1:2] + face[2::2]) / 2
    lids = read.eyelids(pictures[1::3])
    lids = np.max([lids[:-2:2], lids[1::2], lids[2::2]], 0)
    n = len(ONCE)
    best = [i if lids[i] <= lids[2 * n - 1 - i] else 2 * n - 1 - i for i in range(n)]
    print("eyes at most", round(float(lids[best].max()), 2), "closed in the pictures that are used")
    found = {}
    for i in best:
        found.setdefault(STATES[i][0], []).append(change[i])
    return {k: np.stack(v) for k, v in found.items()}, pictures[1::3][1::2][best]


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        found, seen = average(sys.argv[2] + "/film")
        os.makedirs(paths.RUN + "faces", exist_ok=True)
        np.savez(f"{paths.RUN}faces/{sys.argv[3]}.npz", **found)
        cv2.imwrite(sys.argv[2] + "/seen.jpg", np.vstack([np.hstack(seen[i::3]) for i in range(3)]))
        print("the avatar's faces were read; what SMIRK saw is in", sys.argv[2] + "/seen.jpg")
