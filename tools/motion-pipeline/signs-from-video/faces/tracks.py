"""Gives the avatar the signers' eyebrows, long closed eyes, and smiles or frowns: python -m faces.tracks EVERY_PACK PACK OUT_PACK AVATAR

The movement of the body is not touched. The rest of the mouth is not copied: youtube4all-add-mouthing makes it from the word."""

import json
import os
import shutil
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

import paths
from faces import calibrate, head, lips, read

BOTH = ("Left", "Right")
QUIET = 0.0004  # Metres. Eyebrows that move less are at rest.


class Copier:
    def __init__(self, faces, brows, mouth, skull):
        """faces: {recording: what read.py wrote}; brows: what calibrate.py read on the avatar; mouth: lips.Lips for the avatar."""
        self.faces, self.head, self.lips = faces, skull, mouth
        v = np.array(calibrate.STRENGTHS)
        per_unit = lambda x: v @ skull.heights(x) / (v @ v)
        self.brow = np.stack([per_unit(brows[s]) for s in calibrate.BROWS])
        people = {}
        for name in faces:
            people.setdefault(read.signer(name), []).append(name)
        self.rest, self.usual, self.lids = {}, {}, {}
        for p, names in people.items():
            of = lambda k, names=names: [faces[n][k] for n in names]
            self.rest[p] = {
                k: np.median(np.concatenate(of("start_" + k)), 0)
                for k in ("brows", "shape", "jaw", "lips")
            }
            # Some people always sign with raised eyebrows or half closed eyes: that is theirs, not the sign's.
            high = [np.median(skull.heights(x - self.rest[p]["brows"]), 0) for x in of("brows")]
            self.usual[p] = np.median(high, 0) if len(names) >= 5 else np.zeros(2)
            self.lids[p] = min(float(np.median([np.median(filled(x)) for x in of("lids")])), 0.6)

    def brows(self, name):
        """(frames, 3): browDown, browInnerUp, browOuterUp. A frown, a raise, or only the inner ends up."""
        p = read.signer(name)
        high = self.head.heights(self.faces[name]["brows"] - self.rest[p]["brows"]) - self.usual[p]
        inner, outer = high.T
        down, up_in, up_out = self.brow
        x = np.zeros((len(inner), 3))
        x[:, 0] = np.maximum(-inner - QUIET, 0) / -down[0]
        x[:, 2] = np.maximum(np.minimum(inner, outer) - QUIET, 0) / up_out[1]
        x[:, 1] = np.maximum(inner - QUIET - x[:, 2] * up_out[0], 0) / up_in[0]
        return 0.95 * np.tanh(x / 0.95)

    def shut(self, name, fps):
        """1 in the frames where both eyes stay shut for longer than a blink (0.3 s). Blinks are left to the player."""
        z, usual = self.faces[name], self.lids[read.signer(name)]
        e = np.where(blurred(z), 0, filled(z["lids"]))
        n = z["at"][-1] + 1
        if np.percentile(e, 5) > 0.22:
            return np.zeros(n)  # Never seen open here: no telling.
        on = np.interp(np.arange(n), z["at"], (e - usual) / (1 - usual)) > 0.45
        on[: z["at"][0]] = False
        edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
        out = np.zeros(n)
        for a, b in edges.reshape(-1, 2):
            if b - a >= 0.3 * fps:
                out[a:b] = 1
        return out

    def weights(self, name, cover, fps):
        """{the avatar's shape: its weight in every frame of the recording}, up to the last frame that was read."""
        z = self.faces[name]
        i = np.arange(z["at"][-1] + 1)
        full = lambda x: np.interp(i, z["at"], x)
        hide = np.maximum(cover[: len(i)], (full(blurred(z).astype(float)) > 0.5)[:, None])
        smile = self.lips.solve(z, self.rest[read.signer(name)])
        w = dict(zip(calibrate.BROWS, self.brows(name).T, strict=True))
        w |= {k: smile[k] for k in ("mouthSmile", "mouthFrown")}
        for shape, x in w.items():
            # The face is kept as it was while a hand covers it or the picture is blurred.
            part, blur = (0, 0.02) if shape.startswith("mouth") else (1, 0.045)
            seen = hide[:, part] < 0.25
            x = np.interp(i, i[seen], full(x)[seen]) if seen.sum() > 2 else full(x)
            w[shape] = gaussian_filter1d(x, blur * fps, mode="nearest")
        closed = gaussian_filter1d(self.shut(name, fps), 0.05 * fps, mode="nearest")
        # What comes with a real frown.
        w |= {"eyeSquint": 0.4 * w["browDown"] * (1 - closed), "noseSneer": 0.2 * w["browDown"]}
        w["eyeBlink"] = closed
        keep = (
            "browDown",
            "browOuterUp",
            "eyeSquint",
            "noseSneer",
            "eyeBlink",
            "mouthSmile",
            "mouthFrown",
        )
        return {"browInnerUp": w["browInnerUp"]} | {k + s: w[k] for k in keep for s in BOTH}


def blurred(z):
    return z["sharp"] < 0.5 * np.median(z["sharp"])


def filled(x):
    """Frames where no face was found take the value of their neighbours."""
    ok = ~np.isnan(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]) if ok.any() else np.zeros(len(x))


def covered(name):
    """(frames, 2): share of the mouth and of the eyes that hands cover, from WiLoR's hand points; and frames per second."""
    with np.load(f"{paths.RUN}results/{name}.npz") as z:
        k, fps = z["pred_keypoints_2d"][:, :5], float(z["fps"])
        hands = (
            list(zip(z["hands_frame"].astype(int), z["hands_k2"], strict=True))
            if "hands_frame" in z.files
            else []
        )
    eyes = (k[:, 1] + k[:, 2]) / 2
    gap = np.median(np.linalg.norm(k[:, 1] - k[:, 2], axis=1))
    nose = np.median(k[:, 0] - eyes, axis=0)
    grid = lambda x, y, n, m: (
        gap * np.stack(np.meshgrid(np.linspace(*x, n), np.linspace(*y, m)), -1).reshape(-1, 2)
    )
    mouth, brows = (
        1.75 * nose + grid((-0.5, 0.5), (-0.4, 0.4), 9, 7),
        grid((-0.9, 0.9), (-0.5, 0.2), 13, 6),
    )
    out = np.zeros((len(k), 2))
    for f, points in hands:
        if f < len(k):
            for j, spots in enumerate((eyes[f] + mouth, eyes[f] + brows)):
                near = np.linalg.norm(spots[:, None] - points[None], axis=2).min(1) < 0.22 * gap
                out[f, j] = max(out[f, j], near.mean())
    return out, fps


def add(clip, weights, first, fps, natural, begins):
    """The clip with the face. It shows the recording from `begins` ms after frame `first`, `natural` ms of it in its own duration."""
    t = np.arange(0, clip["duration_ms"] + 1, 1000 / 30).astype(int)
    at = first + (begins + t * natural / clip["duration_ms"]) * fps / 1000
    tracks = {}
    for name, w in weights.items():
        v = np.clip(np.interp(at, np.arange(len(w)), w), 0, 1)
        if v.max() > 0.02:
            tracks[name] = [
                {"t_ms": int(a), "v": round(float(b), 3)} for a, b in zip(t, v, strict=True)
            ]
    return {**clip, "expression_tracks": tracks}


def main(every, pack, out, avatar):
    want, chosen = read.recordings(every)
    faces = {n: z for n in want if (z := read.load(n))}
    skull = head.Head()
    mouth = lips.Lips(skull, f"{paths.REPO}packs/asl-starter/avatars/{avatar}.glb")
    with np.load(f"{paths.RUN}faces/{avatar}.npz") as z:
        copier = Copier(faces, dict(z), mouth, skull)
    final, report = paths.read("final.json"), {}
    if out != pack:
        shutil.copytree(pack, out, dirs_exist_ok=True)
    for sign, name in chosen.items():
        path = f"{out}/clips/{sign}.signclip.json"
        if name not in faces or not os.path.exists(path):
            continue
        with open(path) as f:
            clip = json.load(f)
        cover, fps = covered(name)
        v = final[sign]
        clip = add(
            clip, copier.weights(name, cover, fps), want[name][0], fps, v["natural"], v["from"]
        )
        with open(path, "w") as f:
            json.dump(clip, f)
        strong = {
            k.removesuffix("Left"): max(q["v"] for q in t)
            for k, t in clip["expression_tracks"].items()
            if not k.endswith("Right")
        }
        report[sign] = {"recording": name} | dict(sorted(strong.items(), key=lambda q: -q[1]))
    with open(paths.RUN + "faces/report.json", "w") as f:
        json.dump(report, f, indent=1)
    print(
        len(report),
        "of",
        len(final),
        "signs have their signer's face; strongest shapes in run/faces/report.json",
    )


if __name__ == "__main__":
    main(*(os.path.abspath(p) for p in sys.argv[1:4]), sys.argv[4])
