"""Reads the signers' faces: python -m faces.read EVERY_PACK  -> run/faces/read/RECORDING.npz

For each signer that choose_final.py kept: the recordings of the chosen signs, and a few more if there are not enough to know that signer's
usual face. Videos that are not in run/videos/ are downloaded from ASL Citizen; put your own there as run/videos/RECORDING.mp4.

SMIRK reads the eyebrows, SHeaP the shape of the mouth in depth, and FAN the outline of the lips. All three often miss closed eyes, so
MediaPipe's score is used for that, and for nothing else."""

import collections
import csv
import io
import os
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

import paths
from faces import models

RUN, OUT, VIDEOS = paths.RUN, paths.RUN + "faces/read/", paths.RUN + "videos/"
#: Recordings of a signer that show what is usual for them.
ENOUGH = 8
#: Read one after the other, so that only one large model is in memory.
PARTS = ("eyes", "depth", "lips")
START = slice(2, 7, 2)  # Pictures from before the hands come up.
_tools = {}


def recordings(every):
    """{recording: first and last frame of the sign}, and {sign: its chosen recording}."""
    with open(every + "/every.pkl", "rb") as f:
        spans = {k: v["span"] for k, v in pickle.load(f).items() if "span" in v}
    final, choice = paths.read("final.json"), paths.read("choice.json")
    name = {}
    for sign, versions in choice.items():
        for gloss, takes in versions.items():
            for take in takes:
                key = f"{sign}__{gloss}__{take['name'].split('~')[2]}"
                if key in spans:
                    name[key] = take["name"]
    chosen = {s: name[v["key"]] for s, v in final.items() if v["key"] in name}
    span = {n: spans[k] for k, n in name.items()}
    count = collections.Counter(signer(n) for n in set(chosen.values()))
    want = dict.fromkeys(chosen.values())
    for n in sorted(span):
        if n not in want and 0 < count[signer(n)] < ENOUGH:
            want[n] = None
            count[signer(n)] += 1
    return {n: span[n] for n in want}, chosen


def signer(recording):
    return recording.split("~")[2]


def frames_in(path):
    c = cv2.VideoCapture(path)
    n = 0
    while c.grab():
        n += 1
    return n


def fetch(names):
    """Downloads missing videos. A signer can have several videos of a sign: the right one has as many frames as the reading of the body."""
    names = [n for n in names if not os.path.exists(f"{VIDEOS}{n}.mp4")]
    if not names:
        return
    import body  # Knows where ASL Citizen is.

    os.makedirs(VIDEOS, exist_ok=True)
    safe = lambda gloss: re.sub(r"[^A-Za-z0-9_-]", "-", gloss)
    files = collections.defaultdict(list)
    with body.open_archive() as z:
        for split in ("train", "val", "test"):
            text = z.read(f"ASL_Citizen/splits/{split}.csv").decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(text)):
                files[safe(row["Gloss"]), row["Participant ID"]].append(row["Video file"])

    def part(some):
        lost = []
        with body.open_archive() as z:
            for n in some:
                _, gloss, person = n.split("~")[:3]
                with np.load(f"{RUN}results/{n}.npz") as r:
                    long = len(r["pred_keypoints_2d"])
                target = f"{VIDEOS}{n}.part.mp4"
                for video in files[gloss, person]:
                    with open(target, "wb") as f:
                        f.write(z.read("ASL_Citizen/videos/" + video))
                    if frames_in(target) == long:
                        os.replace(target, f"{VIDEOS}{n}.mp4")
                        break
                else:
                    lost.append(n)
        return lost

    print(len(names), "videos to download", flush=True)
    with ThreadPoolExecutor(6) as pool:
        parts = pool.map(part, [names[i::6] for i in range(min(6, len(names)))])
        lost = [n for some in parts for n in some]
    if lost:
        print("no video found, these signs keep their face:", *lost)


def crops(name, stop):
    """224 x 224 pictures of the face. SAM 3D Body's eyes, ears and nose give the place; the size stays the same during the sign."""
    with np.load(f"{RUN}results/{name}.npz") as z:
        k, solid = z["pred_keypoints_2d"][:, :5], z["pred_keypoints_3d"][:, :5]
    eyes = (k[:, 1] + k[:, 2]) / 2
    flat = np.linalg.norm(solid[:, 1, :2] - solid[:, 2, :2], axis=1)
    scale = np.median(np.linalg.norm(k[:, 1] - k[:, 2], axis=1) / np.maximum(flat, 1e-6))
    half = 2.0 * scale * np.median(np.linalg.norm(solid[:, 1] - solid[:, 2], axis=1))
    middle = eyes + 0.75 * np.median(k[:, 0] - eyes, axis=0)
    video, out = cv2.VideoCapture(f"{VIDEOS}{name}.mp4"), []
    for m in middle[:stop]:
        ok, picture = video.read()
        if not ok:
            break
        out.append(crop(picture, m, half))
    return np.array(out)


def crop(picture, middle, half):
    z = 112 / half
    move = np.array([[z, 0, 112 - middle[0] * z], [0, z, 112 - middle[1] * z]])
    return cv2.warpAffine(picture, move, (224, 224), flags=cv2.INTER_AREA)


def smirk(pictures):
    """(frames, 50): SMIRK's expression for pictures of a face, as OpenCV gives them.

    Only the part of SMIRK that reads the expression is loaded (its code is MIT, (c) 2024 George Retsinas)."""
    import timm
    import torch

    if "smirk" not in _tools:
        torch.set_num_threads(2)
        w = torch.load(models.file("SMIRK_em1.pt"), map_location="cpu", weights_only=True)
        name = "tf_mobilenetv3_large_minimal_100"
        seen = timm.create_model(name, pretrained=False, features_only=True).eval()
        last = torch.nn.Linear(seen.feature_info[-1]["num_chs"], 55)
        for part, start in ((seen, "encoder."), (last, "expression_layers.0.")):
            start = "smirk_encoder.expression_encoder." + start
            part.load_state_dict({k[len(start) :]: v for k, v in w.items() if k.startswith(start)})
        _tools["smirk"] = seen, last
    seen, last = _tools["smirk"]
    x = torch.from_numpy(np.asarray(pictures)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        y = torch.cat([last(seen(b)[-1].mean((2, 3))) for b in x.split(32)]).numpy()
    return y[:, :50]  # The jaw and the eyelids follow.


def eyelids(pictures):
    """How closed the more open eye is in each picture, by MediaPipe; NaN where it finds no face."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if "eyes" not in _tools:
        _tools["eyes"] = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=models.file("face_landmarker.task")),
                output_face_blendshapes=True,
                min_face_detection_confidence=0.3,
            )
        )
    out = []
    for p in pictures:
        rgb = cv2.cvtColor(cv2.resize(p, (448, 448)), cv2.COLOR_BGR2RGB)
        found = _tools["eyes"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        score = {c.category_name: c.score for c in (found.face_blendshapes or [[]])[0]}
        out.append(min(score.get("eyeBlink" + s, np.nan) for s in ("Left", "Right")))
    return np.array(out)


def job(a):
    """Everything but the mouth, for one recording."""
    name, (low, high) = a
    low = max(low - 4, 0)
    x = crops(name, high + 5)
    at = np.arange(low, len(x), 2)
    if len(at) < 3 or len(x) < 7:
        print(name, "is too short")
        return
    face = x[at]
    sharp = [cv2.Laplacian(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for p in face]
    out = {"at": at, "sharp": np.array(sharp), "lids": eyelids(face)}
    save("eyes", name, out | {"brows": smirk(face), "start_brows": smirk(x[START])})


def save(part, name, values):
    os.makedirs(OUT + part, exist_ok=True)
    np.savez(f"{OUT}{part}/{name}.part.npz", **values)
    os.replace(f"{OUT}{part}/{name}.part.npz", f"{OUT}{part}/{name}.npz")


def missing(part, names):
    return [n for n in names if not os.path.exists(f"{OUT}{part}/{n}.npz")]


def load(name):
    """All that was read in a recording, or nothing if a part is missing."""
    out = {}
    for part in PARTS:
        if missing(part, [name]):
            return None
        with np.load(f"{OUT}{part}/{name}.npz") as z:
            out |= dict(z)
    return out


def device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def batches(x, size=4):
    """Always the same number of pictures: Apple's graphics library keeps memory for every new size it sees."""
    import torch

    x = torch.from_numpy(np.asarray(x)).permute(0, 3, 1, 2).float() / 255
    for b in x.split(size):
        full = torch.cat([b, b[-1:].expand(size - len(b), -1, -1, -1)])
        yield full.to(device()), len(b)


def sheap(pictures):
    """SHeaP's expression (100 numbers) and jaw (3) in each picture."""
    import torch

    if "sheap" not in _tools:
        net = torch.jit.load(models.file("SHeaP_expressive.pt"), map_location="cpu")
        _tools["sheap"] = net.eval().to(device())
    out = {"expr": [], "jaw_pose": []}
    with torch.no_grad():
        for b, n in batches(pictures[..., ::-1].copy()):
            o = _tools["sheap"](b)
            for k, v in out.items():
                v.append(o[k][:n].cpu().numpy())
    return {"shape": np.concatenate(out["expr"]), "jaw": np.concatenate(out["jaw_pose"])}


def lips(pictures):
    """(frames, 5): lips apart, upper and lower lip thickness, width, and height of the corners over the middle, as shares of the
    distance between the outer eye corners. Read by FAN."""
    import torch
    from face_alignment.models import FAN
    from face_alignment.utils import crop as window

    if "fan" not in _tools:
        w = torch.load(models.file("2DFAN4.pth.tar"), map_location="cpu", weights_only=True)
        net = FAN(4)
        net.load_state_dict(w)
        _tools["fan"] = net.eval().to(device())
    # The box FAN expects for a face from (45, 40) to (180, 195) in the picture.
    middle, scale = torch.tensor([112.5, 98.9]), 290 / 195
    points = []
    x = np.stack([window(p[..., ::-1].copy(), middle, scale) for p in pictures])
    with torch.no_grad():
        for b, n in batches(x):
            heat = _tools["fan"](b)
            heat = heat[-1] if isinstance(heat, (list, tuple)) else heat
            points.append(middle.numpy() + (peaks(heat[:n].cpu().numpy()) / 64 - 0.5) * 200 * scale)
    return {"lips": np.array([measures(p) for p in np.concatenate(points)])}


def peaks(heat, r=2):
    """The middle of each peak, in cells: finer than the highest cell alone."""
    n, k, h, w = heat.shape
    y, x = np.divmod(heat.reshape(n, k, -1).argmax(-1), w)
    y, x = np.clip(y, r, h - r - 1), np.clip(x, r, w - r - 1)
    d = np.arange(-r, r + 1)
    i, j = np.ogrid[:n, :k]
    near = heat[
        i[..., None, None],
        j[..., None, None],
        y[..., None, None] + d[:, None],
        x[..., None, None] + d,
    ]
    near = np.maximum(near, 0) ** 1.5
    near /= np.maximum(near.sum((2, 3), keepdims=True), 1e-9)
    return np.stack([x + (near * d).sum((2, 3)), y + (near * d[:, None]).sum((2, 3))], -1) + 0.5


def measures(p):
    apart = lambda a, b: np.linalg.norm(p[a] - p[b])
    eyes = apart(36, 45)
    along = (p[45] - p[36]) / eyes
    corners = (p[48] + p[54] - p[62] - p[66]) / 2 @ np.array([along[1], -along[0]])
    return np.array([apart(62, 66), apart(51, 62), apart(66, 57), apart(48, 54), corners]) / eyes


def mouths(part, reader, names, chosen):
    """The mouth of each chosen recording; of the others, only how it rests."""
    todo = missing(part, names)
    for i, name in enumerate(todo, 1):
        with np.load(f"{OUT}eyes/{name}.npz") as z:
            at = z["at"]
        x = crops(name, at[-1] + 1)
        found = reader(np.concatenate([x[START], x[at if name in chosen else at[:0]]]))
        save(
            part,
            name,
            {"start_" + k: v[:3] for k, v in found.items()} | {k: v[3:] for k, v in found.items()},
        )
        if i % 50 == 0 or i == len(todo):
            print(f"{part}: {i} of {len(todo)}", flush=True)


if __name__ == "__main__":
    want, chosen = recordings(os.path.abspath(sys.argv[1]))
    if sys.argv[2:]:  # The mouth: in its own process, which gives all its memory back.
        names = [n for n in want if not missing("eyes", [n])]
        mouths(
            sys.argv[2], {"depth": sheap, "lips": lips}[sys.argv[2]], names, set(chosen.values())
        )
    else:
        fetch(want)
        todo = [(n, want[n]) for n in missing("eyes", want) if os.path.exists(f"{VIDEOS}{n}.mp4")]
        with ProcessPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
            list(pool.map(job, todo))
        print("eyes:", len(want) - len(missing("eyes", want)), "of", len(want), "recordings")
