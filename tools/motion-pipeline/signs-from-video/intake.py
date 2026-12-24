"""Check the zips of a Colab run and unpack them: python intake.py OUT_FOLDER ZIP_OR_FOLDER...
Google Drive packs a downloaded folder into its own zip, so zips inside zips are opened too."""

import collections
import io
import os
import sys
import zipfile

import numpy as np

out, sources = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
seen, bad, no_hands, dup, zips = {}, {}, [], [], 0


def check(data):
    z = np.load(io.BytesIO(data))
    n = len(z["mhr_model_params"])
    if not n:
        return "no frames", True
    for k in ("mhr_model_params", "shape_params", "pred_keypoints_2d", "pred_cam_t"):
        if len(z[k]) != n:
            return f"{k} has {len(z[k])} of {n} frames", True
        if not np.isfinite(z[k]).all():
            return f"{k} has invalid numbers", True
    return None, "hands_frame" in z.files and len(z["hands_frame"]) > 0


def read(source):
    global zips
    with zipfile.ZipFile(source) as z:
        for item in z.infolist():
            name = os.path.basename(item.filename)
            if name.endswith(".zip"):
                read(io.BytesIO(z.read(item)))
            elif name.endswith(".npz"):
                data = z.read(item)  # Also verifies the checksum.
                if name in seen:
                    dup.append(name)
                    continue
                seen[name] = len(data)
                problem, hands = check(data)
                if problem:
                    bad[name] = problem
                    continue
                if not hands:
                    no_hands.append(name)
                with open(os.path.join(out, name), "wb") as f:
                    f.write(data)
        zips += any(i.filename.endswith(".npz") for i in z.infolist())


for s in sources:
    for path in (
        [os.path.join(r, f) for r, _, fs in os.walk(s) for f in fs if f.endswith(".zip")]
        if os.path.isdir(s)
        else [s]
    ):
        read(path)
signs = collections.Counter(n.split("~")[0] for n in seen)
print(
    f"{zips} zips, {len(seen)} videos, {len(signs)} signs, signers per sign: {dict(sorted(collections.Counter(signs.values()).items()))}"
)
print(
    f"unusable {len(bad)}: {bad}\nwithout hands {len(no_hands)}: {no_hands[:20]}\ntwice {len(dup)}"
)
