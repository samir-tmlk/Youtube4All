"""One self-contained page for fluent signers: avatar clips alone, "which sign is this?". python signers.py FILM SIGN,SIGN... [FACE_FILM SIGN,...]
The page never contains the sign names; the key stays in signers-key.json. FACE_FILM adds pairs with and without facial expression."""

import base64
import glob
import json
import os
import random
import re
import sys
import tempfile

import paths

RUN = paths.RUN
film, signs = sys.argv[1], sys.argv[2].split(",")
face = (sys.argv[3], sys.argv[4].split(",")) if len(sys.argv) > 4 else None
sys.argv = ["x", "", "x"]
import review as V

B = V.T + "studio/signers/"
os.makedirs(B, exist_ok=True)
mix = random.Random(11)
mix.shuffle(signs)


def clip(root, s):
    f, st = next(
        (f"{os.path.dirname(m)}/{s}.mp4", r["stroke"])
        for m in glob.glob(root + "/new*/manifest.json")
        for r in json.load(open(m))["signs"]
        if r["sign_id"] == s
    )
    with tempfile.TemporaryDirectory() as t:
        V.cut(f, st, t + "/c.mp4", "crop=440:440:140:100")
        return "data:video/mp4;base64," + base64.b64encode(open(t + "/c.mp4", "rb").read()).decode()


pairs, key = [], {"clips": signs, "faces": [], "faces_shown": face[1] if face else []}
for s in face[1] if face else []:
    side = mix.choice("ab")
    a, b = clip(face[0], s), clip(film, s)
    pairs.append({"sign": s, "a": a if side == "a" else b, "b": b if side == "a" else a})
    key["faces"].append({"sign": s, "with_face": "left" if side == "a" else "right"})
h = (
    open(paths.HERE + "signers.html")
    .read()
    .replace("__CLIPS__", json.dumps([clip(film, s) for s in signs]))
    .replace("__FACES__", json.dumps(pairs))
)
open(B + "index.html", "w").write(h)
json.dump(key, open(RUN + "signers-key.json", "w"))
print(len(signs), "clips,", len(pairs), "face pairs,", round(len(h) / 1e6, 1), "MB; key:", signs)
left = re.sub(r"base64,[A-Za-z0-9+/=]+", "", h)
assert not any(s in left for s in signs if s not in key["faces_shown"]), (
    "a sign name is in the page"
)
