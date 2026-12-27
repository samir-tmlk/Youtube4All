"""The doubtful signs as a local page: signer, new avatar, today's avatar, and the other version if there is one.
python review.py FILM_FOLDER SIGN,SIGN..."""

import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import paths

RUN = paths.RUN
T = os.path.abspath(paths.DATA + "..") + "/"
B = T + "studio/doubts/"
film, signs = sys.argv[1], sys.argv[2].split(",")
picks, other, why = (json.load(open(RUN + f)) for f in ("picks.json", "other.json", "doubts.json"))
os.makedirs(B + "v", exist_ok=True)
rec = {k: {} for k in ("new", "oth", "now")}
for k in rec:  # Later films (newz0...) replace earlier ones.
    for m in sorted(glob.glob(f"{film}/{k}*/manifest.json")):
        for r in json.load(open(m))["signs"]:
            rec[k][r["sign_id"]] = (f"{os.path.dirname(m)}/{r['sign_id']}.mp4", r["stroke"])
enc = [
    "-an",
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "21",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
]
stroke = lambda pack, s: json.load(open(f"{T}packs/{pack}/clips/{s}.signclip.json"))["stroke"]


def cut(src, st, out, view):
    a, L = st["start_ms"] / 1000 - 0.4, (st["end_ms"] - st["start_ms"]) / 1000 + 0.8
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-ss",
            f"{max(0, a):.3f}",
            "-i",
            src,
            "-vf",
            f"tpad=start_duration={max(0, -a):.3f}:start_mode=clone:stop_duration=2:stop_mode=clone,{view},scale=440:440,fps=30",
            "-t",
            f"{L:.3f}",
            *enc,
            out,
        ],
        check=True,
    )


def one(s):
    square, avatar = "crop='min(iw,ih)':'min(iw,ih)'", "crop=500:500:110:20"

    def pair(p, pack, kind, a, b):
        cut(
            RUN + f"videos/{p['name']}.mp4",
            stroke(pack, s),
            f"{B}v/{s}-{a}.mp4",
            square + (",hflip" if p["mirror"] else ""),
        )
        cut(*rec[kind][s], f"{B}v/{s}-{b}.mp4", avatar)

    pair(picks[s], "asl-run1", "new", "signer", "new")
    cut(*rec["now"][s], f"{B}v/{s}-today.mp4", avatar)
    if s in other:
        pair(other[s], "asl-run1-other", "oth", "signer2", "new2")


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as e:
        list(e.map(one, signs))
    items = [
        {
            "s": s,
            "two": s in other,
            "why": why.get(s, []) if s not in other else ["two versions of this sign exist"],
        }
        for s in signs
    ]
    page = open(paths.HERE + "review.html").read().replace("__ITEMS__", json.dumps(items))
    open(B + "index.html", "w").write(page)
    print(len(items), "signs on the page,", sum(x["two"] for x in items), "with two versions")
