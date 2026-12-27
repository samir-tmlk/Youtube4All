"""Download the chosen signers' videos (local use only) into run/videos: python fetch.py [SIGN,SIGN...]"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import paths

RUN = paths.RUN
import body

os.makedirs(RUN + "videos", exist_ok=True)
picks = json.load(open(RUN + os.environ.get("PICKS", "picks.json")))
want = {picks[s]["name"] for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else picks)}
signs = [s["sign_id"] for s in json.load(open(paths.BASE + "manifest.json"))["signs"]]
first = (
    json.load(open(paths.DATA + "takes.json")) if os.path.exists(paths.DATA + "takes.json") else {}
)  # Recordings to put first, chosen by hand
f = RUN + "names.json"
from remotezip import RemoteZip

opened = lambda: RemoteZip(body.URL, support_suffix_range=False)
if not os.path.exists(f):
    with opened() as z:
        json.dump(body.all_takes(z, first, signs, 5, True), open(f, "w"))
names = json.load(open(f))
todo = sorted(n for n in want if not os.path.exists(RUN + f"videos/{n}.mp4"))
lost = [n for n in todo if n not in names]


def part(some):
    if not some:
        return 0
    with opened() as z:
        for n in some:
            local = paths.REPO + f"datasets/asl-citizen/videos/{n}.mp4"
            data = (
                open(local, "rb").read()
                if os.path.exists(local)
                else z.read(f"ASL_Citizen/videos/{names[n]}")
            )
            open(RUN + "videos/part-" + n, "wb").write(data)
            os.rename(RUN + "videos/part-" + n, RUN + f"videos/{n}.mp4")
    return len(some)


todo = [n for n in todo if n in names]
with ThreadPoolExecutor(6) as e:
    print(
        sum(e.map(part, [todo[i::6] for i in range(6)])),
        "downloaded; names",
        len(names),
        "not found",
        lost,
    )
