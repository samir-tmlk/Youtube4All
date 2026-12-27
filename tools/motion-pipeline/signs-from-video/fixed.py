"""Local page to judge corrected signs: signer, corrected avatar, and the version judged before when it was filmed.
python fixed.py NEW_FILM OLD_FILM SIGN,SIGN..."""

import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2

new, old, signs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
sys.argv = [sys.argv[0], new, sys.argv[3]]
import review as V

B = V.T + "studio/fixed/"
os.makedirs(B + "v", exist_ok=True)
built = json.load(open(V.RUN + "built.json"))
votes = json.load(open(V.RUN + "votes-doubts.json"))
votes = votes.get("votes", votes)


def films(root, kind):
    return {
        r["sign_id"]: (f"{os.path.dirname(m)}/{r['sign_id']}.mp4", r["stroke"])
        for m in sorted(glob.glob(f"{root}/{kind}*/manifest.json"))
        for r in json.load(open(m))["signs"]
    }


now, was, other = films(new, "new"), films(old, "new"), films(old, "oth")
square = "crop='min(iw,ih)':'min(iw,ih)'"
avatar = "crop=500:500:110:20"


def one(s):
    p = V.picks[s]
    src = V.RUN + f"videos/{p['name']}.mp4"
    fps = cv2.VideoCapture(src).get(5) or 30
    lo, hi = built[s][1]
    V.cut(
        src,
        {"start_ms": lo * 1000 / fps, "end_ms": hi * 1000 / fps},
        f"{B}v/{s}-signer.mp4",
        square + (",hflip" if p["mirror"] else ""),
    )
    V.cut(*now[s], f"{B}v/{s}-new.mp4", avatar)
    before = (other if str(votes.get(s)) == "2" else was).get(s)
    if before:
        V.cut(*before, f"{B}v/{s}-today.mp4", avatar)
    return {"s": s, "two": False, "old": bool(before)}


with ThreadPoolExecutor(4) as e:
    items = list(e.map(one, signs))
h = open(V.paths.HERE + "review.html").read()


def r(a, b):
    global h
    assert h.count(a) == 1, a
    h = h.replace(a, b)


r("Doubtful signs</title>", "Corrected signs</title>")
r("K='doubts-1'", "K='fixed-3'")
r("Today's avatar</figcaption>", "Before the correction</figcaption>")
r('<figcaption id="c1">New avatar<', '<figcaption id="c1">Corrected avatar<')
r(
    "['signer','new','today',...(L[i].two?['signer2','new2']:[])]",
    "['signer','new',...(L[i].old?['today']:[])]",
)
r(
    "'Why it is here: '+x.why.join('; ')",
    "x.old?'':'Not filmed before the correction, so there is nothing to compare with.'",
)
r("x.two?'New avatar, version 1':'New avatar'", "'Corrected avatar'")
r(
    "$('two').hidden=$('b2').hidden=!x.two;",
    "$('two').hidden=$('b2').hidden=true;$('today').parentNode.hidden=!x.old;",
)
r(
    '<button data-v="T">3 &middot; Today\'s is better</button><button data-v="X">4 &middot; Wrong</button><button data-v="?">5 &middot; Not sure</button>',
    '<button data-v="C">2 &middot; Contact is wrong</button><button data-v="E">3 &middot; Ending is wrong</button><button data-v="X">4 &middot; Something else is wrong</button><button data-v="?">5 &middot; Not sure</button>',
)
r("{1:'1',2:'2',3:'T',4:'X',5:'?'}", "{1:'1',2:'C',3:'E',4:'X',5:'?'}")
open(B + "index.html", "w").write(h.replace("__ITEMS__", json.dumps(items)))
print(items)
