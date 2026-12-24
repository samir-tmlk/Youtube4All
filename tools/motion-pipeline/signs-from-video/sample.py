"""Page for a random sample of never judged signs: is the avatar's version good? python sample.py plan N | page FILM"""

import json
import os
import random
import sys

import paths

RUN = paths.RUN
B = paths.STUDIO + "check/"
does, arg = sys.argv[1:3]
final = json.load(open(RUN + "final.json"))
if does == "plan":
    new = sorted(s for s, v in final.items() if v["how"] == "clearest signer")
    old = {s for f in ("votes-doubts.json",) for s in paths.read(f, {"votes": {}})["votes"]}
    new = [s for s in new if s not in old]
    pick = random.Random(24).sample(new, min(int(arg), len(new)))
    json.dump(pick, open(RUN + "sample.json", "w"))
    names = {s: final[s]["key"].split("__") for s in pick}
    json.dump(
        {
            s: {
                "name": json.load(open(paths.PACKS + "asl-every/rank.json"))["__".join(k[:2])]
                and next(
                    r["name"]
                    for r in json.load(open(paths.PACKS + "asl-every/rank.json"))["__".join(k[:2])]
                    if r["key"] == final[s]["key"]
                )
            }
            for s, k in names.items()
        },
        open(RUN + "sample-videos.json", "w"),
    )
    print(len(new), "never judged; sample:", *pick)
else:
    import glob
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    sys.argv = ["x", "", "x"]
    import review as V

    os.makedirs(B + "v", exist_ok=True)
    every = pickle.load(open(paths.PACKS + "asl-every/every.pkl", "rb"))
    signs = json.load(open(RUN + "sample.json"))
    shot = {
        r["sign_id"]: (f"{os.path.dirname(m)}/{r['sign_id']}.mp4", r["stroke"])
        for m in glob.glob(f"{arg}/f?/manifest.json")
        for r in json.load(open(m))["signs"]
    }

    def one(x):
        i, s = x
        r = every[final[s]["key"]]
        src = RUN + f"videos/{r['pick']['name']}.mp4"
        fps = cv2.VideoCapture(src).get(5) or 30
        lo, hi = r["span"]
        V.cut(
            src,
            {"start_ms": lo * 1000 / fps, "end_ms": hi * 1000 / fps},
            f"{B}v/{i}-real.mp4",
            "crop='min(iw,ih)':'min(iw,ih)'" + (",hflip" if r["pick"]["mirror"] else ""),
        )
        V.cut(*shot[s], f"{B}v/{i}-a.mp4", "crop=440:440:140:100")

    with ThreadPoolExecutor(4) as e:
        list(e.map(one, enumerate(signs)))
    h = open(paths.HERE + "pairs.html").read()

    def r(a, b):
        global h
        assert h.count(a) == 1, a
        h = h.replace(a, b)

    r("Which avatar signs better?", "Is this sign good?")
    r(
        "Which avatar would be easier to recognize as this sign? The person is a different signer, so small differences in style are normal.",
        "Does the avatar copy this signer well? Judge the hands, arms and movement only: the face is not animated yet.",
    )
    r("repeat(3,1fr)", "repeat(2,minmax(0,430px))")
    r("<figure><figcaption>Avatar A</figcaption>", "<figure><figcaption>Avatar</figcaption>")
    r(
        '<figure><figcaption>Avatar B</figcaption><video id="b" muted loop autoplay playsinline></video></figure>',
        "",
    )
    r("['real','a','b']", "['real','a']")
    r(
        '<button data-v="A">1 &middot; A is better</button><button data-v="B">2 &middot; B is better</button><button data-v="=">3 &middot; Both are fine</button><button data-v="X">4 &middot; Both are wrong</button><button data-v="?">5 &middot; Not sure</button>',
        '<button data-v="1">1 &middot; Good</button><button data-v="2">2 &middot; Small flaw, still clear</button><button data-v="3">3 &middot; Wrong</button><button data-v="?">4 &middot; Not sure</button>',
    )
    r("{1:'A',2:'B',3:'=',4:'X',5:'?'}", "{1:'1',2:'2',3:'3',4:'?'}")
    r("K='pairs-1'", "K='check-1'")
    r(".row figure:first-child{grid-column:1/-1}", "")
    open(B + "index.html", "w").write(h.replace("__SIGNS__", json.dumps(signs)))
    print(len(signs), "signs on the page")
