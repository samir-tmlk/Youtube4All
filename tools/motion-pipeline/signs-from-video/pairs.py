"""Blind page that tests rank.py against a person's eye: two avatar versions of one sign, from two signers, beside a real third signer.
python pairs.py PACK plan [N]  chooses the pairs, half with a clear winner for rank.py and half close, and writes pairs.json
python pairs.py PACK page FILM  makes the page from FILM/a0..., FILM/b0... (pairs.sh films them)
python pairs.py PACK score VOTES.json  says how often rank.py and the votes agree"""

import json
import os
import random
import sys

import paths

RUN = paths.RUN
pack = os.path.abspath(sys.argv[1]) + "/"
does = sys.argv[2]
ROUND = os.environ.get("ROUND", "1")
B = paths.STUDIO + ("pairs/" if ROUND == "1" else f"pairs{ROUND}/")
PLAN = "pairs-round" + ROUND + ".json"


def plan(n):
    rank = json.load(open(pack + "rank.json"))
    mix = random.Random(7)
    signs = {}
    for g, rows in rank.items():
        if len(rows) >= 4:
            signs.setdefault(g.split("__")[0], []).append(g)
    names = sorted(signs)
    mix.shuffle(names)
    out = []
    for i, s in enumerate(names[:n]):
        rows = rank[mix.choice(sorted(signs[s]))]
        good = rows[0]
        other = rows[-1] if i % 2 == 0 else rows[1]
        real = next(r for r in rows if r not in (good, other))
        a, b = mix.sample([good, other], 2)
        out.append(
            {
                "sign": s,
                "a": a["key"],
                "b": b["key"],
                "real": real["name"],
                "points": [a["points"], b["points"]],
                "clear": i % 2 == 0,
            }
        )
    mix.shuffle(out)
    json.dump(out, open(RUN + PLAN, "w"), indent=1)
    # The third signers' videos, in the form fetch.py reads.
    json.dump({p["sign"]: {"name": p["real"]} for p in out}, open(RUN + "pairs-real.json", "w"))
    print(len(out), "pairs")


def plan2():
    """Signs not judged yet. 20 pairs of two signers played in the same time, with clearly different finger scores, so that only the signing
    differs. 10 pairs of one version against itself 1.5 times slower, so that only the speed differs."""
    rank = json.load(open(pack + "rank2.json"))
    mix = random.Random(12)
    seen = {p["sign"] for p in json.load(open(RUN + "pairs-round1.json"))}
    best, out = {}, []
    for g, rows in rank.items():
        s = g.split("__")[0]
        f = sorted(rows, key=lambda r: r["why"].get("fingers", 0))
        f = [r for r in f if not r["why"].get("defects", 0) > 0.6 and 450 <= r["ms"] <= 2200]
        if s in seen or len(f) < 4 or any("missing" in h for r in f for h in r["hands"]):
            continue
        lo, hi = f[0], f[-1]
        d = hi["why"].get("fingers", 0) - lo["why"].get("fingers", 0)
        if max(lo["ms"], hi["ms"]) < 2 * min(lo["ms"], hi["ms"]) and d > best.get(s, (0,))[0]:
            best[s] = (d, lo, hi, f[1])
    order = sorted(best, key=lambda s: -best[s][0])
    fingers = order[:20]
    rest = [s for s in order[20:] if 500 <= best[s][1]["ms"] <= 1300]
    speed = mix.sample(rest, 10)
    for i, s in enumerate(fingers + speed):
        d, lo, hi, other = best[s]
        if i < 20:
            t = round((lo["ms"] * hi["ms"]) ** 0.5)
            v = [(f"{lo['key']}@{t}", "fingers"), (f"{hi['key']}@{t}", "")]
        else:
            v = [(f"{lo['key']}@{round(1.5 * lo['ms'])}", "slower"), (lo["key"], "")]
        if i % 2:
            v.reverse()
        out.append(
            {
                "sign": s,
                "a": v[0][0],
                "b": v[1][0],
                "expected": "A" if v[0][1] else "B",
                "kind": "fingers" if i < 20 else "speed",
                "real": other["name"],
            }
        )
    mix.shuffle(out)
    json.dump(out, open(RUN + PLAN, "w"), indent=1)
    json.dump({p["sign"]: {"name": p["real"]} for p in out}, open(RUN + "pairs-real.json", "w"))
    print(len(out), "pairs", [(p["sign"], p["kind"]) for p in out])


def page(film):
    import glob
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    sys.argv = ["x", "", "x"]
    import review as V

    os.makedirs(B + "v", exist_ok=True)
    every = pickle.load(open(pack + "every.pkl", "rb"))
    span = {r["pick"]["name"]: (r["span"], r["pick"]["mirror"]) for r in every.values()}
    pairs = json.load(open(RUN + PLAN))
    shot = {
        (k, r["sign_id"]): (f"{os.path.dirname(m)}/{r['sign_id']}.mp4", r["stroke"])
        for k in "ab"
        for m in glob.glob(f"{film}/{k}?/manifest.json")
        for r in json.load(open(m))["signs"]
    }

    def one(x):
        i, p = x
        src = RUN + f"videos/{p['real']}.mp4"
        fps = cv2.VideoCapture(src).get(5) or 30
        (lo, hi), flip = span[p["real"]]
        V.cut(
            src,
            {"start_ms": lo * 1000 / fps, "end_ms": hi * 1000 / fps},
            f"{B}v/{i}-real.mp4",
            "crop='min(iw,ih)':'min(iw,ih)'" + (",hflip" if flip else ""),
        )
        for k in "ab":
            V.cut(*shot[k, p["sign"]], f"{B}v/{i}-{k}.mp4", "crop=500:500:110:20")
        return p["sign"]

    with ThreadPoolExecutor(4) as e:
        signs = list(e.map(one, enumerate(pairs)))
    open(B + "index.html", "w").write(
        open(paths.HERE + "pairs.html")
        .read()
        .replace("__SIGNS__", json.dumps(signs))
        .replace("K='pairs-1'", f"K='pairs-{ROUND}'")
    )
    print(len(signs), "pairs on the page")


def score(f):
    votes = json.load(open(f))
    pairs = {p["sign"]: p for p in json.load(open(RUN + PLAN))}
    if ROUND != "1":
        for kind in ("fingers", "speed"):
            v = [
                (votes[s], p["expected"])
                for s, p in pairs.items()
                if p["kind"] == kind and votes.get(s) in ("A", "B")
            ]
            print(
                kind,
                "expected one chosen",
                sum(a == b for a, b in v),
                "of",
                len(v),
                "| same or wrong:",
                {
                    s: votes.get(s)
                    for s, p in pairs.items()
                    if p["kind"] == kind and votes.get(s) not in ("A", "B")
                },
            )
        return
    for name, want in (("clear", True), ("close", False)):
        v = [
            (votes[s], p)
            for s, p in pairs.items()
            if p["clear"] == want and votes.get(s) in ("A", "B")
        ]
        ok = [(x == "A") == (p["points"][0] < p["points"][1]) for x, p in v]
        print(
            f"{name}: agrees on {sum(ok)} of {len(ok)}; same",
            sum(votes.get(s) == "=" for s, p in pairs.items() if p["clear"] == want),
            "both wrong",
            sum(votes.get(s) == "X" for s, p in pairs.items() if p["clear"] == want),
            "| disagrees:",
            [p["sign"] for (x, p), y in zip(v, ok) if not y],
        )


{
    "plan2": plan2,
    "plan": lambda: plan(int(sys.argv[3]) if len(sys.argv) > 3 else 40),
    "page": lambda: page(sys.argv[3]),
    "score": lambda: score(sys.argv[3]),
}[does]()
