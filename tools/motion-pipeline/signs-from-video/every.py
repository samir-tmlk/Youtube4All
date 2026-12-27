"""Build the avatar's version of every recording, not only the chosen one, and measure each: python every.py OUT_PACK [SIGNS].
Writes OUT_PACK (one clip per recording, named SIGN__VERSION__SIGNER) and OUT_PACK/every.pkl. rank.py then orders them."""

import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import build as B
import onbody
import placed

M = B.M


def job(a):
    key, sign, pick, path, out, row = a
    tmp = f"{out}tmp/{key}/"
    clip = f"{out}clips/{key}.signclip.json"
    try:
        os.makedirs(tmp + "clips", exist_ok=True)
        kinds = B.touches(pick)
        _, (long, span, gap) = B.build(
            (sign, pick, path, tmp, None, row["active"], row["span"], kinds)
        )
        os.replace(tmp + path, clip)
        shutil.rmtree(tmp)
        p = M.pose(json.load(open(clip))["bone_tracks"])
        r = {"ms": long, "span": span, "touch_gap": max(gap.values(), default=0.0)}
        r["shake"] = max(
            float(np.percentile(np.linalg.norm(np.diff(q[:, 2], n=3, axis=0), axis=1), 90)) * 100
            for q in p.values()
            if len(q) > 4
        )
        r["leaving"] = 0.0
        for q in p.values():
            w = M.gaussian(q[:, 2], 1.0)
            if len(w) > 8:
                d = (w[-1] - w[-4]) / 3 * 100
                r["leaving"] = max(r["leaving"], float(-d[1]), float(d[2]))
        placed.pack = out.rstrip("/")
        placed.picks = {key: pick}
        placed.built = {key: (long, span, gap)}
        r["hands"] = placed.job(key)[1]
        r["body"] = onbody.job((out.rstrip("/"), key, pick, span, row["active"]))[1]
        r["arm"] = 100 * max(0.0, *(-float(onbody.sleeve(p[s], {}).min()) for s in p))
        r["feat"] = {s: [x.astype(np.float32) for x in M.features(q)] for s, q in p.items()}
        return key, r
    except Exception as e:
        return key, {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1]) + "/"
    os.makedirs(out + "clips", exist_ok=True)
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    m = json.load(open(B.NOW + "manifest.json"))
    today = {s["sign_id"]: s for s in m["signs"]}
    rows = pickle.load(open(B.RUN + "measure.pkl", "rb"))
    jobs, signs, t0 = [], [], time.time()
    for sign, versions in json.load(open(B.RUN + "choice.json")).items():
        if only and sign not in only:
            continue
        for g, takes in versions.items():
            for q in takes:
                key = f"{sign}__{g}__{q['name'].split('~')[2]}"
                jobs.append(
                    (key, sign, {**q, "gloss": g}, today[sign]["clip_path"], out, rows[q["name"]])
                )
                signs.append(
                    {**today[sign], "sign_id": key, "clip_path": f"clips/{key}.signclip.json"}
                )
    assert len({j[0] for j in jobs}) == len(jobs)
    with ProcessPoolExecutor(5) as e:
        done = dict(e.map(job, jobs, chunksize=2))
    bad = {k: v["error"] for k, v in done.items() if "error" in v}
    shutil.rmtree(out + "tmp", ignore_errors=True)
    old, was = {}, []
    if only and os.path.exists(out + "every.pkl"):  # Part of a pack that exists: keep the rest.
        old = pickle.load(open(out + "every.pkl", "rb"))
        was = [
            s for s in json.load(open(out + "manifest.json"))["signs"] if s["sign_id"] not in done
        ]
    json.dump(
        {**m, "signs": was + [s for s in signs if s["sign_id"] not in bad]},
        open(out + "manifest.json", "w"),
    )
    pickle.dump(
        {
            **old,
            **{j[0]: {**done[j[0]], "sign": j[1], "pick": j[2]} for j in jobs if j[0] not in bad},
        },
        open(out + "every.pkl", "wb"),
    )
    print(
        len(done) - len(bad),
        "built,",
        len(bad),
        "failed",
        dict(list(bad.items())[:5]),
        f"{time.time() - t0:.0f} s",
    )
