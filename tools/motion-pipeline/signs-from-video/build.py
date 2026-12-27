"""Write a test pack from the chosen recordings: python build.py OUT_PACK. Signs without a recording keep today's clip."""

import json
import os
import pickle
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import contact
import measure as M
import onbody
import paths
import still

C, RUN = M.C, M.RUN
NOW = paths.BASE
SWAP = {"right": "left", "left": "right"}


RULES = paths.read("contacts.json", {"rule": {}, "seen": {}})
FRONT = paths.read("front.json") if os.environ.get("FRONT", "1") == "1" else {}
FACTS = paths.read("lexicon.json")


def touches(pick):
    rule = RULES["rule"].get(pick["name"].split("~")[1], {})
    seen = RULES["seen"].get(pick["name"])
    if not seen:
        return []
    return (["hands"] if "hands" in rule else []) + (
        [max(("right on arm", "left on arm"), key=seen.get)] if "arm" in rule else []
    )


def swap(k):
    return (
        SWAP["right"] + k[5:]
        if k.startswith("right")
        else SWAP["left"] + k[4:]
        if k.startswith("left")
        else k
    )


def mirror(bones):
    return {
        swap(k): [{**x, "q": [x["q"][0], -x["q"][1], -x["q"][2], x["q"][3]]} for x in v]
        for k, v in bones.items()
    }


def sign_only(p, active, span):
    """First and last frame of the sign itself: without the hand arriving at the start, and without it leaving at the end to rest or
    to stop the camera. The last fast movement away is cut back to where it began."""
    a, b = span
    ends = []
    for side in ("right", "left"):
        if not active[side]:
            continue
        w = M.gaussian(p[side][:, 2], 1.0)
        v = np.linalg.norm(np.diff(w, axis=0), axis=1) * 100
        n = len(v)  # cm per frame

        def leave(step, i):
            """Walk inwards from the edge: past the peak of the leaving movement, to where the hand was slow."""
            limit = int(0.4 * (b - a))
            rest = w[min(max(i - 8 * step, 0), n)]
            path = [min(max(i + step * k, 0), n - 1) for k in range(limit)]
            speed = v[path]
            top = 0
            for k in range(1, len(speed)):
                if speed[k] > speed[top]:
                    top = k
                    continue
                slow = speed[k] < 0.35 * speed[top] or (speed[k] < 0.9 and speed[top] > 1.5)
                turn = (
                    speed[k] < 0.6 * speed[top] and k + 1 < len(speed) and speed[k + 1] > speed[k]
                )  # Already into the sign's own movement.
                if slow or turn:
                    return path[k] if np.linalg.norm(w[path[k]] - rest) > 0.08 else i
            return i

        ends.append((leave(1, a), leave(-1, b) + 1))
    # The main hand (first) sets the start; the sign is over when one hand leaves, unless the other goes on for long.
    lead = 1 if len(ends) > 1 and ends[1][1] - ends[1][0] > 1.5 * (ends[0][1] - ends[0][0]) else 0
    lo = ends[lead][0]
    hi = min(e[1] for e in ends)
    hi = max(hi, ends[lead][1] - 6)
    if hi - lo < 9:
        lo, hi = a, b
    else:
        lo, hi = max(a, lo - 3), min(b, hi + 2)
    # Hands still resting at the start: begin when the first one is most of the way up.
    for s in ("right", "left"):
        if active[s] and s == ("right", "left")[0 if active["right"] else 1]:
            w = M.gaussian(p[s][:, 2], 1.0)
            d = np.linalg.norm(w[lo : hi + 1] - w[:3].mean(0), axis=1)
            up = int(np.argmax(d > 0.7 * d.max()))
            # A hand that rests for more than a second may lie less still. A short rise can be the sign itself (MORNING).
            if d[0] < (0.08 if up > 30 else 0.05) and d.max() > 0.15 and up > 10:
                lo += up
    cuts = [last_movement(p[s][:, 2], hi) for s in ("right", "left") if active[s]]
    cut = min(cuts) if min(cuts) < hi else max(cuts)
    cut = max(cut, lo + 9, hi - 20)
    return (
        lo,
        cut if cut - lo >= 12 else hi,
    )  # Hardly anything left: the cut went into the sign (FIND, whose pinch is part of the last movement).


def last_movement(wrist, hi, again=2):
    """Where to end, given the movement the hand is in at frame `hi`. A long one that finishes where the hand stays until the end of
    the recording (or that never finishes) is the hand leaving: end just after it began. Any other belongs to the sign: let it finish."""
    w = M.gaussian(wrist, 1.0) * 100
    v = np.linalg.norm(np.diff(w, axis=0), axis=1)
    n = len(v)
    at = min(hi, n - 1)
    rest = w[-3:].mean(0)
    near = slice(max(at - 40, 0), at + 1)
    low = np.percentile(w[near, 1], 80) - rest[1] > 10
    far = np.linalg.norm(w[near] - rest, axis=1).max()
    if (
        low and np.linalg.norm(w[at] - rest) < 8
    ):  # Already at rest: go back to the movement that brought it there.
        while at > 0 and not (
            v[at] > 1.2 and v[at - 1] < v[at] and np.linalg.norm(w[at] - rest) > 10
        ):
            at -= 1
    elif v[max(at - 1, 0) : at + 1].max() < 0.6:
        return hi
    peak = v[at]
    i = at
    while i > 0 and not (v[i] < 0.75 * peak and v[i - 1] >= v[i] or v[i] < 0.4):
        i -= 1
        peak = max(peak, v[i])
    peak = v[at]
    j = at
    while j < n - 1 and not (v[j] < 0.3 * peak and v[j + 1] >= v[j] or v[j] < 0.25):
        j += 1
        peak = max(peak, v[j])
    leaving = np.linalg.norm(w[j] - w[i]) > 12 and (j >= n - 2 or np.linalg.norm(w[j] - rest) < 15)
    if leaving and again and low and v[i] > 1.2 and np.linalg.norm(w[i] - rest) < 0.8 * far:
        return last_movement(wrist, i, again - 1)  # Only a slower moment on the way down.
    if leaving and np.linalg.norm(w[min(hi, n)] - rest) > 0.7 * far:
        return max(i + 2, hi - 6)  # Still up there: most of this is the sign.
    return i + 2 if leaving else min(j, hi + 6)


def build(a):
    sign, pick, path, out, push, active, span, kinds = a
    now = json.load(open(NOW + path))
    push = push or {}
    f = RUN + f"fk/{pick['name']}.npz"
    contact.FRONT = FRONT.get(pick["name"], 0)
    onto = (
        onbody.pull(pick["name"], pick["name"].split("~")[1], active, kinds, contact.hands)
        if os.environ.get("ONTO", "1") == "1"
        else None
    )
    fact = FACTS.get(pick["name"].split("~")[1])

    def convert(push, moves):
        bones, *rest = C.convert(f, push, moves)
        return still.still(bones, fact, "left" if pick["mirror"] else "right", span), *rest

    if (
        active["right"] and active["left"]
    ):  # Keep the hands apart by the collision check's distance through the contact rule itself.
        free = {k: v for k, v in push.items() if k != "hands"}
        bones, t, joints, _ = contact.steady(
            lambda m: convert(free, m),
            kinds,
            push.get("hands", 0) * 0.7,
            contact.spacing(pick["name"]) if os.environ.get("BESIDE", "1") == "1" else None,
            span,
            onto,
        )
    else:
        contact.SMOOTH = 2.0
        bones, t, joints, _ = contact.solve(lambda m: convert(push, m), [], 0.0, None, onto)
    p = M.pose(bones)
    gap = contact.gaps(p, kinds, span)
    if pick["mirror"]:
        bones = mirror(bones)
        active = {SWAP[k]: v for k, v in active.items()}
        p = {SWAP[k]: v * [-1, 1, 1] for k, v in p.items()}
    if not active["left"]:
        bones = {b: v for b, v in bones.items() if not b.startswith("left")}
    lo, hi = sign_only(p, active, span)
    anchor = "both" if active["left"] and now.get("anchor_hand") == "both" else "right"
    bones = {
        b: [{**x, "t_ms": x["t_ms"] - t[lo]} for x in v[lo : hi + 1]] for b, v in bones.items()
    }
    long = t[hi] - t[lo]
    clip = {
        **now,
        "bone_tracks": bones,
        "duration_ms": long,
        "source": "mocap_smplerx_wilor",
        "license": "MS-RESEARCH-NONCOMMERCIAL",
        "fps": 30,
        "anchor_hand": anchor,
        "stroke": {"start_ms": 0, "end_ms": long},
    }
    clip.pop("expression_tracks", None)
    json.dump(clip, open(out + path, "w"))
    return sign, (long, [lo, hi], gap)


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1]) + "/"
    os.makedirs(out + "clips", exist_ok=True)
    m = json.load(open(NOW + "manifest.json"))
    picks = json.load(open(RUN + os.environ.get("PICKS", "picks.json")))
    f = RUN + os.environ.get("PUSHED", "pushes.json")
    pushes = json.load(open(f)) if os.path.exists(f) else {}
    rows = pickle.load(open(RUN + "measure.pkl", "rb"))
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    jobs = []
    for s in m["signs"]:
        k = s["sign_id"]
        if k not in picks:
            if not only:
                shutil.copy(NOW + s["clip_path"], out + s["clip_path"])
        elif not only or k in only:
            jobs.append(
                (
                    k,
                    picks[k],
                    s["clip_path"],
                    out,
                    pushes.get(k),
                    rows[picks[k]["name"]]["active"],
                    rows[picks[k]["name"]]["span"],
                    touches(picks[k]),
                )
            )
    with ProcessPoolExecutor(5) as e:
        done = dict(e.map(build, jobs, chunksize=4))
    json.dump(m, open(out + "manifest.json", "w"))
    print(
        len(done),
        "signs built;",
        len(m["signs"]) - len(picks),
        "keep today's clip; strokes under 300 ms:",
        {k: v[0] for k, v in done.items() if v[0] < 300},
    )
    g = RUN + os.environ.get("BUILT", "built.json")
    old = json.load(open(g)) if only and os.path.exists(g) else {}
    json.dump({**old, **done}, open(g, "w"))
    apart = {k: v[2] for k, v in done.items() if any(x > 1.0 for x in v[2].values())}
    print(
        "touching signs",
        sum(bool(v[2]) for v in done.values()),
        "still more than 1 cm apart:",
        apart,
    )
