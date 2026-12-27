"""Which version of a sign (ARM1, ARM2...) the pack means: the one closest to the clip in the pack today. A new sign has no clip to
compare with: it gets the version that signers know best (ASL-LEX, see lexicon.py)."""

import json

import numpy as np

import choose as C
import measure as M
import paths

PACK = paths.BASE
clips = {s["sign_id"]: s["clip_path"] for s in json.load(open(PACK + "manifest.json"))["signs"]}


def today(sign):
    c = json.load(open(PACK + clips[sign]))
    b = c["bone_tracks"]
    if not b:
        return None
    end, st = c["duration_ms"], c.get("stroke") or {}
    t = np.linspace(st.get("start_ms", 0), st.get("end_ms", end), 24)
    p = M.pose(b, t)
    feat = {
        s: [x.astype(np.float32) for x in M.features(p[s])]
        if s in p
        else [np.zeros((24, 3)), np.tile(np.eye(3), (24, 1, 1)), np.zeros((24, 5, 3))]
        for s in M.SIDES
    }
    up = {
        s: s in p
        and bool(
            (
                (p[s][:, 2] - p[s][:, 1])[:, 1] / np.linalg.norm(p[s][:, 2] - p[s][:, 1], axis=1)
                > -0.3
            ).mean()
            > 0.3
        )
        for s in M.SIDES
    }
    return {"feat": feat, "active": up}


def gap(a, b):
    """Today's pack was filmed with a phone in one hand, so its missing second hand says nothing: compare the main hand."""
    if not (a[0][3] and a[1][3]):
        a, b = (
            [x[:3] + (i == 0,) for i, x in enumerate(a)],
            [x[:3] + (i == 0,) for i, x in enumerate(b)],
        )
    return C.distance(a, b)


if __name__ == "__main__":
    choice = json.load(open(M.RUN + "choice.json"))
    facts = paths.read("lexicon.json")
    out = {}
    for sign, versions in choice.items():
        now = today(sign)
        if now is None:  # 0 for a version that everyone uses, 1 for one that is unknown
            out[sign] = {g: round(1 - facts.get(g, {}).get("often", 1.0) / 7, 2) for g in versions}
            continue
        near = {}
        for g, rows in versions.items():
            d = sorted(
                min(
                    gap(C.series(now, f), C.series(C.R[r["name"]], r["mirror"]))
                    for f in (False, True)
                )
                for r in rows
                if r["bad"] < 1.5
            ) or [9.0]
            near[g] = round(float(np.mean(d[:3])), 2)
        out[sign] = near
    json.dump(out, open(M.RUN + "variants.json", "w"), indent=1)
    several = {s: v for s, v in out.items() if len(v) > 1}
    one = [min(v.values()) for v in out.values()]
    print("closest version to today's clip", np.percentile(one, [10, 50, 90]).round(2))
    print(several)
    print("far from today:", {s: min(v.values()) for s, v in out.items() if min(v.values()) > 1.5})
