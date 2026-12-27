"""Last repairs on a finished pack, the same rules for every sign: python finish.py PACK (after slot.py, before fill.py)
jumps    a joint that turns too far between two frames (tracking lost behind the other hand) is bridged smoothly
contact  where ASL-LEX says that the sign touches the head or the body, the hand goes to the skin, in depth: the camera saw the
         rest. A hand that belongs on the chest does not stay on the neck, and the elbow turns out when the forearm meets the shirt.
         Where it says that the hand touches the other hand, and the other hand waits, it goes all the way to it

arms     a forearm that sinks into the shirt comes out: the elbow turns out, then the hands come forward together

python finish.py check PACK measure.json EVERY_PACK/engine.json    takes a repair back where a hand now enters the
    body or the other hand; stops with an error code when it did, to be checked again"""

import itertools
import json
import os
import sys

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

import paths

LARGE, FAST, AROUND = 38, 19, 3  # Degrees in one step, rad/s, frames bridged on each side
# A hand farther from the skin was misread, or touches somewhere this cannot see (metres)
FARTHEST = 0.10
HOVER = (
    0.003,
    0.03,
)  # Room between two hands that ASL-LEX says touch: less is a contact, more is another movement
CHEST = (
    1.41  # Highest middle of a hand on the chest: her shoulders. On signers the neck looks shorter.
)
LEAST, MOST = 0.015, 0.06  # How far a hand is lowered for that; less is not worth a change
CLOTHES = 0.004  # Room between the forearm and the shirt
AHEAD = 0.05  # How far the hands come forward when that is not enough
OUT = np.radians(25)  # How far the elbow turns for that; then the hand stays a little off the skin


STEPS = ("jumps", "contact", "arms")  # In this order; each can be taken back


def same_signs(keys):
    """Quaternions that keep their sign from key to key, as the player blends them."""
    for x, y in itertools.pairwise(keys):
        if np.dot(x["q"], y["q"]) < 0:
            y["q"] = [-z for z in y["q"]]


def jumps(bones):
    """Bridges the jumps in place; returns the names of the joints that had some."""
    done = []
    for name, keys in bones.items():
        if len(keys) < 8:
            continue
        q = R.from_quat([x["q"] for x in keys])
        t = np.array([x["t_ms"] for x in keys], float)
        a = (q[:-1].inv() * q[1:]).magnitude()
        speed = a / np.maximum(np.diff(t) / 1000, 1e-3)
        bad = np.where((np.degrees(a) > LARGE) & (speed > FAST))[0]
        if not len(bad):
            continue
        for run in np.split(bad, np.where(np.diff(bad) > 2 * AROUND)[0] + 1):
            if run[-1] < 2:  # A bad start: hold the first good frame.
                i, j = -1, run[-1] + 1
                new = [q[j]] * j
            else:
                i, j = max(run[0] - AROUND, 0), min(run[-1] + 1 + AROUND, len(keys) - 1)
                new = list(Slerp([t[i], t[j]], q[[i, j]])(t[i + 1 : j]))
            for k, r in zip(range(i + 1, j), new):
                keys[k] = {**keys[k], "q": [round(float(y), 5) for y in r.as_quat()]}
        same_signs(keys)
        done.append(name)
    return done


def elbow(shoulder, old, wrist, new):
    """The elbow for a wrist that moved to `new`: same arm lengths, bent to the same side."""
    a, b = np.linalg.norm(old - shoulder), np.linalg.norm(wrist - old)
    v = new - shoulder
    u = v / np.linalg.norm(v)
    long = min(np.linalg.norm(v), (a + b) * 0.999)
    side = old - shoulder
    side = side - side @ u * u
    side /= max(np.linalg.norm(side), 1e-9)
    x = (a * a - b * b + long * long) / (2 * long)
    return shoulder + x * u + np.sqrt(max(a * a - x * x, 0)) * side


def turn(a, b):
    """The smallest rotation from direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    return R.from_rotvec(c / max(s, 1e-12) * np.arctan2(s, a @ b))


def move(bones, side, d, lift=None):
    """The arm after its hand moved by d (frames, 3; metres) and its elbow turned forward by lift (frames; radians) around the line from
    shoulder to wrist. The hand keeps its shape and its direction."""
    import measure as M

    parts = ("UpperArm", "LowerArm", "Hand")
    upper, lower, hand = (R.from_quat([x["q"] for x in bones[side + k]]) for k in parts)
    lower = upper * lower
    hand = lower * hand
    p = M.pose(bones)[side]
    out = {k: [] for k in parts}
    for i in range(len(p)):
        s, e, w = p[i, :3]
        e2 = elbow(s, e, w, w + d[i])
        if lift is not None and lift[i]:
            axis = (w + d[i] - s) / np.linalg.norm(w + d[i] - s)
            forward = np.sign(np.cross(axis, e2 - s)[2]) or 1.0
            e2 = s + R.from_rotvec(axis * forward * lift[i]).apply(e2 - s)
        u = turn(e - s, e2 - s) * upper[i]
        f = turn(w - e, w + d[i] - e2) * lower[i]
        for k, r in zip(parts, (u, u.inv() * f, f.inv() * hand[i])):
            out[k].append([round(float(x), 5) for x in r.as_quat()])
    new = {side + k: [{**x, "q": q} for x, q in zip(bones[side + k], v)] for k, v in out.items()}
    for keys in new.values():
        same_signs(keys)
    return {**bones, **new}


def contact(bones, fact, side="right", down=None):
    """Bones with the hand on the skin, and what was done. The hand touches once and leaves, taps, or stays, as ASL-LEX says.
    down: how far to lower the hand; None finds it. The result is (bones, what was done, down)."""
    if not fact.get("contact") or fact["place"] not in ("Head", "Body"):
        return bones, None, 0.0
    import contact as K
    import measure as M
    import onbody as B

    B.GLB = paths.REPO + "packs/asl-starter/avatars/woman-b.glb"  # The avatar people see
    t = [x["t_ms"] for x in bones[side + "LowerArm"]]
    n = len(t)
    if any([x["t_ms"] for x in bones[side + k]] != t for k in ("UpperArm", "Hand")) or n < 8:
        return bones, "not on one clock", 0.0
    h = bones.get("head")
    head = {}
    if h:
        at = [x["t_ms"] for x in h]
        q = np.stack([np.interp(t, at, [x["q"][j] for x in h]) for j in range(4)], 1)
        head = {"head": [{"q": x} for x in q]}

    def gap(b):
        """How far the hand is from the skin, in front of it; far when it is beside the body."""
        points, radii = K.surface(M.pose(b)[side])[0]
        b = {**b, **head}
        g = np.minimum(B.gap(points, radii, b) - 0.003, B.gap(points, radii, b, True) - 0.008)
        return np.where(np.isfinite(g), g, 0.5)

    g = gap(bones)
    once, taps = fact["leaves"], fact["again"]
    if once and not taps:
        k = int(np.argmin(M.gaussian(g[: max(int(0.6 * n), 4)], 1.0)))
        away = np.abs(np.arange(n) - k)
        w = np.where(away <= 1, 1, np.exp(-((away / 3.0) ** 2) / 2))
    else:
        low = minimum_filter1d(g, 17)
        w = np.clip((low + 0.035 - g) / 0.025, 0, 1) * (low < FARTHEST + 0.03)
        w = w * w * (3 - 2 * w)
    on = w > 0.9
    if not on.any():
        return bones, "not in front of the skin", 0.0
    v = float(g[on].min() if once or taps else np.median(g[on]))
    if v > FARTHEST:
        return bones, "too far to repair", 0.0
    if (
        v < -0.004
    ):  # Beside the head, such as at the ear. The collision check looks after hands that are inside.
        return bones, None, 0.0
    if down is None:
        middle = np.median(K.surface(M.pose(bones)[side])[0][0][..., 1], 1)
        high = float(np.clip(np.median(middle[on]) - CHEST, 0, MOST))
        down = high if fact["spot"] in ("TorsoTop", "Clavicle") else 0.0
    down = down if down >= LEAST else 0.0
    if v < 0.012 and not down:
        return bones, None, 0.0

    d = np.zeros((n, 3))
    d[:, 1] = -down

    def forearm(b):
        """The same for the forearm in front of the chest."""
        points, radii = K.surface(M.pose(b)[side])[1]
        return B.gap(points, radii, {**b, **head}, True)

    was = forearm(bones)
    new = move(bones, side, d)
    for _ in range(5):
        x = gap(new)
        if taps:
            x = minimum_filter1d(np.where(on, x, 0.5), 17)
        d[:, 2] -= M.gaussian(w * np.where(x < 0.3, x, 0), 1.0 if once and not taps else 1.5)
        new = move(bones, side, d)
    if np.abs(d[:, 2]).max() > FARTHEST:
        return bones, "too far to repair", 0.0
    lift = np.zeros(n)
    for _ in range(12):
        short = CLOTHES - forearm(new)
        if short.max() <= 0:
            break
        short = M.gaussian(maximum_filter1d(np.clip(short, 0, 0.03), 5), 1.0)
        d[:, 2] += np.where(lift >= OUT, short, 0)
        lift = np.minimum(lift + short / 0.10, OUT)
        new = move(bones, side, d, lift)
    if (np.minimum(was, 0) - forearm(new)).max() > 0.003:
        return bones, "the forearm would enter the clothes", 0.0
    left = gap(new)[on]
    left = float(left.min() if once or taps else np.median(left))
    if left > 0.6 * v and left > 0.012 and not down:
        return bones, "the forearm is in the way", 0.0
    how = "touches once" if once and not taps else "taps" if taps else "stays"
    more = f", {1000 * down:.0f} mm lower" if down else ""
    more += f", elbow {np.degrees(lift.max()):.0f} degrees out" if lift.any() else ""
    return new, f"{how}: {1000 * v:.0f} -> {1000 * left:.0f} mm{more}", down


def on_hand(bones, fact, side="right"):
    """The same for a hand that touches the other one, which waits (the palm of STAND-UP): it goes there by the shortest way."""
    other = {"right": "left", "left": "right"}[side]
    names = [s + k for s in (side, other) for k in ("UpperArm", "LowerArm", "Hand")]
    if not fact.get("contact") or fact["place"] != "Hand" or fact.get("base") is None:
        return bones, None
    if any(k not in bones for k in names) or len(bones[names[0]]) < 8:
        return bones, None
    if any([x["t_ms"] for x in bones[k]] != [x["t_ms"] for x in bones[names[0]]] for k in names):
        return bones, "not on one clock"
    import contact as K
    import measure as M

    there, wide = K.surface(M.pose(bones)[other])[0]
    if fact["spot"].startswith(("Palm", "Heel")):  # The thumb beside the palm does not count.
        part = (K.TO < 1) | (K.TO > 4)
        there, wide = there[:, part], wide[part]

    def gap(b):
        """The room between the hands, and the way across it."""
        points, radii = K.surface(M.pose(b)[side])[0]
        v = there[:, None] - points[:, :, None]
        far = np.linalg.norm(v, axis=-1)
        room = (far - radii[:, None] - wide).reshape(len(v), -1)
        k = room.argmin(1)
        i = np.arange(len(v))
        way = (
            v.reshape(len(v), -1, 3)[i, k]
            / np.maximum(far.reshape(len(v), -1)[i, k], 1e-6)[:, None]
        )
        return room[i, k], way

    g, _ = gap(bones)
    v = float(g.min())
    # The hands may touch with other parts first: what counts is where they stay, or each time they come close.
    low = minimum_filter1d(g, 17)
    w = np.clip((low + 0.02 - g) / 0.015, 0, 1) * (low < HOVER[1])
    w = w * w * (3 - 2 * w)
    on = w > 0.9
    v = (
        float(g[on].min() if fact["leaves"] or fact["again"] else np.median(g[on]))
        if on.any()
        else 1.0
    )
    if not HOVER[0] < v < HOVER[1]:
        return bones, None
    d, new = np.zeros((len(g), 3)), bones
    for _ in range(5):
        x, way = gap(new)
        d += M.gaussian((w * np.clip(x, 0, HOVER[1]))[:, None] * way, 1.5)
        new = move(bones, side, d)
    x = gap(new)[0][on]
    left = float(x.min() if fact["leaves"] or fact["again"] else np.median(x))
    return new, f"on the other hand: {1000 * v:.0f} -> {1000 * left:.0f} mm"


def arms(bones, fact):
    """Bones with the forearms in front of the shirt, and what was done. Hands that touch the head or the body stay where they are."""
    import measure as M
    import onbody as B

    B.GLB = paths.REPO + "packs/asl-starter/avatars/woman-b.glb"  # The avatar people see
    parts = ("UpperArm", "LowerArm", "Hand")
    sides = [s for s in ("right", "left") if all(s + k in bones for k in parts)]
    clocks = {tuple(x["t_ms"] for x in bones[s + k]) for s in sides for k in parts}
    if len(clocks) != 1 or len(next(iter(clocks))) < 8:
        return bones, {}
    n = len(next(iter(clocks)))
    was = {s: B.sleeve(M.pose(bones)[s], {}) for s in sides}
    if min(g.min() for g in was.values()) > -CLOTHES:
        return bones, {}
    new, d, lift = bones, np.zeros((n, 3)), {s: np.zeros(n) for s in sides}
    free = not (fact.get("contact") and fact.get("place") in ("Head", "Body"))
    for _ in range(16):
        p = M.pose(new)
        short = {s: np.clip(CLOTHES - B.sleeve(p[s], {}), 0, 0.03) for s in sides}
        if max(x.max() for x in short.values()) < 0.001:
            break
        ahead = np.zeros(n)
        for s in sides:
            x = M.gaussian(maximum_filter1d(short[s], 7), 2.0)
            ahead = np.maximum(ahead, np.where(lift[s] >= OUT, x, 0))
            lift[s] = np.minimum(lift[s] + x / 0.10, OUT)
        if free:
            d[:, 2] = np.minimum(d[:, 2] + M.gaussian(ahead, 1.0), AHEAD)
        new = bones
        for s in sides:
            new = move(new, s, d, lift[s])
    now = {s: B.sleeve(M.pose(new)[s], {}) for s in sides}
    return new, {
        s: f"{1000 * was[s].min():.0f} -> {1000 * now[s].min():.0f} mm, elbow {np.degrees(lift[s].max()):.0f} degrees out"
        + (f", hands {1000 * d[:, 2].max():.0f} mm forward" if d.any() else "")
        for s in sides
        if was[s].min() < -CLOTHES
    }


def kept(pack, step):
    """Where the clips from before a step wait until the collision check has passed."""
    return f"{pack}/before-{step}/"


def run(pack):
    facts, final = paths.read("lexicon.json"), paths.read("final.json")
    if not facts:
        sys.exit("run/lexicon.json is missing: run lexicon.py first.")
    for step in STEPS:
        os.makedirs(kept(pack, step), exist_ok=True)
    bridged, moved, not_done, out = {}, {}, {}, {}
    for sign, v in final.items():
        path = f"{pack}/clips/{sign}.signclip.json"
        with open(path) as f:
            clip = json.load(f)
        with open(kept(pack, "jumps") + sign + ".json", "w") as f:
            json.dump(clip, f)
        joints = jumps(clip["bone_tracks"])
        if joints:
            bridged[sign] = joints
        with open(kept(pack, "contact") + sign + ".json", "w") as f:
            json.dump(clip, f)
        old, fact = clip["bone_tracks"], facts.get(v["key"].split("__")[1], {})
        sides = [x for x in ("right", "left") if x + "Hand" in old]
        sides = sides if fact.get("same") else sides[:1]
        found = {x: contact(old, fact, x) for x in sides}
        if len({round(r[2], 3) for r in found.values()}) > 1:  # Both hands go down together.
            down = min(r[2] for r in found.values())
            found = {x: contact(old, fact, x, down) for x in sides}
        if fact.get("place") == "Hand" and "right" in found:
            found = {"right": (*on_hand(old, fact), 0.0)}
        failed = {x: r[1] for x, r in found.items() if r[1] and "->" not in r[1]}
        new = old
        if failed:  # Hands that do the same: both or none.
            not_done[sign] = failed
        elif any(r[1] for r in found.values()):
            for x, r in found.items():
                new = {**new, **{k: q for k, q in r[0].items() if k.startswith(x)}}
            moved[sign] = {x: r[1] for x, r in found.items() if r[1]}
        with open(kept(pack, "arms") + sign + ".json", "w") as f:
            json.dump({**clip, "bone_tracks": new}, f)
        new, done = arms(new, fact)
        if done:
            out[sign] = done
        with open(path, "w") as f:
            json.dump({**clip, "bone_tracks": new}, f)
    write({"jumps": bridged, "contact": moved, "arms": out, "contact not made": not_done})
    print(len(bridged), "signs had a jump:", *bridged)
    print(len(moved), "signs with a hand put on the skin:", moved)
    print(len(out), "signs with an arm taken out of the shirt:", out)
    print(len(not_done), "contacts to look at:", not_done)


def write(done):
    with open(paths.RUN + "finish.json", "w") as f:
        json.dump(done, f, indent=1)


def worse(now, then):
    """More of the hand inside the body or the other hand than before, where people can see it."""
    for kind in ("body", "hands"):
        a, b = now["overlaps"][kind], then["overlaps"][kind]
        if a["visible_ms"] > 0 and (
            a["visible_ms"] > b["visible_ms"] or a["depth_m"] > b["depth_m"] + 0.002
        ):
            return True
    return False


def check(pack, now, then):
    """Takes the last step back for signs that collide more than before. Returns whether any did: then check once more."""
    with open(now) as f, open(then) as g:
        now, then = json.load(f), json.load(g)
    final, done, back = paths.read("final.json"), paths.read("finish.json"), {}
    for sign in sorted({s for step in STEPS for s in done[step]}):
        if sign in now and worse(now[sign], then[final[sign]["key"]]):
            step = next(x for x in STEPS[::-1] if sign in done[x])  # The last one first
            os.replace(kept(pack, step) + sign + ".json", f"{pack}/clips/{sign}.signclip.json")
            del done[step][sign]
            back[sign] = step
    write(done)
    print(len(back), "repairs taken back because hands met something else:", back)
    return bool(back)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        sys.exit(check(os.path.abspath(sys.argv[2]), *sys.argv[3:5]))
    else:
        run(os.path.abspath(sys.argv[1]))
