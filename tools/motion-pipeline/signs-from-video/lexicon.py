"""What is known about each ASL Citizen sign before looking at any video, from ASL-LEX 2.0 (CC BY 4.0, https://asl-lex.org).

python lexicon.py        downloads the two lists, writes run/lexicon.json (name in ASL Citizen -> facts) and run/words.json (what to say)
python lexicon.py all    also makes ../packs/base: packs/asl-starter plus an empty place for every other sign that was read. The next
                         steps then build all of them, not only the signs of the starter pack.
ASL Citizen gives the ASL-LEX code of every sign, so nothing is guessed from names."""

import collections
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request

import paths

ASL_LEX = "https://osf.io/download/9nygd/"  # signdata.csv
ASL_LEX_SHA256 = "080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3"
LISTS = paths.DATA + "lists/"
NEW_PACK = "asl-signs-from-video"
#: Joined names that cannot be split safely by rule. The list of signs is fixed, so this list is complete.
SAY = {
    "9OCLOCK": "nine o'clock",
    "ALLOFSUDDEN": "all of a sudden",
    "A_LINEBOB": "bob",
    "BEANIE": "bean e",
    "BREAKTIME": "break time",
    "CALLTTY": "call t t y",
    "CATEPILLAR": "caterpillar",
    "CHEESEGRATER": "cheese grater",
    "CHEW2MOUTH": "chew",
    "CLEFTCHIN": "cleft chin",
    "CREWCUT": "crew cut",
    "CURTSEY": "curtsy",
    "CUTREMOVEVID": "cut",
    "DININGROOM": "dining room",
    "DOESNTMATTER": "doesn't matter",
    "DREADLOCKS": "dread locks",
    "EGGBEATER": "egg beater",
    "FALLINGASLEEP": "falling asleep",
    "FINGERSPELL": "finger spell",
    "FINGERSPELLING": "finger spelling",
    "FIRETRUCK": "fire truck",
    "FLIPFLOPS": "flip flops",
    "GOOSEBUMPS": "goose bumps",
    "HAHA": "ha ha",
    "HAIRDRYER": "hair dryer",
    "HOODIE": "hood e",
    "HURDLE_TRIP": "trip",
    "KISSFIST": "kiss fist",
    "LIGHTSON": "lights on",
    "LIPREAD": "lip read",
    "OHISEE": "oh i see",
    "ORANGETHROAT": "orange throat",
    "PAPERCUTTER": "paper cutter",
    "PEEKABOO": "peek a boo",
    "PIZZACUTTER": "pizza cutter",
    "PJS": "p jays",
    "POINTINDEX": "point",
    "QM": "question",
    "QTIP": "q tip",
    "RACECARTRACK": "race car track",
    "RESTALLDAY": "rest all day",
    "RIBBONAWARD": "ribbon award",
    "SALTSHAKER": "salt shaker",
    "SIDEBURNS": "side burns",
    "SIGNINGFLUENTLY": "signing fluently",
    "SIGNPAPER": "sign paper",
    "SKI_CA": "ski",
    "SNOWSUIT": "snow suit",
    "SPLASH_CA": "splash",
    "SSHH": "sh",
    "STAYAWAKE24HRS": "stay awake",
    "STRETCH_CA": "stretch",
    "SUCKTHUMB": "suck thumb",
    "TAKENOTES": "take notes",
    "TANKTOP": "tank top",
    "THIS_IT": "this",
    "TOOTHBRUSH_CA": "toothbrush",
    "TTY": "t t y",
    "VIDEOCAMERA": "video camera",
    "WALK_TIGHTROPE_CL": "tightrope",
    "WASHDISHES": "wash dishes",
    "W_H_A_T": "what",
}
SHORT = set("a i in on of to up no go my me we he it at by do so us".split())  # noqa: SIM905
DIGITS = "zero one two three four five six seven eight nine".split()  # noqa: SIM905


def recorded(gloss):
    """The name of a sign inside the names of its recordings, as body.py writes it."""
    return re.sub(r"[^A-Za-z0-9_-]", "-", gloss)


def sign_id(gloss):
    """CAT2 -> CAT, STAND-UP -> STAND_UP: variants of a sign share one place in the pack."""
    return re.sub(r"[^A-Z0-9]+", "_", re.sub(r"\d+$", "", gloss.upper())).strip("_")


def lists():
    """Rows of ASL Citizen's lists and of ASL-LEX, downloaded once."""
    os.makedirs(LISTS, exist_ok=True)
    citizen, lex = LISTS + "asl-citizen.csv", LISTS + "asl-lex.csv"
    if not os.path.exists(citizen):
        from remotezip import RemoteZip

        import body

        with RemoteZip(body.URL, support_suffix_range=False) as z:
            parts = [
                z.read(f"ASL_Citizen/splits/{s}.csv").decode("utf-8-sig").strip().splitlines()
                for s in ("train", "val", "test")
            ]
        with open(citizen, "w") as f:
            f.write("\n".join([parts[0][0]] + [row for p in parts for row in p[1:]]) + "\n")
    if not os.path.exists(lex):
        with urllib.request.urlopen(ASL_LEX, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != ASL_LEX_SHA256:
            sys.exit(f"{ASL_LEX} is not the file this was written for.")
        with open(lex, "wb") as f:
            f.write(data)
    with open(citizen) as a, open(lex, encoding="utf-8", errors="replace") as b:
        return list(csv.DictReader(a)), list(csv.DictReader(b))


def clean(words):
    """'to name, called' -> ['name', 'called']"""
    out = []
    for w in words.split(","):
        w = " ".join(re.sub(r"[^a-z' ]+", " ", w.lower()).split()).removeprefix("to ")
        if w and w not in out and w != "na":
            out.append(w)
    return out


def handshapes(v):
    """shape: of the main hand when it stays the same during the whole sign, else None. base: of the other hand when it only waits for
    the main one, so that it stays the same too ("" when ASL-LEX does not name it), else None."""
    shapes = {v("Handshape")} | {v(f"HandshapeM{i}") for i in range(2, 7)} - {"NA", ""}
    changes = {v("FlexionChange"), v("SpreadChange")} | {
        v(f"{k}ChangeM{i}") for k in ("Flexion", "Spread") for i in range(2, 7)
    }
    fixed = len(shapes) == 1 and v("FlexionChange") == "0" and "1" not in changes
    waits = v("SignType") == "OneHanded" or v("SignType").startswith("Asymmetrical")
    base = v("NonDominantHandshape")
    return {
        "shape": v("Handshape") if fixed else None,
        "base": ("" if base in ("NA", "Lax") else base) if waits else None,
    }


def facts(citizen, lex):
    by = {r["Code"]: r for r in lex}
    out = {}
    for row in citizen:
        g = recorded(row["Gloss"])
        r = by.get(row["ASL-LEX Code"])
        if g in out or r is None:  # Six signs have no code: nothing is known about them.
            continue
        v = lambda k: r.get(k + ".2.0", "NA")
        out[g] = {
            "words": clean(r["SignBankEnglishTranslations"] + "," + r["DominantTranslation"]),
            "often": float(r["SignFrequency(M)"]),  # How common, 1 to 7, rated by signers
            "contact": v("Contact") == "1",
            "place": v("MajorLocation"),
            "spot": v("MinorLocation"),
            "leaves": v("SecondMinorLocation").endswith("Away"),
            "again": v("RepeatedMovement") == "1",
            "hands": 1 if v("SignType") == "OneHanded" else 2,
            "same": v("SignType") == "SymmetricalOrAlternating",  # Both hands do the same
            **handshapes(v),
        }
    return out


def split(name, known):
    """ALLOVERBODY -> all over body: the fewest known words that spell the name; the longest first word on a tie."""
    best = [None] * len(name) + [[]]
    for i in range(len(name) - 1, -1, -1):
        for j in range(len(name), i, -1):
            rest = best[j] if name[i:j] in known else None
            if rest is not None and (best[i] is None or len(rest) + 1 < len(best[i])):
                best[i] = [name[i:j], *rest]
    return best[0]


def spoken(sign, words, known):
    """What to say for a sign whose name is not one plain word."""
    if sign in SAY:
        return SAY[sign]
    name = sign.lower().replace("_", "")
    for w in words:
        if w.replace(" ", "").replace("'", "") == name:
            return w
    number = re.match(r"\d+", name)
    rest = split(name[number.end() if number else 0 :], known)
    if not rest:
        return None
    return " ".join([DIGITS[int(d)] for d in number[0]] + rest if number else rest)


def say(signs, info):
    """{sign: what to say} for names the dictionary of the word step does not have; the signs nothing was found for are printed."""
    from motion_pipeline.mouthing import WORDS, load_dictionary, shapes_of, word_of

    sounds = load_dictionary()
    of = collections.defaultdict(list)
    for g, v in info.items():
        of[sign_id(g)] += [w for w in v["words"] if w not in of[sign_id(g)]]
    # Only words that ASL-LEX uses: the dictionary alone also has names and fragments such as "gon".
    known = {p for v in info.values() for w in v["words"] for p in w.split()} | {
        g.lower() for g in of
    }
    known = {w for w in known if w in sounds and (len(w) > 2 or w in SHORT)}
    out, lost = {}, []
    for s in signs:
        if s in WORDS or shapes_of(word_of(s), sounds):
            continue
        w = spoken(s, of[s], known)
        if w and shapes_of(w, sounds):
            out[s] = w
        else:
            lost.append(s)
    print(len(out), "names get their own words; nothing to say for", len(lost), lost)
    return out


def base(info, words):
    """The starter pack plus a place for every other sign that was read. A place without movement is left out again by fill.py, which
    also adds everyday synonyms. ASL-LEX's own translations are too broad for that: FALLINGASLEEP would answer to "crash"."""
    start, out = paths.REPO + "packs/asl-starter/", paths.PACKS + "base/"
    read = {n.split("~")[1] for n in os.listdir(paths.RUN + "results") if n.endswith(".npz")}
    m = json.load(open(start + "manifest.json"))
    if os.path.exists(out):
        sys.exit(f"{out} exists already: remove it first to make it again.")
    os.makedirs(out + "clips")
    for s in m["signs"]:
        shutil.copy(start + s["clip_path"], out + s["clip_path"])
    have = {s["sign_id"] for s in m["signs"]}
    new = collections.defaultdict(list)
    for g in sorted(read):
        if sign_id(g) not in have:
            new[sign_id(g)].append(g)
    for s, versions in sorted(new.items()):
        v = [info[g] for g in versions if g in info]
        own = s.lower().replace("_", " ")
        clip = {
            "version": "1.0",
            "sign_id": s,
            "language": "ASL",
            "fps": 30,
            "duration_ms": 1000,
            "license": "MS-RESEARCH-NONCOMMERCIAL",
            "source": "procedural",
            "anchor_hand": "both" if any(x["hands"] == 2 for x in v) else "right",
            "stroke": {"start_ms": 0, "end_ms": 1000},
            "bone_tracks": {},
        }
        path = f"clips/{s}.signclip.json"
        json.dump(clip, open(out + path, "w"))
        m["signs"].append(
            {
                "sign_id": s,
                "gloss": s.replace("_", " "),
                "aliases": list(dict.fromkeys([own, words.get(s, own)])),
                "tags": ["asl", "asl-citizen"],
                "duration_ms": 1000,
                "clip_path": path,
            }
        )
    m |= {
        "pack_id": NEW_PACK,
        "display_name": "Signs from video (local, non-commercial research)",
        "license": "MS-RESEARCH-NONCOMMERCIAL",
    }
    json.dump(m, open(out + "manifest.json", "w"))
    print(len(have), "signs of the starter pack and", len(new), "others in", out)


if __name__ == "__main__":
    os.makedirs(paths.RUN, exist_ok=True)
    citizen, lex = lists()
    info = facts(citizen, lex)
    json.dump(info, open(paths.RUN + "lexicon.json", "w"), indent=0)
    signs = {sign_id(r["Gloss"]) for r in citizen}
    print(len(info), "names of ASL Citizen found in ASL-LEX,", len(signs), "signs")
    words = say(sorted(signs), info)
    json.dump(words, open(paths.RUN + "words.json", "w"), indent=1)
    if sys.argv[1:] == ["all"]:
        base(info, words)
