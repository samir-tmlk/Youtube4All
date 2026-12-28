"""Makes the avatar say the word of each sign while signing it: `youtube4all-add-mouthing PACK`.

The mouth is generated, not copied from a signer: the word is looked up in the CMU Pronouncing
Dictionary, its sounds become mouth shapes, and these are laid over the stroke of the sign at
about speaking speed. Bones, eyes and eyebrows are never touched.

In ASL not every sign is mouthed, and some have a mouth movement that is not the English word.
Nothing here knows which: a fluent signer has to check the result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sign_dsl import SignClip

REPO = Path(__file__).resolve().parents[4]
#: The dictionary (BSD-style licence) is downloaded once, never committed.
CMUDICT_URL = (
    "https://raw.githubusercontent.com/cmusphinx/cmudict/"
    "74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict"
)
CMUDICT_SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
CMUDICT_PATH = REPO / "datasets" / "cmudict" / "cmudict.dict"

#: What is said where the name of a sign is not one plain word. `--words` adds to it.
WORDS = {
    "CALLONPHONE": "call",
    "FRENCHFRIES": "french fries",
    "GLASSWINDOW": "window",
    "HAVETO": "have to",
    "HESHEIT": "he",
    "ICECREAM": "ice cream",
    "MINEMY": "my",
    "SHHH": "sh",
    "WEUS": "we",
}
#: Words that are not in the dictionary, or whose first entry is reduced too much to be seen.
OWN_SOUNDS = {"owie": "AW IY", "potty": "P AA T IY", "sleepy": "S L IY P IY"}

#: Which sounds look alike on the lips. K, G, NG and HH have no shape of their own.
SHAPE_SOUNDS = {
    "closed": "P B M",
    "bite": "F V",
    "pout": "SH ZH CH JH R ER",
    "tongue": "TH DH T D N L S Z",
    "A": "AA AE AH",
    "E": "EH",
    "I": "IY IH Y",
    "O": "AO",
    "U": "UW UH W",
}
SPELLING: dict[str, tuple[str, ...]] = {
    **{sound: (shape,) for shape, sounds in SHAPE_SOUNDS.items() for sound in sounds.split()},
    "AW": ("A", "U"),
    "OW": ("O", "U"),
    "AY": ("A", "I"),
    "OY": ("O", "I"),
    "EY": ("E", "I"),
}
VOWELS = frozenset("AEIOU")


def _both(name: str, value: float) -> dict[str, float]:
    return {f"{name}Left": value, f"{name}Right": value}


#: Face weights (ARKit names) of each shape, set by eye on the realistic avatars.
SHAPES: dict[str, dict[str, float]] = {
    "A": {
        "jawOpen": 0.5,
        **_both("mouthLowerDown", 0.22),
        **_both("mouthUpperUp", 0.08),
        **_both("mouthStretch", 0.1),
    },
    "E": {
        "jawOpen": 0.24,
        **_both("mouthLowerDown", 0.3),
        **_both("mouthUpperUp", 0.15),
        **_both("mouthStretch", 0.28),
        **_both("mouthSmile", 0.12),
    },
    "I": {
        "jawOpen": 0.05,
        **_both("mouthSmile", 0.42),
        **_both("mouthStretch", 0.42),
        **_both("mouthLowerDown", 0.42),
        **_both("mouthUpperUp", 0.22),
    },
    "O": {"mouthFunnel": 0.76, "jawOpen": 0.32},
    "U": {"mouthPucker": 0.74, "jawOpen": 0.05},
    "closed": {},
    "bite": {"mouthRollLower": 0.5, **_both("mouthUpperUp", 0.15), "jawOpen": 0.04},
    "pout": {"mouthFunnel": 0.5, "mouthPucker": 0.25, "jawOpen": 0.08},
    "tongue": {"jawOpen": 0.12, **_both("mouthLowerDown", 0.16), **_both("mouthUpperUp", 0.06)},
}

#: Natural length of each sound in milliseconds; the last vowel of a word is held longer.
CONSONANT_MS = {"closed": 90, "bite": 90, "pout": 80, "tongue": 65}
VOWEL_MS, LAST_VOWEL_MS = 170, 230
#: How far a word may be shortened or stretched to suit its sign.
SHORTEST, LONGEST = 0.6, 1.35
#: The mouth is shut this long before the sign ends.
SHUT_MS = 45
STEP_MS = 5

#: Signs about feelings keep the smile or frown their clip already has, weaker during the word.
#: So do signs written in code, whose smiles and frowns were chosen on purpose.
FEELINGS = frozenset(
    [
        "BAD",
        "HATE",
        "HUNGRY",
        "MAD",
        "OWIE",
        "SAD",
        "SLEEP",
        "SMILE",
        "SORRY",
        "THIRSTY",
        "YUCKY",
    ]
)
MOOD = ("mouthSmile", "mouthFrown")
MOOD_LOST_WHILE_SPEAKING = 0.55
MOUTH = ("mouth", "jaw", "cheekPuff")


@dataclass(frozen=True)
class Spoken:
    """A word laid over a sign: its shapes, and the times (ms, in the clip) between them."""

    word: str
    shapes: list[str]
    times_ms: list[float]


def parse_dictionary(lines: Iterable[str]) -> dict[str, list[str]]:
    """First pronunciation of each word, without stress. A murmured a (AH0) has no shape."""
    sounds: dict[str, list[str]] = {}
    for line in lines:
        word, *phones = line.split("#")[0].split() or [""]
        if word:
            kept = [re.sub(r"\d", "", p) for p in phones if p != "AH0"]
            sounds.setdefault(word.split("(")[0], kept)
    return sounds | {word: phones.split() for word, phones in OWN_SOUNDS.items()}


def load_dictionary(path: Path = CMUDICT_PATH) -> dict[str, list[str]]:
    """Reads the dictionary, downloading the pinned version the first time."""
    if not path.is_file():
        with urllib.request.urlopen(CMUDICT_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != CMUDICT_SHA256:
            raise RuntimeError(f"unexpected content at {CMUDICT_URL}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return parse_dictionary(path.read_text(encoding="utf-8").splitlines())


def word_of(sign_id: str, words: Mapping[str, str] = WORDS) -> str:
    """THANK_YOU -> thank you, CAT3 -> cat."""
    return words.get(sign_id) or re.sub(r"\d+$", "", sign_id).replace("_", " ").strip().lower()


def shapes_of(word: str, sounds: Mapping[str, list[str]]) -> list[str] | None:
    """Mouth shapes of a word or phrase, or None when a word has no known pronunciation."""
    shapes: list[str] = []
    for part in word.split():
        if part not in sounds:
            return None
        for sound in sounds[part]:
            shapes += [s for s in SPELLING.get(sound, ()) if not shapes or shapes[-1] != s]
    return shapes or None


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing down the first axis; there is nothing beyond the ends."""
    radius = int(4 * sigma + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, [(radius, radius)] + [(0, 0)] * (values.ndim - 1))
    return np.apply_along_axis(np.convolve, 0, padded, kernel, mode="valid")


def _timing(shapes: list[str], length: float) -> np.ndarray:
    """When each shape starts, and the last one ends, within a stroke of `length` ms."""
    if len(shapes) == 1 and shapes[0] not in VOWELS:
        return np.array([50.0, length - 80])  # "Shhh" is held.
    last = max((i for i, s in enumerate(shapes) if s in VOWELS), default=0)
    ms = np.array(
        [
            CONSONANT_MS.get(s, LAST_VOWEL_MS if i == last else VOWEL_MS)
            for i, s in enumerate(shapes)
        ],
        float,
    )
    ms *= np.clip(0.8 * (length - 170) / ms.sum(), SHORTEST, LONGEST)
    start = max(50.0, min(0.12 * length, length - 120 - ms.sum()))
    if start + ms.sum() > length - SHUT_MS:  # Too short a sign for the word: say it faster.
        start = min(start, 0.1 * length)
        ms *= (length - SHUT_MS - start) / ms.sum()
    return start + np.r_[0, np.cumsum(ms)]


def _keyframes(times: np.ndarray, values: np.ndarray) -> list[dict[str, float]]:
    """Keyframes without the inside of flat stretches.

    Two equal keys are kept at each end of a stretch, or the player's splines would swing there.
    """
    v = [round(float(min(max(x, 0.0), 1.0)), 3) for x in values]
    inside = [len(set(v[i - 2 : i + 3])) == 1 and 2 <= i < len(v) - 2 for i in range(len(v))]
    return [
        {"t_ms": int(t), "v": x} for t, x, skip in zip(times, v, inside, strict=True) if not skip
    ]


def add_mouthing(
    clip: dict, word: str, shapes: list[str], feelings: Iterable[str] = FEELINGS
) -> tuple[dict, Spoken]:
    """The clip saying `word` during its stroke. Returns a new clip; the given one is not changed."""
    end = clip["duration_ms"]
    stroke = clip.get("stroke") or {"start_ms": 0, "end_ms": end}
    first, last = stroke["start_ms"], stroke["end_ms"]
    at = first + _timing(shapes, last - first)

    fine = np.arange(0, end + 1, float(STEP_MS))
    names = sorted({name for weights in SHAPES.values() for name in weights})
    weights = {name: np.zeros(len(fine)) for name in names}
    for shape, begin, stop in zip(shapes, at, at[1:], strict=False):
        said = (fine >= begin) & (fine < stop)
        for name, value in SHAPES[shape].items():
            weights[name][said] = value
    for name in names:
        weights[name] = _smooth(weights[name], 24 / STEP_MS)
        weights[name][fine > last - SHUT_MS] = 0

    before = clip.get("expression_tracks") or {}
    if clip["sign_id"] in feelings or clip["source"] == "procedural":
        speaking = _smooth(((fine >= at[0]) & (fine < at[-1])).astype(float), 60 / STEP_MS)
        for name, track in before.items():
            if name.startswith(MOOD) and track:
                own = np.interp(fine, [k["t_ms"] for k in track], [k["v"] for k in track])
                own *= 1 - MOOD_LOST_WHILE_SPEAKING * speaking
                weights[name] = np.maximum(weights.get(name, 0.0), own)

    frames = np.arange(0, end + 1, 1000 / 30).astype(int)
    tracks = {name: track for name, track in before.items() if not name.startswith(MOUTH)}
    for name, values in weights.items():
        if values.max() > 0.02:
            tracks[name] = _keyframes(frames, np.interp(frames, fine, values))
    spoken = Spoken(word, shapes, [round(float(t)) for t in at])
    return {**clip, "expression_tracks": tracks}, spoken


def add_mouthing_to_pack(
    pack: Path,
    out: Path,
    sounds: Mapping[str, list[str]],
    signs: Iterable[str] | None = None,
    words: Mapping[str, str] = WORDS,
    feelings: Iterable[str] = FEELINGS,
) -> tuple[dict[str, Spoken], list[str]]:
    """Writes the clips of `pack` with their words to `out`. Returns what is said, and the signs
    left as they are because their word is not in the dictionary."""
    chosen = sorted(signs or (f.name.split(".")[0] for f in (pack / "clips").glob("*.json")))
    (out / "clips").mkdir(parents=True, exist_ok=True)
    said: dict[str, Spoken] = {}
    unknown: list[str] = []
    for sign in chosen:
        text = (pack / "clips" / f"{sign}.signclip.json").read_text(encoding="utf-8")
        word = word_of(sign, words)
        shapes = shapes_of(word, sounds)
        if shapes is None:
            unknown.append(sign)
        else:
            clip, said[sign] = add_mouthing(json.loads(text), word, shapes, feelings)
            SignClip.model_validate(clip)
            style = {"indent": 2} if text.startswith("{\n") else {"separators": (",", ":")}
            text = json.dumps(clip, **style) + "\n"
        (out / "clips" / f"{sign}.signclip.json").write_text(text, encoding="utf-8")
    if out != pack and (pack / "manifest.json").is_file():
        (out / "manifest.json").write_bytes((pack / "manifest.json").read_bytes())
    return said, unknown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pack", type=Path, help="folder with clips/ (and manifest.json)")
    parser.add_argument("--out", type=Path, help="folder to write to (default: the pack itself)")
    parser.add_argument("--signs", help="only these signs, e.g. HELLO,WATER")
    parser.add_argument("--words", type=Path, help='JSON file: {"SIGN": "what to say"}')
    parser.add_argument(
        "--feelings", default="", help="more signs that keep their smile or frown, e.g. FUNNY,PROUD"
    )
    parser.add_argument("--dictionary", type=Path, default=CMUDICT_PATH)
    args = parser.parse_args(argv)
    words = WORDS | (json.loads(args.words.read_text(encoding="utf-8")) if args.words else {})
    said, unknown = add_mouthing_to_pack(
        args.pack,
        args.out or args.pack,
        load_dictionary(args.dictionary),
        args.signs.split(",") if args.signs else None,
        words,
        FEELINGS | {s for s in args.feelings.split(",") if s},
    )
    for sign, spoken in said.items():
        times = f"{spoken.times_ms[0]:.0f}-{spoken.times_ms[-1]:.0f} ms"
        print(f"{sign:14s} {spoken.word:14s} {' '.join(spoken.shapes):40s} {times}")
    print(f"{len(said)} signs say their word.")
    if unknown:
        print(f"Not in the dictionary, left as they were (use --words): {', '.join(unknown)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
