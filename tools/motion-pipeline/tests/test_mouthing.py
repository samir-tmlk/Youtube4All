"""The avatar says the word of each sign (motion_pipeline.mouthing). No download is needed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sign_dsl import SignClip

from motion_pipeline import mouthing

STARTER = Path(__file__).resolve().parents[3] / "packs" / "asl-starter"
SOUNDS = mouthing.parse_dictionary(
    [
        "about AH0 B AW1 T",
        "bye B AY1",
        "cat K AE1 T",
        "refrigerator R AH0 F R IH1 JH ER0 EY2 T ER0",
        "sh SH",
        "thank TH AE1 NG K",
        "read R EH1 D # past tense",
        "read(2) R IY1 D",
        "you Y UW1",
    ]
)


def clip(sign: str = "BYE", start: int = 0, end: int = 1000, duration: int = 1000, **more) -> dict:
    identity = [{"t_ms": 0, "q": [0, 0, 0, 1]}, {"t_ms": duration, "q": [0, 0, 0, 1]}]
    return {
        "version": "1.0",
        "sign_id": sign,
        "language": "ASL",
        "fps": 30,
        "duration_ms": duration,
        "license": "CC0-1.0",
        "source": "mocap_mediapipe",
        "anchor_hand": "right",
        "stroke": {"start_ms": start, "end_ms": end},
        "bone_tracks": {"rightHand": identity},
        "expression_tracks": {},
    } | more


def value(made: dict, name: str, t: float) -> float:
    track = made["expression_tracks"].get(name)
    return float(np.interp(t, *zip(*((k["t_ms"], k["v"]) for k in track)))) if track else 0.0


def say(made: dict, word: str) -> tuple[dict, mouthing.Spoken]:
    return mouthing.add_mouthing(made, word, mouthing.shapes_of(word, SOUNDS))


def test_words_and_their_shapes() -> None:
    assert mouthing.word_of("THANK_YOU") == "thank you"
    assert mouthing.word_of("CAT3") == "cat"
    assert mouthing.word_of("GLASSWINDOW") == "window"
    assert mouthing.shapes_of("bye", SOUNDS) == ["closed", "A", "I"]
    assert mouthing.shapes_of("thank you", SOUNDS) == ["tongue", "A", "I", "U"]
    assert mouthing.shapes_of("about", SOUNDS) == ["closed", "A", "U", "tongue"]  # AH0 is murmured
    assert mouthing.shapes_of("read", SOUNDS) == ["pout", "E", "tongue"]  # the first entry
    assert mouthing.shapes_of("thank zyx", SOUNDS) is None


def test_the_mouth_opens_for_a_and_ends_shut() -> None:
    made, spoken = say(clip(), "bye")
    middle = [(a + b) / 2 for a, b in zip(spoken.times_ms, spoken.times_ms[1:], strict=False)]
    assert value(made, "jawOpen", middle[0]) < 0.15  # B
    assert value(made, "jawOpen", middle[1]) > 0.4  # A
    assert value(made, "mouthStretchLeft", middle[2]) > 0.35  # I
    assert all(track[-1]["v"] == 0 for track in made["expression_tracks"].values())
    SignClip.model_validate(made)


@pytest.mark.parametrize("word", ["bye", "refrigerator", "sh"])
@pytest.mark.parametrize(("start", "end", "duration"), [(0, 1000, 1000), (533, 933, 1833)])
def test_the_word_is_said_during_the_stroke(word: str, start: int, end: int, duration: int) -> None:
    """The player only plays the stroke, so the word must not start before it or be cut."""
    made, spoken = say(clip(start=start, end=end, duration=duration), word)
    assert start < spoken.times_ms[0] < spoken.times_ms[-1] <= end - mouthing.SHUT_MS + 1
    assert np.all(np.diff(spoken.times_ms) > 0)
    for name in made["expression_tracks"]:
        assert value(made, name, end) < 0.02


def test_only_the_mouth_changes() -> None:
    brows = [{"t_ms": 0, "v": 0.4}]
    old = clip(expression_tracks={"browInnerUp": brows, "jawOpen": [{"t_ms": 0, "v": 0.9}]})
    kept = json.dumps(old)
    made, _ = say(old, "bye")
    assert json.dumps(old) == kept
    assert made["bone_tracks"] == old["bone_tracks"]
    assert made["expression_tracks"]["browInnerUp"] == brows
    assert value(made, "jawOpen", 0) < 0.1


def test_feelings_keep_their_smile() -> None:
    smile = {"mouthSmileLeft": [{"t_ms": 0, "v": 0.6}, {"t_ms": 1000, "v": 0.6}]}
    end_of_word = 950
    happy, _ = say(clip("SMILE", expression_tracks=smile), "cat")
    plain, _ = say(clip("CAT", expression_tracks=smile), "cat")
    assert value(happy, "mouthSmileLeft", end_of_word) > 0.5
    assert value(plain, "mouthSmileLeft", end_of_word) == 0


def test_more_signs_can_keep_their_smile() -> None:
    smile = {"mouthSmileLeft": [{"t_ms": 0, "v": 0.6}, {"t_ms": 1000, "v": 0.6}]}
    funny, _ = mouthing.add_mouthing(
        clip("FUNNY", expression_tracks=smile), "bye", ["closed", "A", "I"], ["FUNNY"]
    )
    assert funny["expression_tracks"]["mouthSmileLeft"][0]["v"] > 0.5


def test_flat_stretches_keep_two_keys_at_each_end() -> None:
    times = np.arange(12) * 33
    keys = mouthing._keyframes(times, np.array([0.0] * 8 + [0.5] * 4))
    assert [k["t_ms"] for k in keys] == [0, 33, 198, 231, 264, 297, 330, 363]


def test_a_pack_keeps_signs_without_a_known_word(tmp_path: Path) -> None:
    (tmp_path / "in" / "clips").mkdir(parents=True)
    for sign in ("BYE", "ZYX"):
        path = tmp_path / "in" / "clips" / f"{sign}.signclip.json"
        path.write_text(json.dumps(clip(sign), indent=2) + "\n")
    said, unknown = mouthing.add_mouthing_to_pack(tmp_path / "in", tmp_path / "out", SOUNDS)
    assert list(said) == ["BYE"] and unknown == ["ZYX"]
    before, after = (tmp_path / d / "clips" / "ZYX.signclip.json" for d in ("in", "out"))
    assert before.read_text() == after.read_text()


def test_every_starter_sign_moves_its_mouth_and_shuts_it() -> None:
    files = sorted((STARTER / "clips").glob("*.json"))
    assert len(files) == 291
    for file in files:
        made = json.loads(file.read_text())
        mouth = [n for n in made["expression_tracks"] if n.startswith(mouthing.MOUTH)]
        frames = np.arange(made["stroke"]["start_ms"], made["stroke"]["end_ms"], 10)
        assert max(value(made, n, t) for n in mouth for t in frames) > 0.25, file.name
        assert value(made, "jawOpen", made["stroke"]["end_ms"]) < 0.02, file.name
