"""The parts of signs-from-video that need no video, no body model and no download."""

from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "signs-from-video"


@pytest.fixture(autouse=True)
def folder(monkeypatch):
    """The folder is a set of scripts that import each other by name."""
    monkeypatch.syspath_prepend(str(FOLDER))


@pytest.fixture
def lexicon():
    import lexicon

    return lexicon


@pytest.fixture
def finish():
    pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")
    import finish

    return finish


def track(degrees):
    from scipy.spatial.transform import Rotation as R

    q = R.from_euler("x", degrees, degrees=True).as_quat()
    return [{"t_ms": round(i * 1000 / 30), "q": [float(x) for x in row]} for i, row in enumerate(q)]


def largest_step(keys):
    from scipy.spatial.transform import Rotation as R

    q = R.from_quat([k["q"] for k in keys])
    return float(np.degrees((q[:-1].inv() * q[1:]).magnitude()).max())


def test_a_jump_is_bridged_and_the_rest_is_untouched(finish):
    angles = np.linspace(0, 30, 31)
    angles[15:17] += 90
    bones = {"rightHand": track(angles), "rightLowerArm": track(np.linspace(0, 30, 31))}
    before = [dict(k) for k in bones["rightLowerArm"]]
    first = [dict(k) for k in bones["rightHand"][:12]]
    assert finish.jumps(bones) == ["rightHand"]
    assert largest_step(bones["rightHand"]) < 5
    assert bones["rightHand"][:12] == first
    assert bones["rightLowerArm"] == before


def test_a_bad_first_frame_takes_the_first_good_one(finish):
    angles = np.linspace(0, 20, 21)
    angles[0] = 120
    bones = {"head": track(angles)}
    assert finish.jumps(bones) == ["head"]
    assert np.allclose(bones["head"][0]["q"], bones["head"][1]["q"], atol=1e-4)


def test_fast_but_smooth_movement_is_kept(finish):
    assert finish.jumps({"rightLowerArm": track(np.arange(20) * 20.0)}) == []


def test_the_arm_keeps_its_lengths_when_the_hand_moves(finish):
    s, e, w = np.array([0.0, 0, 0]), np.array([0.0, -0.3, 0]), np.array([0.0, -0.3, 0.25])
    new = w + [0.02, 0.05, -0.04]
    elbow = finish.elbow(s, e, w, new)
    assert np.linalg.norm(elbow - s) == pytest.approx(0.3)
    assert np.linalg.norm(new - elbow) == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("gloss", "sign"),
    [
        ("CAT2", "CAT"),
        ("STAND-UP", "STAND_UP"),
        ("HURDLE/TRIP1", "HURDLE_TRIP"),
        ("1DOLLAR", "1DOLLAR"),
    ],
)
def test_names_of_variants_become_one_sign(lexicon, gloss, sign):
    assert lexicon.sign_id(gloss) == sign
    assert lexicon.sign_id(lexicon.recorded(gloss)) == sign  # Also from the name of a recording


def test_joined_names_are_split_into_the_fewest_words(lexicon):
    known = {"all", "over", "body", "a", "l", "gone"}
    assert lexicon.split("alloverbody", known) == ["all", "over", "body"]
    assert lexicon.split("allgone", known) == ["all", "gone"]
    assert lexicon.split("allgoner", known) is None


def test_what_to_say(lexicon):
    known = {"do", "nt", "care", "dollars", "look"}
    assert lexicon.spoken("DONTCARE", ["indifferent", "don't care"], known) == "don't care"
    assert lexicon.spoken("5DOLLARS", ["money"], known) == "five dollars"
    assert lexicon.spoken("QM", [], known) == "question"
    assert lexicon.spoken("UNKNOWNNAME", ["other"], known) is None


def test_facts_come_from_the_code_and_not_from_the_name(lexicon):
    row = {
        "Code": "B_02_008",
        "SignBankEnglishTranslations": "mom, mother, to mother",
        "DominantTranslation": "",
        "SignFrequency(M)": "6.6",
        "Contact.2.0": "1",
        "MajorLocation.2.0": "Head",
        "MinorLocation.2.0": "Chin",
        "SecondMinorLocation.2.0": "NA",
        "RepeatedMovement.2.0": "1",
        "SignType.2.0": "OneHanded",
    }
    citizen = [
        {"Gloss": "MOTHER", "ASL-LEX Code": "B_02_008"},
        {"Gloss": "ABOVE", "ASL-LEX Code": "NA"},
    ]
    facts = lexicon.facts(citizen, [row])
    assert set(facts) == {"MOTHER"}
    assert facts["MOTHER"]["words"] == ["mom", "mother"]
    assert facts["MOTHER"]["contact"] and facts["MOTHER"]["again"] and not facts["MOTHER"]["leaves"]
