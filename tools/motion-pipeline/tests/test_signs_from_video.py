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


def test_a_handshape_is_fixed_only_when_nothing_in_the_code_changes_it(lexicon):
    row = {
        "FlexionChange.2.0": "0",
        "SpreadChange.2.0": "0",
        "Handshape.2.0": "d",
        "HandshapeM2.2.0": "NA",
        "NonDominantHandshape.2.0": "open_b",
        "SignType.2.0": "AsymmetricalDifferentHandshape",
    }
    shape = lambda **k: lexicon.handshapes(
        lambda c: {**row, **{f"{a}.2.0": b for a, b in k.items()}}.get(f"{c}.2.0", "NA")
    )
    assert shape() == {"shape": "d", "base": "open_b"}
    assert shape(HandshapeM2="d")["shape"] == "d"
    assert shape(HandshapeM2="p")["shape"] is None
    assert shape(FlexionChange="1")["shape"] is None
    assert shape(FlexionChange="NA")["shape"] is None
    assert shape(SpreadChange="1")["shape"] is None
    assert shape(SignType="SymmetricalOrAlternating")["base"] is None


def finger_bones(degrees):
    return {
        "rightHand": track(np.zeros(len(degrees))),
        **{
            f"right{f}{p}": track(degrees)
            for f in ("Index", "Middle", "Ring", "Little")
            for p in ("Proximal", "Intermediate", "Distal")
        },
    }


def size(keys):
    from scipy.spatial.transform import Rotation as R

    return np.degrees(R.from_quat([k["q"] for k in keys]).magnitude())


def test_a_finger_misread_as_bending_stays_straight():
    pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")
    import still

    # The index is read as straight half of the time, then bent by 60 degrees.
    bones = finger_bones(np.tile([5.0] * 5 + [60.0] * 5, 3))
    fact = {"shape": "d", "base": None, "same": False}
    new = still.still(bones, fact, "right", (0, 29))
    assert size(new["rightIndexProximal"]).max() < 15
    assert np.ptp(size(new["rightIndexProximal"])) < 7
    assert size(bones["rightIndexProximal"]).max() > 59  # The input is not changed.
    assert new["rightHand"] == bones["rightHand"]


def test_fingers_of_a_changing_handshape_are_left_alone():
    pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")
    import still

    bones = finger_bones(np.linspace(0, 80, 20))
    assert (
        still.still(bones, {"shape": None, "base": None, "same": True}, "right", (0, 19)) == bones
    )
    assert still.still(bones, None, "right", (0, 19)) == bones
    loose = {"shape": "spread_open_e", "base": "", "same": False}
    assert still.still(bones, loose, "right", (0, 19)) == bones


def test_the_knuckle_of_a_straight_finger_may_bend_slowly():
    pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")
    import still

    # STAND-UP: the two fingers bend down at the knuckle and stay there, straight.
    bones = finger_bones(np.full(40, 8.0))
    bones["rightIndexProximal"] = track(np.repeat([10.0, 50.0], 20))
    new = still.still(bones, {"shape": "v", "base": None, "same": False}, "right", (0, 39))
    assert size(new["rightIndexProximal"])[0] < 15
    assert size(new["rightIndexProximal"])[-1] > 45


def test_a_signer_with_another_handshape_wins_over_the_dictionary():
    pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")
    import still

    # MEMBER: ASL-LEX says straight fingers, this signer keeps them bent.
    bones = finger_bones(np.linspace(45, 70, 30))
    fact = {"shape": "flat_b", "base": None, "same": False}
    assert still.still(bones, fact, "right", (0, 29)) == bones


UPPER, LOWER = np.array([0.0, -0.3, 0.0]), np.array([0.0, -0.25, 0.0])


@pytest.fixture
def simple_body(monkeypatch):
    """A right arm with its shoulder at the origin, and a flat shirt 8 cm in front of it."""
    pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")
    import sys
    from types import SimpleNamespace

    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation as R

    def pose(bones):
        upper, lower = (
            R.from_quat([k["q"] for k in bones[b]]) for b in ("rightUpperArm", "rightLowerArm")
        )
        elbow = upper.apply(UPPER)
        wrist = elbow + (upper * lower).apply(LOWER)
        return {"right": np.stack([np.zeros_like(elbow), elbow, wrist], 1)}

    measure = SimpleNamespace(
        pose=pose, gaussian=lambda v, s: gaussian_filter1d(v, s, axis=0, mode="nearest")
    )
    onbody = SimpleNamespace(GLB="", sleeve=lambda p, bones: p[:, 1:, 2].min(1) - 0.08)
    monkeypatch.setitem(sys.modules, "measure", measure)
    monkeypatch.setitem(sys.modules, "onbody", onbody)
    return measure, onbody


def arm(finish, elbow, wrist, frames=20):
    """A still arm that goes through these two points, given as directions from the shoulder and from the elbow."""
    upper = finish.turn(UPPER, np.array(elbow))
    lower = upper.inv() * finish.turn(LOWER, np.array(wrist))
    keys = lambda r: [{"t_ms": 33 * i, "q": [float(x) for x in r.as_quat()]} for i in range(frames)]
    return {
        "rightUpperArm": keys(upper),
        "rightLowerArm": keys(lower),
        "rightHand": keys(upper * upper.inv()),
    }


def test_a_forearm_inside_the_shirt_comes_out_and_the_hand_stays(finish, simple_body):
    measure, onbody = simple_body
    bones = arm(finish, [-0.1, -0.27, 0.06], [0.1, 0.2, 0.15])
    before = measure.pose(bones)["right"]
    assert onbody.sleeve(before, {}).min() < -0.01
    new, done = finish.arms(bones, {"contact": True, "place": "Head"})
    after = measure.pose(new)["right"]
    assert onbody.sleeve(after, {}).min() > 0
    assert np.abs(after[:, 2] - before[:, 2]).max() < 0.001
    assert set(done) == {"right"}


def test_the_hand_comes_forward_only_when_it_touches_no_body(finish, simple_body):
    measure, _ = simple_body
    bones = arm(finish, [-0.1, -0.28, 0.0], [0.1, 0.2, 0.07])  # Too deep for the elbow alone.
    before = measure.pose(bones)["right"]
    free, _ = finish.arms(bones, {"contact": False, "place": "Neutral"})
    held, _ = finish.arms(bones, {"contact": True, "place": "Body"})
    assert (measure.pose(free)["right"][:, 2, 2] - before[:, 2, 2]).min() > 0.01
    assert np.abs(measure.pose(held)["right"][:, 2] - before[:, 2]).max() < 0.001


def test_an_arm_in_front_of_the_shirt_is_untouched(finish, simple_body):
    bones = arm(finish, [-0.1, -0.2, 0.2], [0.1, 0.2, 0.1])
    assert finish.arms(bones, {}) == (bones, {})


def test_a_hand_is_in_view_only_when_the_video_shows_it():
    pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")
    import hands

    never = np.zeros(40, bool)
    assert not hands.in_view(never).any()
    glimpse = never.copy()
    glimpse[20:22] = True
    assert not hands.in_view(glimpse).any()
    lost = never.copy()
    lost[5:15] = lost[20:30] = True  # Lost for five frames behind the other hand.
    assert hands.in_view(lost)[5:30].all()
    assert not hands.in_view(lost)[35:].any()
