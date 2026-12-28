"""The face step of signs-from-video, on an invented head: no video, no download and nothing from FLAME."""

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "signs-from-video"


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(FOLDER))
    monkeypatch.setenv("SIGNS_DATA", str(tmp_path))


@pytest.fixture
def cv2():
    return pytest.importorskip("cv2", reason="only in signs-from-video/requirements.txt")


@pytest.fixture
def scipy(cv2):
    return pytest.importorskip("scipy", reason="only in signs-from-video/requirements.txt")


@pytest.fixture
def skull(scipy):
    """Eight points; expression 0 raises the inner ends of the eyebrows, expression 1 the outer ends."""
    from faces import head

    shapes = np.zeros((8, 3, 400))
    shapes[0, 1, 300] = shapes[1, 1, 301] = 0.01

    class Matrix(np.ndarray):
        def todense(self):
            return np.asarray(self)

    flame = {
        "v_template": np.arange(24).reshape(8, 3) / 100,
        "f": np.array([[0, 0, 0], [1, 1, 1]]),
        "shapedirs": shapes,
        "weights": np.eye(8, 5),
        "posedirs": np.zeros((8, 3, 36)),
        "J_regressor": (np.ones((5, 8)) / 8).view(Matrix),
    }
    ends = head.INNER + head.OUTER
    marks = {
        "landmark_indices": np.array(ends),
        "lmk_face_idx": np.array([m in head.OUTER for m in ends], int),
        "lmk_b_coords": np.tile([1.0, 0, 0], (len(ends), 1)),
    }
    return head.Head(flame, {"lips": np.array([2])}, marks)


@pytest.fixture
def copier(skull):
    """One signer, six recordings of 41 frames, read every second frame."""
    from faces import tracks

    class Mouth:
        def solve(self, z, rest):
            return {k: np.zeros(len(z["at"])) for k in ("mouthSmile", "mouthFrown")}

    def recording(inner=0.0, outer=0.0):
        n = 21
        brows = np.zeros((n, 50))
        brows[:, 0], brows[:, 1] = 1 + inner, 1 + outer  # This signer's eyebrows are always raised.
        still = {
            "brows": brows * 0,
            "shape": brows * 0,
            "jaw": np.zeros((n, 3)),
            "lips": np.ones((n, 5)),
        }
        start = {"start_" + k: v[:3] for k, v in still.items()}
        return start | {
            "brows": brows,
            "at": np.arange(0, 41, 2),
            "sharp": np.ones(n),
            "lids": np.full(n, 0.1),
        }

    faces = {f"USUAL~USUAL~P1~{i}": recording() for i in range(6)}
    faces["WHO~WHO~P1"] = recording(-0.5, -0.5)
    faces["YES~YES~P1"] = recording(0.5, 0.5)
    faces["SAD~SAD~P1"] = recording(0.5, 0.0)
    v = np.array([0.35, 0.7, 1.0])[:, None]
    row = lambda a, b: v * np.r_[a, b, np.zeros(48)]
    brows = {
        "browDown": row(-1.0, -0.2),
        "browInnerUp": row(1.0, 0.0),
        "browOuterUp": row(0.3, 1.0),
    }
    return tracks.Copier(faces, brows, Mouth(), skull)


def test_eyebrows_are_compared_with_the_signers_usual_ones(copier):
    down, inner, outer = copier.brows("WHO~WHO~P1")[10]
    assert down > 0.35
    assert inner == outer == 0
    assert copier.brows("YES~YES~P1")[10, 2] > 0.35
    down, inner, outer = copier.brows("SAD~SAD~P1")[10]
    assert inner > 0.35
    assert down == outer == 0
    assert not copier.brows("USUAL~USUAL~P1~0").any()


def test_only_eyes_that_stay_shut_are_copied(copier):
    z = copier.faces["WHO~WHO~P1"]
    z["lids"][5:8] = 0.9  # A blink: 0.2 s.
    assert not copier.shut("WHO~WHO~P1", 30).any()
    z["lids"][5:16] = 0.9
    shut = copier.shut("WHO~WHO~P1", 30)
    assert shut[12:28].all()
    assert not shut[:8].any()


def test_the_face_waits_while_a_hand_hides_it(copier):
    z = copier.faces["YES~YES~P1"]
    z["brows"][8:13] += 5  # A hand in front of the eyes is read as wild eyebrows.
    cover = np.zeros((41, 2))
    free = copier.weights("YES~YES~P1", cover, 30)["browOuterUpLeft"]
    cover[14:27, 1] = 1
    held = copier.weights("YES~YES~P1", cover, 30)["browOuterUpLeft"]
    assert free.max() > 0.8
    assert np.ptp(held) < 0.05


def test_the_face_follows_the_speed_and_the_cut_of_the_clip(scipy):
    from faces import tracks

    clip = {"duration_ms": 500, "bone_tracks": {"head": []}, "expression_tracks": {"jawOpen": []}}
    ramp = {"browDownLeft": np.linspace(0, 1, 61), "browInnerUp": np.zeros(61)}
    # 1000 ms of video from frame 10 + 200 ms, played in 500 ms.
    out = tracks.add(clip, ramp, 10, 30, 1000, 200)
    keys = out["expression_tracks"]["browDownLeft"]
    assert keys[0] == {"t_ms": 0, "v": round(16 / 60, 3)}
    assert keys[-1]["v"] == pytest.approx(46 / 60, abs=0.01)
    assert set(out["expression_tracks"]) == {"browDownLeft"}
    assert out["bone_tracks"] is clip["bone_tracks"]


def test_lips_are_measured_against_the_distance_between_the_eyes(cv2):
    from faces import read

    p = np.zeros((68, 2))
    p[36], p[45] = (50, 80), (150, 80)
    p[51], p[62], p[66], p[57] = (100, 140), (100, 150), (100, 160), (100, 172)
    p[48], p[54] = (75, 145), (125, 145)
    assert read.measures(p) == pytest.approx(
        [0.1, 0.1, 0.12, 0.5, 0.1]
    )  # Corners above the middle: a smile.
    assert read.measures(2 * p + 7) == pytest.approx(read.measures(p))


def test_lip_points_are_read_between_the_cells(cv2):
    from faces import read

    y, x = np.mgrid[:64, :64]
    heat = np.exp(-((x - 20.3) ** 2 + (y - 40.6) ** 2) / 2)[None, None]
    assert read.peaks(heat)[0, 0] == pytest.approx([20.8, 41.1], abs=0.1)


def test_the_calibration_clip_is_valid_and_looks_straight_ahead(tmp_path, cv2):
    from faces import calibrate
    from sign_dsl import SignClip

    calibrate.make(str(tmp_path))
    clip = json.loads((tmp_path / "clips" / f"{calibrate.SIGN}.signclip.json").read_text())
    SignClip.model_validate(clip)
    assert {tuple(k["q"]) for k in clip["bone_tracks"]["head"]} == {(0, 0, 0, 1)}
    assert len(json.loads((tmp_path / "manifest.json").read_text())["signs"]) == 1


def test_the_avatars_have_the_shapes_that_are_copied(scipy):
    from faces import avatar, calibrate, lips

    avatars = FOLDER.parents[2] / "packs/asl-starter/avatars"
    for name in ("woman-b", "man-a"):
        points, triangles, shapes = avatar.load(avatars / f"{name}.glb", "face")
        assert triangles.max() < len(points)
        for shape in calibrate.BROWS:
            assert set(calibrate.names(shape)) <= set(shapes)
        assert {u if u in lips.SINGLE else u + "Left" for u in lips.UNITS} <= set(shapes)
        assert len(avatar.load(avatars / f"{name}.glb", "eyes")[0])


def test_flame_is_asked_for_and_its_file_cannot_run_code(tmp_path):
    from faces import models

    with pytest.raises(SystemExit, match=r"flame\.is\.tue\.mpg\.de"):
        models.flame()

    class Trap:
        def __reduce__(self):
            return Path.touch, (tmp_path / "trapped",)

    with pytest.raises(pickle.UnpicklingError):
        models.unpickle(pickle.dumps({"x": Trap()}))
    assert not (tmp_path / "trapped").exists()
