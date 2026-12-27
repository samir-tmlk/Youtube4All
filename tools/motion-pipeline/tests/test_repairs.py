"""Pack repairs (motion_pipeline.repairs): synthetic clips and the CC BY starter pack only."""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import pytest
from sign_dsl import SignClip

from motion_pipeline.biomechanical_qc import measure_max_hand_gap_ms, validate_sign_clip
from motion_pipeline.importers.fetch_asl_citizen import read_provenance, write_provenance
from motion_pipeline.repairs import engine, rules
from motion_pipeline.repairs.config import RepairConfig
from motion_pipeline.repairs.gaps import find_hand_gaps, hermite_shape, reconstruct_gaps
from motion_pipeline.repairs.quat import angle_between, from_axis_angle, slerp
from motion_pipeline.repairs.takes import TakeScore, choose_take, eligible_takes, score_take
from motion_pipeline.repairs.timing import ease_fast_transitions, transition_peaks
from motion_pipeline.repairs.torso import clear_torso, torso_collision_times

STARTER = Path(__file__).resolve().parents[3] / "packs" / "asl-starter"
CFG = RepairConfig()


def starter_clip(sign: str) -> SignClip:
    return SignClip.model_validate_json((STARTER / "clips" / f"{sign}.signclip.json").read_text())


def hurried(clip: SignClip, lead_ms: int) -> SignClip:
    """The same sign with only `lead_ms` to get from rest to the stroke, and to get back."""
    start, end = clip.stroke.start_ms, clip.stroke.end_ms
    tail = clip.duration_ms - end

    def at(t: int) -> int:
        if t < start:
            return round(t * lead_ms / start)
        return t - start + lead_ms if t <= end else end - start + lead_ms + round((t - end) * lead_ms / tail)

    data = clip.model_dump(mode="json")
    data["duration_ms"], data["stroke"] = at(clip.duration_ms), {"start_ms": at(start), "end_ms": at(end)}
    for tracks in (data["bone_tracks"], data["expression_tracks"]):
        for track in tracks.values():
            for key in track:
                key["t_ms"] = at(key["t_ms"])
    return SignClip.model_validate(data)


def keys(track: list[tuple[int, tuple[float, float, float, float]]]) -> list[dict]:
    return [{"t_ms": t, "q": list(q)} for t, q in track]


def synthetic_clip(hand_times: list[int], *, duration: int = 1200, stroke=(200, 1000)) -> SignClip:
    """A right-handed clip whose arm is keyed every 33 ms and whose hand only at `hand_times`."""
    arm_times = list(range(0, duration + 1, 33))
    turn = lambda t: from_axis_angle((0, 0, 1), 0.8 * t / duration)
    bend = lambda t: from_axis_angle((1, 0, 0), 0.6 * math.sin(math.pi * t / duration))
    return SignClip.model_validate(
        {
            "version": "1.0",
            "sign_id": "TEST",
            "language": "ASL",
            "fps": 30,
            "duration_ms": duration,
            "license": "CC-BY-4.0",
            "source": "mocap_mediapipe",
            "anchor_hand": "right",
            "stroke": {"start_ms": stroke[0], "end_ms": stroke[1]},
            "bone_tracks": {
                "rightUpperArm": keys([(t, turn(t)) for t in arm_times]),
                "rightLowerArm": keys([(t, turn(t)) for t in arm_times]),
                "rightHand": keys([(t, bend(t)) for t in hand_times]),
                "rightIndexProximal": keys([(t, bend(t)) for t in hand_times]),
            },
        }
    )


# ---------------------------------------------------------------- gaps


def test_hermite_shape_meets_the_measured_keys():
    for m, n in [(0, 0), (1.3, 0.4), (0.2, 1.3)]:
        assert hermite_shape(0, m, n) == 0
        assert hermite_shape(1, m, n) == pytest.approx(1)
    # Zero end speeds give the plain smoothstep.
    assert hermite_shape(0.25, 0, 0) == pytest.approx(0.15625)


def test_finds_interior_and_edge_gaps_like_the_qc_metric():
    hand = [t for t in range(0, 1201, 33) if not 400 < t < 800]
    clip = synthetic_clip(hand)
    gaps = find_hand_gaps(clip, "right", 200)
    assert [(g.lo, g.hi) for g in gaps] == [(396, 825)]
    assert measure_max_hand_gap_ms(clip) == 429
    late = synthetic_clip([t for t in range(0, 1201, 33) if t >= 600])
    assert [(g.lo, g.hi) for g in find_hand_gaps(late, "right", 200)] == [(None, 627)]


def test_reconstruction_keeps_measured_keys_and_closes_the_gap():
    hand = [t for t in range(0, 1201, 33) if not 400 < t < 800]
    clip = synthetic_clip(hand)
    fixed, gaps = reconstruct_gaps(clip, CFG)
    assert len(gaps) == 1
    assert measure_max_hand_gap_ms(fixed) < CFG.gap_warning_ms
    assert not [i for i in validate_sign_clip(fixed).issues if i.code == "HAND_TRACKING_GAP"]
    before = {k.t_ms: k.q for k in clip.bone_tracks["rightHand"]}
    after = {k.t_ms: k.q for k in fixed.bone_tracks["rightHand"]}
    for t, q in before.items():
        assert angle_between(q, after[t]) < 1e-9
    # Filled at the arm's key times, smoothly between the measured ends.
    filled = sorted(set(after) - set(before))
    assert filled == [t for t in range(0, 1201, 33) if 400 < t < 800]
    steps = [angle_between(after[a], after[b]) for a, b in pairwise(filled)]
    assert max(steps) < 0.1
    # Fingers get the same times; same input, same output.
    assert {k.t_ms for k in fixed.bone_tracks["rightIndexProximal"]} == set(after)
    assert reconstruct_gaps(clip, CFG)[0] == fixed


def test_reconstruction_eases_from_rest_when_the_hand_appears_late():
    clip = synthetic_clip([t for t in range(0, 1201, 33) if t >= 600])
    fixed, gaps = reconstruct_gaps(clip, CFG)
    assert gaps[0].lo is None
    hand = {k.t_ms: k.q for k in fixed.bone_tracks["rightHand"]}
    first_seen = hand[627]
    assert angle_between(hand[0], (0, 0, 0, 1)) < 1e-9  # rest until the ease begins
    assert angle_between(hand[627 - 33], first_seen) < angle_between(hand[627 - 330], first_seen)


def test_reconstruction_on_a_starter_clip():
    clip = starter_clip("HUNGRY")
    assert measure_max_hand_gap_ms(clip) >= 1000
    fixed, gaps = reconstruct_gaps(clip, CFG)
    assert gaps and measure_max_hand_gap_ms(fixed) < CFG.gap_warning_ms
    assert validate_sign_clip(fixed).passed


# ---------------------------------------------------------------- timing and torso


def test_slows_a_too_fast_preparation_and_return_but_not_the_stroke():
    clip = hurried(starter_clip("STOP"), 70)
    assert max(transition_peaks(clip).values()) > CFG.max_angular_velocity_rad_s
    fixed, record = ease_fast_transitions(clip, CFG)
    assert record and record["applied"]
    assert max(transition_peaks(fixed).values()) <= CFG.max_angular_velocity_rad_s
    assert fixed.stroke.end_ms - fixed.stroke.start_ms == clip.stroke.end_ms - clip.stroke.start_ms
    assert not [i for i in validate_sign_clip(fixed).issues if i.code == "HIGH_ANGULAR_VELOCITY"]
    assert ease_fast_transitions(fixed, CFG) == (fixed, None)


@pytest.mark.parametrize("sign", ["GO", "POOL"])
def test_torso_clearance_on_starter_clips(sign):
    clip = starter_clip(sign)
    assert torso_collision_times(clip, CFG)
    fixed, record = clear_torso(clip, CFG)
    assert record and all(side["cleared"] for side in record.values())
    assert not torso_collision_times(fixed, CFG)
    assert all(side["deg"] <= max(CFG.torso_angles_deg) for side in record.values())
    # Only the upper arm moves.
    for name, track in clip.bone_tracks.items():
        if not name.endswith("UpperArm"):
            assert fixed.bone_tracks[name] == track
    assert clear_torso(clip, CFG) == (fixed, record)


# ---------------------------------------------------------------- alternate takes


def test_only_reserved_unused_takes_are_eligible():
    members = [f"take{i}.mp4" for i in range(6)]
    assert eligible_takes(members, "take1.mp4", CFG) == [(0, "take0.mp4"), (2, "take2.mp4")]
    assert eligible_takes(members, None, CFG) == [
        (0, "take0.mp4"),
        (1, "take1.mp4"),
        (2, "take2.mp4"),
    ]


def test_take_viability_and_choice():
    original = synthetic_clip(list(range(0, 1201, 33)))
    good = score_take(original, original, "a.mp4", 2, CFG)
    assert good.viable, good.reasons
    other_hand = original.model_copy(update={"anchor_hand": "left"})
    assert "other anchor hand" in score_take(other_hand, original, "b.mp4", 0, CFG).reasons
    short = synthetic_clip(list(range(0, 1201, 33)), stroke=(200, 500))
    assert "stroke length differs" in score_take(short, original, "c.mp4", 0, CFG).reasons
    gappy = synthetic_clip([t for t in range(0, 1201, 33) if not 300 < t < 900])
    assert "hand-tracking gap" in score_take(gappy, original, "d.mp4", 0, CFG).reasons
    tie = TakeScore("e.mp4", 0, good.rank, True, ())
    assert choose_take([good, tie]).member == "e.mp4"
    assert choose_take([TakeScore("f.mp4", 0, good.rank, False, ("x",))]) is None


# ---------------------------------------------------------------- rules


def test_contact_rule():
    before = {c: 0.30 for c in rules.CHANNELS} | {"hands": 0.004, "right_on_left_forearm": 0.07}
    same = rules.contact_targets(before, before, CFG)
    assert same == []
    after = dict(before) | {"hands": 0.05, "right_on_left_forearm": -0.03}
    targets = {t["channel"]: t for t in rules.contact_targets(before, after, CFG)}
    assert targets["hands"]["reason"] == "lost"
    assert targets["hands"]["hi"] == CFG.contact_touch_m
    assert targets["right_on_left_forearm"]["reason"] == "inside"
    assert targets["right_on_left_forearm"]["hi"] == 0.07
    assert rules.solve_bones([{"channel": "right_head"}]) == ["rightUpperArm", "rightLowerArm"]
    assert len(rules.solve_bones(list(targets.values()))) == 4


def test_revert_rule():
    hit = {"top1_hit": True, "top5_hit": True}
    top5 = {"top1_hit": False, "top5_hit": True}
    miss = {"top1_hit": False, "top5_hit": False}
    assert rules.recognition_change({"a": hit, "b": None}, {"a": top5, "b": hit}) == (
        ["a top1"],
        [],
    )
    lost, gained = rules.recognition_change({"a": hit, "b": miss}, {"a": miss, "b": top5})
    assert (lost, gained) == (["a top1"], ["b top5"])
    assert rules.keep_repair(True, [], [])
    assert not rules.keep_repair(True, ["a top1"], [])
    assert rules.keep_repair(True, ["a top1"], ["b top5"])
    assert not rules.keep_repair(False, [], ["b top1"])


def test_provenance_round_trip(tmp_path):
    write_provenance(tmp_path, {"B": {"take": "b.mp4"}, "A": {"take": "a.mp4"}})
    assert list(read_provenance(tmp_path)) == ["A", "B"]
    assert read_provenance(tmp_path / "missing") == {}


def test_config_is_one_serialisable_record():
    data = json.loads(json.dumps(CFG.to_dict()))
    assert data["gap_warning_ms"] == 200 and data["solve_max_deg"] == 10


# ---------------------------------------------------------------- engine bridge

needs_engine = pytest.mark.skipif(
    not engine.engine_available(), reason="needs Node.js and the repository's npm install"
)


@needs_engine
def test_engine_measures_starter_signs(tmp_path):
    result = engine.measure_pack(STARTER, ["HELLO", "STOP"], CFG, tmp_path)
    assert sorted(result) == ["HELLO", "STOP"]
    for m in result.values():
        assert set(m["overlaps"]) == {"hands", "body", "legs"}
        assert set(m["contact_min_m"]) == set(rules.CHANNELS)
    # STOP: the right palm meets the left palm.
    assert result["STOP"]["contact_min_m"]["hands"] < 0.03
    assert result["HELLO"]["contact_min_m"]["right_head"] > 0.05


def test_slerp_extrapolates_along_the_arc():
    a = (0.0, 0.0, 0.0, 1.0)
    b = from_axis_angle((0, 1, 0), 0.5)
    assert angle_between(slerp(a, b, 1.2), a) == pytest.approx(0.6)


def test_exact_mcnemar():
    from motion_pipeline.repairs.compare import mcnemar_exact, paired

    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    result = paired({"A": True, "B": False, "C": True}, {"A": False, "B": True, "C": True})
    assert (result["a"], result["b"], result["lost"], result["gained"]) == (2, 2, ["A"], ["B"])
