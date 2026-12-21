"""Alternate recordings of a sign: the rule that replaced picking takes by hand.

A sign whose clip cannot be fixed well enough (a long hand-tracking gap, or a collision the solver
cannot clear) may use another ASL Citizen training take of the same gloss:
- only the first `reserved_takes` training takes are eligible (the recognizers may train on the
  others, and a pack built from them would leak into their evaluation), never the take already used;
- each is extracted at one width (`alternate_max_width`) with the MediaPipe hand backend;
- a take is viable when it passes QC without any issue, has no gap of `gap_warning_ms`, a clean
  stroke and enough hand coverage, the same anchor hand, and a stroke within `stroke_ratio` of the
  original's length;
- the best viable take by `rank_key` wins, ties broken by take index. The take is recorded.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from sign_dsl import SignClip

from ..biomechanical_qc import measure_clip_geometry, measure_max_hand_gap_ms, validate_sign_clip
from .config import RepairConfig


@dataclass(frozen=True)
class TakeScore:
    member: str
    index: int
    rank: tuple
    viable: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "take": self.member,
            "take_index": self.index,
            "viable": self.viable,
            "reasons": list(self.reasons),
            "rank": list(self.rank),
        }


def eligible_takes(
    train_members: list[str], used_member: str | None, cfg: RepairConfig
) -> list[tuple[int, str]]:
    """The reserved training takes of a gloss other than the one already in the pack, as (index, member)."""
    return [(i, m) for i, m in enumerate(train_members[: cfg.reserved_takes]) if m != used_member]


def rank_key(clip: SignClip, cfg: RepairConfig) -> tuple:
    """Lexicographic quality key (lower is better), the one the first repair round ranked takes with."""
    report = validate_sign_clip(clip)
    geometry = measure_clip_geometry(clip)
    gap = measure_max_hand_gap_ms(clip)
    stroke = (clip.stroke.end_ms - clip.stroke.start_ms) if clip.stroke else 0
    coverage = geometry.active_hand_stroke_coverage
    speed = geometry.max_palm_speed_m_s
    return (
        int(not report.passed or stroke < 250 or stroke > 2900),
        int(gap >= cfg.gap_warning_ms),
        len(report.issues),
        int(coverage < cfg.min_coverage or speed > cfg.max_palm_speed_m_s),
        int(gap >= 120),
        -round(coverage, 2),
        round(speed, 2),
        gap,
    )


def score_take(
    clip: SignClip, original: SignClip, member: str, index: int, cfg: RepairConfig
) -> TakeScore:
    rank = rank_key(clip, cfg)
    reasons: list[str] = []
    if rank[0]:
        reasons.append("fails QC or stroke length")
    if rank[1]:
        reasons.append("hand-tracking gap")
    if rank[2]:
        reasons.append("QC issues")
    if rank[3]:
        reasons.append("hand coverage or palm speed")
    if clip.anchor_hand != original.anchor_hand:
        reasons.append("other anchor hand")
    if clip.stroke and original.stroke:
        ratio = (clip.stroke.end_ms - clip.stroke.start_ms) / max(
            1, original.stroke.end_ms - original.stroke.start_ms
        )
        if not cfg.stroke_ratio[0] <= ratio <= cfg.stroke_ratio[1]:
            reasons.append("stroke length differs")
    return TakeScore(member, index, rank, not reasons, tuple(reasons))


def choose_take(scores: Iterable[TakeScore]) -> TakeScore | None:
    viable = [s for s in scores if s.viable]
    return min(viable, key=lambda s: (s.rank, s.index)) if viable else None


def _extract_take_worker(task: tuple[str, str, bytes]) -> tuple[str, str, str | None, str | None]:
    """Extract and retarget one take in a worker set up by `fetch_asl_citizen._init_worker`."""
    from ..importers import fetch_asl_citizen
    from ..retarget_vrm import retarget_pose_sequence_to_vrm

    sign_id, member, blob = task
    extractor = fetch_asl_citizen._WORKER_EXTRACTOR
    assert extractor is not None
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tf.write(blob)
        path = Path(tf.name)
    try:
        seq = extractor.extract(
            path, sign_id=sign_id, language="ASL", license_id="MS-RESEARCH-NONCOMMERCIAL"
        )
        clip = retarget_pose_sequence_to_vrm(seq)
        return sign_id, member, clip.model_dump_json(exclude_none=True), None
    except (RuntimeError, ValueError, OSError) as exc:
        return sign_id, member, None, str(exc)
    finally:
        path.unlink(missing_ok=True)


def extract_takes(
    wanted: dict[str, list[tuple[int, str]]],
    out_dir: Path,
    *,
    model_path: Path,
    cfg: RepairConfig,
    workers: int,
    zip_url: str,
) -> dict[str, dict[str, str]]:
    """Extract every wanted take into `out_dir/<SIGN>.<index>.signclip.json` (cached on disk).

    Returns {sign: {member: path or error}}. Videos are streamed one at a time and deleted.
    """
    from remotezip import RemoteZip  # type: ignore[import-not-found]

    from ..importers.fetch_asl_citizen import _init_worker

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, str]] = {}
    pending: list[tuple[str, int, str]] = []
    for sign, takes in sorted(wanted.items()):
        for index, member in takes:
            path = out_dir / f"{sign}.{index}.signclip.json"
            failed = out_dir / f"{sign}.{index}.error"
            if path.is_file():
                results.setdefault(sign, {})[member] = str(path)
            elif failed.is_file():
                results.setdefault(sign, {})[member] = "error: " + failed.read_text(
                    encoding="utf-8"
                )
            else:
                pending.append((sign, index, member))
    if not pending:
        return results
    index_of = {(s, m): i for s, i, m in pending}
    with (
        RemoteZip(zip_url) as zf,
        ProcessPoolExecutor(
            max_workers=max(1, workers),
            initializer=_init_worker,
            initargs=(str(model_path), cfg.alternate_max_width, "mediapipe"),
        ) as pool,
    ):
        for start in range(0, len(pending), 24):
            chunk = pending[start : start + 24]
            tasks = [(s, m, zf.read(m)) for s, _, m in chunk]
            for sign, member, payload, error in pool.map(_extract_take_worker, tasks):
                index = index_of[(sign, member)]
                if payload is None:
                    (out_dir / f"{sign}.{index}.error").write_text(error or "", encoding="utf-8")
                    results.setdefault(sign, {})[member] = f"error: {error}"
                    continue
                path = out_dir / f"{sign}.{index}.signclip.json"
                compact = json.dumps(json.loads(payload), separators=(",", ":"))
                path.write_text(compact + "\n", encoding="utf-8")
                results.setdefault(sign, {})[member] = str(path)
            print(
                f"[alternates] extracted {min(start + 24, len(pending))}/{len(pending)}", flush=True
            )
    return results
