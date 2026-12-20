"""PopSign ASL v1.0 / Google Isolated Sign Language Recognition (GISLR) importer.

Converts pre-extracted MediaPipe Holistic `.parquet` landmark sequences (CC BY 4.0,
Georgia Tech / NTID / DPAN / Google) directly into validated VRM 1.0 `.signclip.json`
animations + `manifest.json` + `ATTRIBUTION.md`.

Because PopSign ASL v1.0 is licensed under CC BY 4.0, generated VRM packs may be
openly shared and redistributed as long as proper attribution is preserved.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sign_dsl import DominantHand, LexiconEntry, PackManifest, SignClip

from motion_pipeline.biomechanical_qc import measure_clip_geometry, validate_sign_clip
from motion_pipeline.retarget_vrm import (
    MP_LEFT_ELBOW,
    MP_LEFT_SHOULDER,
    MP_LEFT_WRIST,
    MP_NOSE,
    MP_RIGHT_ELBOW,
    MP_RIGHT_SHOULDER,
    MP_RIGHT_WRIST,
    PoseFrame,
    PoseSequence,
    retarget_pose_sequence_to_vrm,
)
from motion_pipeline.smoothing import Vec3

POPSIGN_ATTRIBUTION_TEXT = """# Attribution — PopSign ASL v1.0 (CC BY 4.0)

This sign language pack contains 3D VRM 1.0 skeletal animations retargeted from
MediaPipe Holistic landmark sequences in the **PopSign ASL v1.0** dataset
(also distributed via the Google Isolated Sign Language Recognition benchmark).

- **Original Dataset Creators:** Georgia Institute of Technology, National Technical
  Institute for the Deaf (NTID), Deaf Professional Arts Network (DPAN), and Google.
- **Original License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
  https://creativecommons.org/licenses/by/4.0/
- **Modifications Made:** Automated candidate quality filtering, shoulder-width
  coordinate normalization to VRM 1.0 Y-up meters, One-Euro temporal smoothing,
  quaternion hemisphere continuity enforcement, and biomechanical quality validation
  via `youtube4all-motion-pipeline`.
"""

_POSE_INDEX_MAP: dict[int, str] = {
    MP_NOSE: "nose",
    MP_LEFT_SHOULDER: "leftShoulder",
    MP_RIGHT_SHOULDER: "rightShoulder",
    MP_LEFT_ELBOW: "leftElbow",
    MP_RIGHT_ELBOW: "rightElbow",
    MP_LEFT_WRIST: "leftWrist",
    MP_RIGHT_WRIST: "rightWrist",
}

_REQUIRED_POSE_JOINTS = ("leftShoulder", "rightShoulder", "rightElbow", "rightWrist")
_TARGET_SHOULDER_WIDTH_M = 0.36

# Common English conversational aliases for high-frequency PopSign ASL glosses
_POPSIGN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "HELLO": ("hi", "hey", "greetings"),
    "THANKYOU": ("thank you", "thanks", "grateful"),
    "PLEASE": ("kindly",),
    "SORRY": ("apologize", "excuse me"),
    "YES": ("yeah", "yep", "correct", "agree"),
    "NO": ("nope", "not", "never"),
    "GOOD": ("great", "nice", "awesome", "fine", "well"),
    "BAD": ("poor", "terrible", "wrong"),
    "HAPPY": ("glad", "joy", "excited"),
    "SAD": ("unhappy", "upset"),
    "LOVE": ("adore",),
    "LIKE": ("enjoy", "prefer"),
    "LOOK": ("watch", "see", "view"),
    "LISTEN": ("hear", "audio", "sound"),
    "READ": ("book", "text", "article"),
    "FINISH": ("done", "complete", "end", "already"),
    "WAIT": ("hold on", "pause", "stay"),
    "GO": ("leave", "move", "walk"),
    "COME": ("arrive", "approach"),
    "MAKE": ("create", "build"),
    "THINK": ("idea", "believe", "consider"),
    "FRIEND": ("buddy", "partner", "pal"),
    "HOME": ("house",),
    "WATER": ("drink",),
    "FOOD": ("eat", "meal"),
    "TIME": ("clock", "hour"),
    "NOW": ("today", "currently"),
    "TOMORROW": ("next day",),
    "YESTERDAY": ("last day",),
    "ALL": ("everyone", "every", "everything"),
    "MORE": ("extra", "plus", "additional"),
    "WHO": ("person",),
    "WHERE": ("place", "location"),
    "WHY": ("reason",),
    "WHAT": ("which",),
    "HOW": ("way", "method"),
    "TV": ("video", "television", "screen"),
    "CALLONPHONE": ("call", "phone"),
}


@dataclass(frozen=True)
class PopSignRow:
    """Single landmark observation from a GISLR/PopSign parquet table."""

    frame: int
    landmark_type: str  # "pose" | "left_hand" | "right_hand" | "face"
    landmark_index: int
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class PopSignQualityScore:
    """Heuristic quality metrics used to pick the cleanest Deaf signer clip per sign."""

    frame_count: int
    pose_completeness: float
    hand_completeness: float
    wrist_jitter: float
    overall_score: float


def _is_finite_xyz(x: float, y: float, z: float) -> bool:
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(z)


def read_popsign_parquet_rows(parquet_path: Path | bytes) -> list[PopSignRow]:
    """Read a GISLR/PopSign `.parquet` file or in-memory bytes into PopSignRow objects."""
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Reading PopSign .parquet files requires pyarrow. "
            "Install with: uv sync --extra popsign"
        ) from exc

    source = pa.BufferReader(parquet_path) if isinstance(parquet_path, (bytes, bytearray)) else parquet_path
    table = pq.read_table(
        source,
        columns=["frame", "type", "landmark_index", "x", "y", "z"],
        filters=[("type", "in", ["pose", "left_hand", "right_hand"])],
    )
    cols = table.to_pydict()
    rows: list[PopSignRow] = []
    for frame, ltype, idx, x, y, z in zip(
        cols["frame"],
        cols["type"],
        cols["landmark_index"],
        cols["x"],
        cols["y"],
        cols["z"],
        strict=True,
    ):
        if ltype not in ("pose", "left_hand", "right_hand"):
            continue
        if x is None or y is None or z is None:
            continue
        fx, fy, fz = float(x), float(y), float(z)
        if not _is_finite_xyz(fx, fy, fz):
            continue
        rows.append(
            PopSignRow(
                frame=int(frame),
                landmark_type=str(ltype),
                landmark_index=int(idx),
                x=fx,
                y=fy,
                z=fz,
            )
        )
    return rows


def _interpolate_missing_points(
    series: list[Vec3 | None],
    max_gap: int = 3,
) -> list[Vec3 | None]:
    """Linearly interpolate short NaN landmark dropouts up to max_gap consecutive frames."""
    out = list(series)
    n = len(out)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        start = i
        while i < n and out[i] is None:
            i += 1
        end = i  # first non-None after gap (or n)
        gap_len = end - start
        if 0 < start and end < n and gap_len <= max_gap:
            p0 = out[start - 1]
            p1 = out[end]
            assert p0 is not None and p1 is not None
            for k in range(gap_len):
                alpha = (k + 1) / (gap_len + 1)
                out[start + k] = (
                    p0[0] + (p1[0] - p0[0]) * alpha,
                    p0[1] + (p1[1] - p0[1]) * alpha,
                    p0[2] + (p1[2] - p0[2]) * alpha,
                )
    return out


def _interpolate_hand_series(
    raw_hands: list[list[Vec3] | None],
    max_gap: int = 4,
) -> list[list[Vec3] | None]:
    """Linearly interpolate short hand-tracking dropouts (<= max_gap frames) across all 21 landmarks."""
    n = len(raw_hands)
    out = list(raw_hands)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        start = i
        while i < n and out[i] is None:
            i += 1
        end = i
        gap_len = end - start
        if 0 < start and end < n and gap_len <= max_gap:
            h0 = out[start - 1]
            h1 = out[end]
            assert h0 is not None and h1 is not None
            for k in range(gap_len):
                alpha = (k + 1) / (gap_len + 1)
                out[start + k] = [
                    (
                        h0[j][0] + (h1[j][0] - h0[j][0]) * alpha,
                        h0[j][1] + (h1[j][1] - h0[j][1]) * alpha,
                        h0[j][2] + (h1[j][2] - h0[j][2]) * alpha,
                    )
                    for j in range(21)
                ]
    return out


def rows_to_pose_sequence(
    rows: Iterable[PopSignRow],
    *,
    sign_id: str,
    fps: int = 30,
    aspect_ratio: float = 0.75,
    pose_z_scale: float = 0.14,
) -> tuple[PoseSequence, PopSignQualityScore]:
    """Convert GISLR/PopSign landmark rows into a shoulder-normalized VRM PoseSequence + QC score.

    PopSign smartphone portrait videos (Pixel 4A, ~3:4 aspect) normalize x by width and y by height
    independently; multiplying x by `aspect_ratio` (w/h, default 0.75) restores isotropic geometry.
    MediaPipe Pose image-space `z` is ~5-6x exaggerated relative to real meter depth (wrists appear
    1.2-1.8 m ahead of shoulders); scaling pose `z` by `pose_z_scale` (default 0.16) restores
    natural face-contact depth (X-13).
    MediaPipe (+X signer-left, +Y down, +Z away) maps via proper rotation (det=+1) to
    VRM 1.0 (+X signer-left, +Y up, +Z forward): `(x * aspect_ratio, -y, -z)`.
    """
    by_frame: dict[int, dict[str, dict[int, Vec3]]] = {}
    for row in rows:
        if not _is_finite_xyz(row.x, row.y, row.z):
            continue
        if row.landmark_type == "pose" and row.landmark_index not in _POSE_INDEX_MAP:
            continue
        frame_bucket = by_frame.setdefault(row.frame, {})
        type_bucket = frame_bucket.setdefault(row.landmark_type, {})
        if row.landmark_type == "pose":
            type_bucket[row.landmark_index] = (row.x * aspect_ratio, -row.y, -row.z * pose_z_scale)
        else:
            type_bucket[row.landmark_index] = (row.x * aspect_ratio, -row.y, -row.z * aspect_ratio)

    frame_ids = sorted(by_frame.keys())
    if not frame_ids:
        raise ValueError("No valid pose or hand landmarks found in PopSign sequence")

    # Trim dead leading/trailing frames where neither hand is detected (keeps +-2 context frames) (X-15)
    hand_frame_positions = [
        idx
        for idx, fid in enumerate(frame_ids)
        if len(by_frame[fid].get("right_hand", {})) >= 21
        or len(by_frame[fid].get("left_hand", {})) >= 21
    ]
    if len(hand_frame_positions) >= 4:
        trim_lo = max(0, hand_frame_positions[0] - 2)
        trim_hi = min(len(frame_ids) - 1, hand_frame_positions[-1] + 2)
        frame_ids = frame_ids[trim_lo : trim_hi + 1]

    # Estimate median shoulder width & shoulder midpoint for signer-invariant meter scaling
    shoulder_widths: list[float] = []
    shoulder_centers: list[Vec3] = []
    for fid in frame_ids:
        pose = by_frame[fid].get("pose", {})
        ls = pose.get(MP_LEFT_SHOULDER)
        rs = pose.get(MP_RIGHT_SHOULDER)
        if ls is not None and rs is not None:
            dist = math.sqrt((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2 + (ls[2] - rs[2]) ** 2)
            if dist > 1e-4:
                shoulder_widths.append(dist)
                shoulder_centers.append(
                    ((ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5, (ls[2] + rs[2]) * 0.5)
                )

    if shoulder_widths:
        sorted_w = sorted(shoulder_widths)
        med_w = sorted_w[len(sorted_w) // 2]
        scale = _TARGET_SHOULDER_WIDTH_M / max(med_w, 1e-4)
        cx = sorted(c[0] for c in shoulder_centers)[len(shoulder_centers) // 2]
        cy = sorted(c[1] for c in shoulder_centers)[len(shoulder_centers) // 2]
        cz = sorted(c[2] for c in shoulder_centers)[len(shoulder_centers) // 2]
    else:
        scale = 1.0
        cx, cy, cz = 0.0, 0.0, 0.0

    def _norm_pt(p: Vec3) -> Vec3:
        return ((p[0] - cx) * scale, (p[1] - cy) * scale, (p[2] - cz) * scale)

    # Interpolate short pose joint dropouts across frames
    joint_series: dict[str, list[Vec3 | None]] = {}
    for mp_idx, jname in _POSE_INDEX_MAP.items():
        raw_series: list[Vec3 | None] = []
        for fid in frame_ids:
            pt = by_frame[fid].get("pose", {}).get(mp_idx)
            raw_series.append(_norm_pt(pt) if pt is not None else None)
        joint_series[jname] = _interpolate_missing_points(raw_series, max_gap=3)

    # Interpolate short 1..4 frame hand-tracking dropouts across 21 landmarks (X-15)
    raw_r_hands: list[list[Vec3] | None] = []
    raw_l_hands: list[list[Vec3] | None] = []
    for fid in frame_ids:
        r_raw = by_frame[fid].get("right_hand", {})
        l_raw = by_frame[fid].get("left_hand", {})
        raw_r_hands.append([_norm_pt(r_raw[k]) for k in range(21)] if len(r_raw) >= 21 else None)
        raw_l_hands.append([_norm_pt(l_raw[k]) for k in range(21)] if len(l_raw) >= 21 else None)
    r_hand_series = _interpolate_hand_series(raw_r_hands, max_gap=4)
    l_hand_series = _interpolate_hand_series(raw_l_hands, max_gap=4)

    frames: list[PoseFrame] = []
    pose_complete_frames = 0
    hand_complete_frames = 0
    right_hand_count = 0
    left_hand_count = 0
    wrist_steps: list[float] = []
    prev_wrist: Vec3 | None = None

    first_fid = frame_ids[0]
    for i, fid in enumerate(frame_ids):
        t_ms = round(((fid - first_fid) / max(1, fps)) * 1000)
        joints: dict[str, Vec3] = {}
        for jname, series in joint_series.items():
            if series[i] is not None:
                joints[jname] = series[i]  # type: ignore[assignment]

        r_hand = r_hand_series[i]
        l_hand = l_hand_series[i]

        # Anchor pose wrist (x, y) to the higher-precision 21-point hand wrist when tracked (X-13)
        if r_hand is not None and "rightWrist" in joints:
            joints["rightWrist"] = (r_hand[0][0], r_hand[0][1], joints["rightWrist"][2])
        if l_hand is not None and "leftWrist" in joints:
            joints["leftWrist"] = (l_hand[0][0], l_hand[0][1], joints["leftWrist"][2])

        if all(k in joints for k in _REQUIRED_POSE_JOINTS):
            pose_complete_frames += 1

        rw = joints.get("rightWrist")
        if rw is not None:
            if prev_wrist is not None:
                step = math.sqrt(
                    (rw[0] - prev_wrist[0]) ** 2
                    + (rw[1] - prev_wrist[1]) ** 2
                    + (rw[2] - prev_wrist[2]) ** 2
                )
                wrist_steps.append(step)
            prev_wrist = rw

        if r_hand is not None:
            right_hand_count += 1
        if l_hand is not None:
            left_hand_count += 1
        if r_hand is not None or l_hand is not None:
            hand_complete_frames += 1

        frames.append(
            PoseFrame(
                t_ms=t_ms,
                pose_joints=joints,
                right_hand=r_hand,
                left_hand=l_hand,
            )
        )

    n_frames = len(frames)
    pose_comp = pose_complete_frames / n_frames
    hand_comp = hand_complete_frames / n_frames
    mean_jitter = (sum(wrist_steps) / len(wrist_steps)) if wrist_steps else 0.25

    anchor_hand: DominantHand
    if right_hand_count > 0 and left_hand_count > 0 and min(right_hand_count, left_hand_count) >= 0.4 * max(right_hand_count, left_hand_count):
        anchor_hand = "both"
    elif left_hand_count > right_hand_count:
        anchor_hand = "left"
    else:
        anchor_hand = "right"

    # X-14: PopSign signers hold the smartphone in the non-signing hand. When one hand is
    # strictly never detected (0 frames) while the active hand is tracked, drop the phone-holding
    # arm's elbow/wrist so the avatar keeps the idle arm relaxed at rest instead of raised forward.
    if anchor_hand == "right" and left_hand_count == 0 and right_hand_count >= 3:
        for frame in frames:
            frame.pose_joints.pop("leftElbow", None)
            frame.pose_joints.pop("leftWrist", None)
    elif anchor_hand == "left" and right_hand_count == 0 and left_hand_count >= 3:
        for frame in frames:
            frame.pose_joints.pop("rightElbow", None)
            frame.pose_joints.pop("rightWrist", None)

    # Prefer natural isolated sign durations (~15..75 frames at 30fps)
    if 15 <= n_frames <= 75:
        duration_bonus = 1.0
    elif 9 <= n_frames < 15 or 75 < n_frames <= 105:
        duration_bonus = 0.65
    else:
        duration_bonus = 0.20

    overall = (
        0.55 * hand_comp
        + 0.25 * pose_comp
        + 0.20 * duration_bonus
        - min(0.5, mean_jitter * 1.5)
    )

    sequence = PoseSequence(
        sign_id=sign_id.strip().upper().replace("-", "_").replace(" ", "_"),
        language="ASL",
        fps=fps,
        source="mocap_mediapipe",
        license="CC-BY-4.0",
        frames=frames,
        anchor_hand=anchor_hand,
    )
    score = PopSignQualityScore(
        frame_count=n_frames,
        pose_completeness=round(pose_comp, 4),
        hand_completeness=round(hand_comp, 4),
        wrist_jitter=round(mean_jitter, 4),
        overall_score=round(overall, 4),
    )
    return sequence, score


def select_best_sequence_for_sign(
    candidates: list[tuple[PoseSequence, PopSignQualityScore]],
) -> tuple[PoseSequence, PopSignQualityScore]:
    """Select the highest-scoring Deaf signer recording among candidates for a single sign."""
    if not candidates:
        raise ValueError("At least one candidate sequence is required")
    return max(
        candidates,
        key=lambda item: (
            item[1].frame_count >= 9,
            item[1].overall_score,
            item[1].hand_completeness,
            item[1].pose_completeness,
        ),
    )


_POPSIGN_CANONICAL_ID_MAP: dict[str, str] = {
    "THANKYOU": "THANK_YOU",
}


def build_popsign_pack(
    *,
    dataset_root: Path,
    train_csv_path: Path,
    output_pack_dir: Path,
    pack_id: str = "asl-popsign-250",
    max_candidates_per_sign: int = 12,
    sign_limit: int | None = None,
    fps: int = 30,
    min_clip_duration_ms: int = 300,
) -> PackManifest:
    """Convert a local PopSign ASL v1.0 / GISLR dataset into a CC-BY-4.0 VRM 1.0 pack."""
    grouped: dict[str, list[Path]] = {}
    with train_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sign = (row.get("sign") or "").strip()
            rel_path = (row.get("path") or "").strip()
            if not sign or not rel_path:
                continue
            bucket = grouped.setdefault(sign, [])
            if len(bucket) < max_candidates_per_sign:
                full = dataset_root / rel_path
                if full.is_file():
                    bucket.append(full)

    clips_dir = output_pack_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    entries: list[LexiconEntry] = []

    for sign_name in sorted(grouped.keys()):
        if sign_limit is not None and len(entries) >= sign_limit:
            break
        raw_id = sign_name.strip().upper().replace("-", "_").replace(" ", "_")
        sign_id = _POPSIGN_CANONICAL_ID_MAP.get(raw_id, raw_id)
        candidates: list[tuple[PoseSequence, PopSignQualityScore]] = []

        for parquet_file in grouped[sign_name]:
            try:
                rows = read_popsign_parquet_rows(parquet_file)
                seq, qscore = rows_to_pose_sequence(rows, sign_id=sign_id, fps=fps)
                candidates.append((seq, qscore))
            except ValueError:
                continue

        if not candidates:
            continue

        # Evaluate candidates and pick the best clip with valid QC, bounded stroke (250..2900 ms),
        # minimal forearm-torso grazing (<= 0.5 cm preferred), high active-hand coverage, and
        # consistent right-hand dominance.
        valid_evaluated: list[tuple[tuple[bool, bool, bool, bool, bool, bool, float, float], SignClip]] = []
        for cand_seq, cand_q in candidates:
            cand_clip = retarget_pose_sequence_to_vrm(cand_seq)
            if cand_clip.duration_ms < min_clip_duration_ms or cand_clip.stroke is None:
                continue
            qc = validate_sign_clip(cand_clip)
            if not qc.passed:
                continue
            stroke_dur = cand_clip.stroke.end_ms - cand_clip.stroke.start_ms
            geom = measure_clip_geometry(cand_clip)
            rank_key = (
                250 <= stroke_dur <= 2900,
                geom.max_palm_speed_m_s <= 4.0,
                geom.active_hand_stroke_coverage >= 0.50,
                geom.max_forearm_torso_pen_m <= 0.005,
                geom.active_hand_stroke_coverage >= 0.70,
                cand_seq.anchor_hand != "left",
                -geom.max_forearm_torso_pen_m,
                cand_q.overall_score + 0.35 * geom.active_hand_stroke_coverage,
            )
            valid_evaluated.append((rank_key, cand_clip))

        if not valid_evaluated:
            continue
        valid_evaluated.sort(key=lambda item: item[0], reverse=True)
        clip = valid_evaluated[0][1]

        rel_clip_path = f"clips/{clip.sign_id}.signclip.json"
        (output_pack_dir / rel_clip_path).write_text(
            json.dumps(clip.model_dump(mode="json", exclude_none=True), indent=2) + "\n",
            encoding="utf-8",
        )
        base_alias = sign_name.lower().replace("_", " ")
        aliases = sorted({base_alias, *_POPSIGN_SYNONYMS.get(clip.sign_id, ())})
        entries.append(
            LexiconEntry(
                sign_id=clip.sign_id,
                gloss=sign_name.upper(),
                aliases=aliases,
                tags=["popsign", "asl", "deaf-native"],
                duration_ms=clip.duration_ms,
                clip_path=rel_clip_path,
            )
        )

    manifest = PackManifest(
        version="1.0",
        pack_id=pack_id,
        language="ASL",
        display_name=f"PopSign ASL Pack ({len(entries)} signs, CC BY 4.0)",
        license="CC-BY-4.0",
        has_fingerspelling=True,
        signs=entries,
    )
    (output_pack_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    (output_pack_dir / "ATTRIBUTION.md").write_text(POPSIGN_ATTRIBUTION_TEXT, encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert PopSign ASL v1.0 / Kaggle GISLR .parquet files (CC BY 4.0) to a VRM 1.0 pack."
    )
    parser.add_argument("--dataset-root", type=Path, required=True, help="Directory containing train.csv and train_landmark_files/")
    parser.add_argument("--train-csv", type=Path, default=None, help="Path to train.csv (defaults to <dataset-root>/train.csv)")
    parser.add_argument("--output-pack-dir", type=Path, required=True, help="Output pack directory (e.g. packs/asl-popsign-250)")
    parser.add_argument("--pack-id", default="asl-popsign-250")
    parser.add_argument("--max-candidates", type=int, default=12, help="Max candidate recordings evaluated per sign")
    parser.add_argument("--sign-limit", type=int, default=None, help="Optional cap on number of signs to export")
    args = parser.parse_args(argv)

    train_csv = args.train_csv or (args.dataset_root / "train.csv")
    manifest = build_popsign_pack(
        dataset_root=args.dataset_root,
        train_csv_path=train_csv,
        output_pack_dir=args.output_pack_dir,
        pack_id=args.pack_id,
        max_candidates_per_sign=args.max_candidates,
        sign_limit=args.sign_limit,
    )
    print(
        f"Built CC-BY-4.0 PopSign pack '{manifest.pack_id}' with {len(manifest.signs)} validated signs "
        f"-> {args.output_pack_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
