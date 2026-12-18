"""Video/webcam and SMPLer-X+WiLoR pose extraction adapters for Youtube4All.

Two supported offline capture backends:
1. Fast mode (macOS / CPU): `mediapipe.tasks.python.vision.HolisticLandmarker`
   from local video files (MP4/MOV/WEBM) or webcam recordings.
2. High-quality GPU mode (SSPCloud NVIDIA T4): imports pre-extracted SMPLer-X body +
   WiLoR hand + MediaPipe Face JSON frames into a unified PoseSequence.

Both backends emit the exact same `PoseSequence` -> `retarget_pose_sequence_to_vrm` ->
`biomechanical_qc` -> `.signclip.json` pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Self

from sign_dsl import DominantHand, SignClip, SignLanguageCode

from .biomechanical_qc import validate_sign_clip
from .retarget_vrm import (
    MP_LEFT_EAR,
    MP_LEFT_ELBOW,
    MP_LEFT_SHOULDER,
    MP_LEFT_WRIST,
    MP_NOSE,
    MP_RIGHT_EAR,
    MP_RIGHT_ELBOW,
    MP_RIGHT_SHOULDER,
    MP_RIGHT_WRIST,
    PoseFrame,
    PoseSequence,
    convert_mediapipe_world_point,
    retarget_pose_sequence_to_vrm,
)


def load_smplerx_wilor_export(
    export_json_path: Path,
    *,
    sign_id: str,
    language: SignLanguageCode = "ASL",
    license_id: str = "CC-BY-4.0",
    anchor_hand: DominantHand = "right",
) -> PoseSequence:
    """Load an offline SMPLer-X + WiLoR + MediaPipe Face JSON export into a PoseSequence.

    Expected JSON structure:
    {
      "fps": 30,
      "frames": [
        {
          "t_ms": 0,
          "joints": {"nose": [x,y,z], "rightShoulder": [...], ...},
          "right_hand": [[x,y,z], ... 21 pts ...],
          "left_hand": [[x,y,z], ... 21 pts ...],
          "blendshapes": {"browInnerUp": 0.4, ...}
        }
      ]
    }
    """
    raw = json.loads(export_json_path.read_text(encoding="utf-8"))
    fps = int(raw.get("fps", 30))
    frames: list[PoseFrame] = []

    for item in raw.get("frames", []):
        joints = {
            k: (float(v[0]), float(v[1]), float(v[2]))
            for k, v in item.get("joints", {}).items()
            if isinstance(v, list) and len(v) == 3
        }
        r_hand = (
            [(float(p[0]), float(p[1]), float(p[2])) for p in item["right_hand"]]
            if item.get("right_hand")
            else None
        )
        l_hand = (
            [(float(p[0]), float(p[1]), float(p[2])) for p in item["left_hand"]]
            if item.get("left_hand")
            else None
        )
        blendshapes = {
            str(k): float(v)
            for k, v in item.get("blendshapes", {}).items()
        }
        frames.append(
            PoseFrame(
                t_ms=int(item["t_ms"]),
                pose_joints=joints,
                right_hand=r_hand,
                left_hand=l_hand,
                blendshapes=blendshapes,
            )
        )

    return PoseSequence(
        sign_id=sign_id.strip().upper().replace("-", "_").replace(" ", "_"),
        language=language,
        fps=fps,
        source="mocap_smplerx_wilor",
        license=license_id,
        frames=frames,
        anchor_hand=anchor_hand,
    )


def extract_video_with_mediapipe(
    video_path: Path,
    *,
    model_asset_path: Path,
    sign_id: str,
    language: SignLanguageCode = "ASL",
    license_id: str = "CC-BY-4.0",
    anchor_hand: DominantHand = "right",
) -> PoseSequence:
    """Extract 3D holistic landmarks & 52 ARKit blendshapes from a video via MediaPipe Tasks.

    Requires optional dependencies: `uv sync --extra mediapipe` (`mediapipe`, `opencv-python`).
    """
    try:
        import cv2  # type: ignore[import-not-found]
        import mediapipe as mp  # type: ignore[import-not-found]
        from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
        from mediapipe.tasks.python import vision  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe fast-mode extraction requires optional dependencies. "
            "Install with: uv sync --extra mediapipe"
        ) from exc

    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not model_asset_path.is_file():
        raise FileNotFoundError(
            f"MediaPipe HolisticLandmarker task bundle not found: {model_asset_path}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    fps = max(15, min(60, round(cap.get(cv2.CAP_PROP_FPS) or 30.0)))
    options = vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_asset_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
    )

    frames: list[PoseFrame] = []
    frame_idx = 0
    try:
        with vision.HolisticLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t_ms = round((frame_idx / fps) * 1000)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, t_ms)
                frames.append(_mediapipe_result_to_pose_frame(result, t_ms))
                frame_idx += 1
    finally:
        cap.release()

    detected_anchor = _infer_anchor_hand(frames, default=anchor_hand)
    return PoseSequence(
        sign_id=sign_id.strip().upper().replace("-", "_").replace(" ", "_"),
        language=language,
        fps=fps,
        source="mocap_mediapipe",
        license=license_id,
        frames=frames,
        anchor_hand=detected_anchor,
    )


def _infer_anchor_hand(frames: list[PoseFrame], *, default: DominantHand = "right") -> DominantHand:
    r_count = sum(1 for f in frames if f.right_hand is not None)
    l_count = sum(1 for f in frames if f.left_hand is not None)
    if r_count > 0 and l_count > 0 and min(r_count, l_count) >= 0.4 * max(r_count, l_count):
        return "both"
    if l_count > r_count:
        return "left"
    if r_count > 0:
        return "right"
    return default


class ReusableHolisticExtractor:
    """Keeps one MediaPipe HolisticLandmarker alive across many videos to avoid cold-start overhead."""

    def __init__(self, model_asset_path: Path, *, max_width: int = 640) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
            import mediapipe as mp  # type: ignore[import-not-found]
            from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
            from mediapipe.tasks.python import vision  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe extraction requires optional dependencies: mediapipe and opencv-python-headless."
            ) from exc

        if not model_asset_path.is_file():
            raise FileNotFoundError(f"MediaPipe HolisticLandmarker model not found: {model_asset_path}")

        self._cv2 = cv2
        self._mp = mp
        self._max_width = max_width
        self._timestamp_offset_ms = 0
        options = vision.HolisticLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_asset_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.HolisticLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def extract(
        self,
        video_path: Path,
        *,
        sign_id: str,
        language: SignLanguageCode = "ASL",
        license_id: str = "CC-BY-4.0",
        max_frames: int = 150,
    ) -> PoseSequence:
        cap = self._cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {video_path}")

        fps = max(15, min(60, round(cap.get(self._cv2.CAP_PROP_FPS) or 30.0)))
        frames: list[PoseFrame] = []
        frame_idx = 0
        # Advance monotonic clock by >= 60s between unrelated videos so MediaPipe's temporal tracker resets
        base_ts = self._timestamp_offset_ms
        last_ts = base_ts
        try:
            while frame_idx < max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                h, w = bgr.shape[:2]
                if self._max_width > 0 and w > self._max_width:
                    scale = self._max_width / float(w)
                    bgr = self._cv2.resize(bgr, (self._max_width, max(2, round(h * scale))))
                rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
                rel_ms = round((frame_idx / fps) * 1000)
                abs_ms = base_ts + rel_ms
                if abs_ms <= last_ts and frame_idx > 0:
                    abs_ms = last_ts + 1
                last_ts = abs_ms
                mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                result = self._landmarker.detect_for_video(mp_image, abs_ms)
                frames.append(_mediapipe_result_to_pose_frame(result, rel_ms))
                frame_idx += 1
        finally:
            cap.release()
            self._timestamp_offset_ms = last_ts + 60_000

        if not frames:
            raise ValueError(f"No readable frames in video: {video_path}")

        return PoseSequence(
            sign_id=sign_id.strip().upper().replace("-", "_").replace(" ", "_"),
            language=language,
            fps=fps,
            source="mocap_mediapipe",
            license=license_id,
            frames=frames,
            anchor_hand=_infer_anchor_hand(frames),
        )


def _mediapipe_result_to_pose_frame(result: Any, t_ms: int) -> PoseFrame:
    """Convert a MediaPipe HolisticLandmarkerResult into a unified Y-up PoseFrame."""
    joints: dict[str, tuple[float, float, float]] = {}
    pose_world = getattr(result, "pose_world_landmarks", None)
    if pose_world and len(pose_world) > MP_RIGHT_WRIST:
        mapping = {
            "nose": MP_NOSE,
            "leftEar": MP_LEFT_EAR,
            "rightEar": MP_RIGHT_EAR,
            "leftShoulder": MP_LEFT_SHOULDER,
            "rightShoulder": MP_RIGHT_SHOULDER,
            "leftElbow": MP_LEFT_ELBOW,
            "rightElbow": MP_RIGHT_ELBOW,
            "leftWrist": MP_LEFT_WRIST,
            "rightWrist": MP_RIGHT_WRIST,
        }
        for name, idx in mapping.items():
            lm = pose_world[idx]
            joints[name] = convert_mediapipe_world_point(lm.x, lm.y, lm.z)

    right_hand = None
    r_lms = getattr(result, "right_hand_world_landmarks", None)
    if r_lms and len(r_lms) >= 21:
        right_hand = [convert_mediapipe_world_point(lm.x, lm.y, lm.z) for lm in r_lms[:21]]

    left_hand = None
    l_lms = getattr(result, "left_hand_world_landmarks", None)
    if l_lms and len(l_lms) >= 21:
        left_hand = [convert_mediapipe_world_point(lm.x, lm.y, lm.z) for lm in l_lms[:21]]

    blendshapes: dict[str, float] = {}
    face_bs = getattr(result, "face_blendshapes", None)
    if face_bs:
        for cat in face_bs:
            if getattr(cat, "category_name", None):
                blendshapes[str(cat.category_name)] = float(cat.score)

    return PoseFrame(
        t_ms=t_ms,
        pose_joints=joints,
        right_hand=right_hand,
        left_hand=left_hand,
        blendshapes=blendshapes,
    )


def export_clip_from_sequence(
    sequence: PoseSequence,
    output_path: Path,
    *,
    strict_qc: bool = True,
) -> SignClip:
    """Retarget a PoseSequence to VRM 1.0, validate QC, and write .signclip.json."""
    clip = retarget_pose_sequence_to_vrm(sequence)
    qc = validate_sign_clip(clip)
    if strict_qc and not qc.passed:
        errors = "; ".join(f"{i.code}: {i.message}" for i in qc.issues if i.severity == "error")
        raise ValueError(f"Clip '{clip.sign_id}' failed biomechanical QC: {errors}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(clip.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return clip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract 3D sign landmarks and retarget into a validated VRM 1.0 .signclip.json."
    )
    parser.add_argument("--mode", choices=["mediapipe", "smplerx-wilor"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="Input video or SMPLer-X/WiLoR JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output .signclip.json path")
    parser.add_argument("--sign-id", required=True, help="Canonical sign_id (e.g. HELLO)")
    parser.add_argument("--language", default="ASL", choices=["ASL", "LSF", "BSL", "DGS", "ISL"])
    parser.add_argument("--license", default="CC-BY-4.0")
    parser.add_argument("--anchor-hand", default="right", choices=["right", "left", "both"])
    parser.add_argument(
        "--mediapipe-model",
        type=Path,
        default=None,
        help="Path to holistic_landmarker.task bundle (required for --mode mediapipe)",
    )
    args = parser.parse_args(argv)

    if args.mode == "mediapipe":
        if args.mediapipe_model is None:
            parser.error("--mediapipe-model is required when --mode mediapipe")
        seq = extract_video_with_mediapipe(
            args.input,
            model_asset_path=args.mediapipe_model,
            sign_id=args.sign_id,
            language=args.language,
            license_id=args.license,
            anchor_hand=args.anchor_hand,
        )
    else:
        seq = load_smplerx_wilor_export(
            args.input,
            sign_id=args.sign_id,
            language=args.language,
            license_id=args.license,
            anchor_hand=args.anchor_hand,
        )

    clip = export_clip_from_sequence(seq, args.output)
    print(f"Exported validated SignClip '{clip.sign_id}' ({clip.duration_ms}ms) -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
