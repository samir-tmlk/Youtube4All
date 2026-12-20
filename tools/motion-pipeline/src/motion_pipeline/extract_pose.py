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
import contextlib
import importlib.util
import json
import os
import sys
import types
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


def _interpolate_video_hands(
    frames: list[PoseFrame],
    *,
    max_gap: int = 4,
) -> None:
    """In-place 1..max_gap frame linear interpolation for short hand-tracking dropouts (X-15)."""
    n = len(frames)
    for attr in ("right_hand", "left_hand"):
        i = 0
        while i < n:
            if getattr(frames[i], attr) is not None:
                i += 1
                continue
            start = i
            while i < n and getattr(frames[i], attr) is None:
                i += 1
            end = i
            gap_len = end - start
            if 0 < start and end < n and gap_len <= max_gap:
                h0 = getattr(frames[start - 1], attr)
                h1 = getattr(frames[end], attr)
                if h0 is not None and h1 is not None and len(h0) >= 21 and len(h1) >= 21:
                    for k in range(gap_len):
                        alpha = (k + 1) / (gap_len + 1)
                        interp = [
                            (
                                h0[j][0] + (h1[j][0] - h0[j][0]) * alpha,
                                h0[j][1] + (h1[j][1] - h0[j][1]) * alpha,
                                h0[j][2] + (h1[j][2] - h0[j][2]) * alpha,
                            )
                            for j in range(21)
                        ]
                        setattr(frames[start + k], attr, interp)


def _clean_captured_frames(frames: list[PoseFrame]) -> tuple[list[PoseFrame], DominantHand]:
    """Trim dead lead-in/out frames, interpolate short hand dropouts, and drop untracked idle arms."""
    # Trim dead leading/trailing frames where neither hand is tracked (+-2 context frames)
    hand_pos = [
        idx
        for idx, fr in enumerate(frames)
        if fr.right_hand is not None or fr.left_hand is not None
    ]
    if len(hand_pos) >= 4:
        lo = max(0, hand_pos[0] - 2)
        hi = min(len(frames) - 1, hand_pos[-1] + 2)
        frames = frames[lo : hi + 1]
        t0 = frames[0].t_ms
        for fr in frames:
            fr.t_ms = max(0, fr.t_ms - t0)

    _interpolate_video_hands(frames, max_gap=4)

    r_count = sum(1 for f in frames if f.right_hand is not None)
    l_count = sum(1 for f in frames if f.left_hand is not None)
    anchor_hand = _infer_anchor_hand(frames)

    # X-14: When one hand is strictly never tracked (resting on desk / holding phone) while the
    # active signing hand is tracked, drop the idle arm's elbow/wrist so it stays relaxed at rest.
    if anchor_hand == "right" and l_count == 0 and r_count >= 3:
        for fr in frames:
            fr.pose_joints.pop("leftElbow", None)
            fr.pose_joints.pop("leftWrist", None)
    elif anchor_hand == "left" and r_count == 0 and l_count >= 3:
        for fr in frames:
            fr.pose_joints.pop("rightElbow", None)
            fr.pose_joints.pop("rightWrist", None)

    return frames, anchor_hand


def _ensure_chumpy_compat_for_mano() -> None:
    """Register a minimal NumPy-backed chumpy shim for loading MANO_RIGHT.pkl on Python 3.12+/NumPy 2.x."""
    if "chumpy" in sys.modules or importlib.util.find_spec("chumpy") is not None:
        return
    import numpy as np  # type: ignore[import-not-found]

    class _Ch:
        def __setstate__(self, state: dict[str, Any]) -> None:
            self.__dict__.update(state)

        @property
        def r(self) -> Any:
            return np.asarray(self.__dict__["x"])

        def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
            return np.asarray(self.r, dtype=dtype)

        def __getitem__(self, item: Any) -> Any:
            return self.r[item]

        def __len__(self) -> int:
            return len(self.r)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.r, name)

    class _Select:
        def __setstate__(self, state: dict[str, Any]) -> None:
            self.__dict__.update(state)

        @property
        def r(self) -> Any:
            src = self.__dict__["a"]
            base = src.r if hasattr(src, "r") else src
            return np.asarray(base).ravel()[self.__dict__["idxs"]].reshape(
                self.__dict__["preferred_shape"]
            )

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self.__dict__["preferred_shape"])

        def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
            return np.asarray(self.r, dtype=dtype)

        def __getitem__(self, item: Any) -> Any:
            return self.r[item]

        def __len__(self) -> int:
            return len(self.r)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.r, name)

    chumpy_mod = types.ModuleType("chumpy")
    ch_mod = types.ModuleType("chumpy.ch")
    reordering_mod = types.ModuleType("chumpy.reordering")
    ch_mod.Ch = _Ch  # type: ignore[attr-defined]
    reordering_mod.Select = _Select  # type: ignore[attr-defined]
    sys.modules["chumpy"] = chumpy_mod
    sys.modules["chumpy.ch"] = ch_mod
    sys.modules["chumpy.reordering"] = reordering_mod


class ReusableHolisticExtractor:
    """Keeps one MediaPipe HolisticLandmarker (+ optional GPU WiLoR hand estimator) alive across videos."""

    def __init__(
        self,
        model_asset_path: Path,
        *,
        max_width: int = 640,
        hand_backend: str = "mediapipe",
        output_face_blendshapes: bool = True,
    ) -> None:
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
        if hand_backend not in ("mediapipe", "wilor"):
            raise ValueError(f"Unsupported hand_backend '{hand_backend}' (expected 'mediapipe' or 'wilor')")

        self._cv2 = cv2
        self._mp = mp
        self._vision = vision
        self._mp_python = mp_python
        self._model_asset_path = model_asset_path
        self._max_width = max_width
        self._hand_backend = hand_backend
        self._output_face_blendshapes = output_face_blendshapes
        self._wilor_pipe: Any = None
        self._max_cached_shapes = 4
        self._landmarkers: dict[tuple[int, int], Any] = {}
        self._timestamp_offsets: dict[tuple[int, int], int] = {}

        if hand_backend == "wilor":
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            _ensure_chumpy_compat_for_mano()
            try:
                import torch  # type: ignore[import-not-found]
                from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (  # type: ignore[import-not-found]
                    WiLorHandPose3dEstimationPipeline,
                )
            except ImportError as exc:
                self.close()
                raise RuntimeError(
                    "WiLoR GPU hand backend requires `torch` (ROCm or CUDA) and `wilor-mini`. "
                    "Install via: pip install git+https://github.com/warmshao/WiLoR-mini"
                ) from exc

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            # Native Windows ROCm wheels (e.g. gfx1101) may omit MIOpen find-db files and stall
            # on Conv2D solver compilation; PyTorch's native HIP GEMM conv avoids the stall.
            if (
                device.type == "cuda"
                and sys.platform == "win32"
                and getattr(torch.version, "hip", None)
            ):
                torch.backends.cudnn.enabled = False
            self._wilor_pipe = WiLorHandPose3dEstimationPipeline(
                device=device,
                dtype=dtype,
                verbose=False,
            )

    def _override_hands_with_wilor(self, bgr: Any, pose_frame: PoseFrame) -> None:
        """Refine 21-point 3D hand landmarks using GPU WiLoR-mini MANO predictions when available."""
        if self._wilor_pipe is None:
            return
        try:
            outputs = self._wilor_pipe.predict(bgr)
        except (RuntimeError, ValueError):
            return

        for out in outputs or ():
            preds = out.get("wilor_preds") or {}
            kp3d = preds.get("pred_keypoints_3d")
            if kp3d is None:
                continue
            pts = kp3d[0] if getattr(kp3d, "ndim", 0) == 3 else kp3d
            if len(pts) < 21:
                continue
            converted = [
                convert_mediapipe_world_point(float(p[0]), float(p[1]), float(p[2]))
                for p in pts[:21]
            ]
            is_right = float(out.get("is_right", 1.0)) >= 0.5
            if is_right:
                pose_frame.right_hand = converted
            else:
                pose_frame.left_hand = converted

    def _create_landmarker(self) -> Any:
        options = self._vision.HolisticLandmarkerOptions(
            base_options=self._mp_python.BaseOptions(model_asset_path=str(self._model_asset_path)),
            running_mode=self._vision.RunningMode.VIDEO,
            output_face_blendshapes=self._output_face_blendshapes,
        )
        return self._vision.HolisticLandmarker.create_from_options(options)

    def _get_landmarker_for_shape(self, shape: tuple[int, int]) -> Any:
        """Return a cached MediaPipe VIDEO landmarker for `(h, w)` without rebuilding on aspect switches."""
        lm = self._landmarkers.get(shape)
        if lm is not None:
            return lm
        if len(self._landmarkers) >= self._max_cached_shapes:
            oldest_shape = next(iter(self._landmarkers))
            self._evict_shape_landmarker(oldest_shape)
        lm = self._create_landmarker()
        self._landmarkers[shape] = lm
        self._timestamp_offsets[shape] = 0
        return lm

    def _evict_shape_landmarker(self, shape: tuple[int, int]) -> None:
        lm = self._landmarkers.pop(shape, None)
        self._timestamp_offsets.pop(shape, None)
        if lm is not None:
            with contextlib.suppress(Exception):
                lm.close()

    def close(self) -> None:
        for lm in list(self._landmarkers.values()):
            with contextlib.suppress(Exception):
                lm.close()
        self._landmarkers.clear()
        self._timestamp_offsets.clear()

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
        frame_stride: int = 1,
    ) -> PoseSequence:
        cap = self._cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {video_path}")

        stride = max(1, int(frame_stride))
        fps = max(15, min(60, round(cap.get(self._cv2.CAP_PROP_FPS) or 30.0)))
        frames: list[PoseFrame] = []
        frame_idx = 0
        active_shape: tuple[int, int] | None = None
        base_ts = 0
        last_ts = 0
        try:
            while frame_idx < max_frames:
                if stride > 1 and (frame_idx % stride) != 0:
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue
                ok, bgr = cap.read()
                if not ok:
                    break
                h, w = bgr.shape[:2]
                if self._max_width > 0 and w > self._max_width:
                    scale = self._max_width / float(w)
                    bgr = self._cv2.resize(bgr, (self._max_width, max(2, round(h * scale))))
                cur_shape = (int(bgr.shape[0]), int(bgr.shape[1]))
                if cur_shape != active_shape:
                    if active_shape is not None:
                        self._timestamp_offsets[active_shape] = last_ts + 60_000
                    landmarker = self._get_landmarker_for_shape(cur_shape)
                    active_shape = cur_shape
                    base_ts = self._timestamp_offsets.get(cur_shape, 0)
                    last_ts = base_ts
                else:
                    landmarker = self._landmarkers[cur_shape]
                rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
                rel_ms = round((frame_idx / fps) * 1000)
                abs_ms = base_ts + rel_ms
                if abs_ms <= last_ts and (frame_idx > 0 or base_ts > 0):
                    abs_ms = last_ts + 1
                last_ts = abs_ms
                mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                try:
                    result = landmarker.detect_for_video(mp_image, abs_ms)
                except Exception:
                    self._evict_shape_landmarker(cur_shape)
                    active_shape = None
                    raise
                pose_frame = _mediapipe_result_to_pose_frame(result, rel_ms)
                if self._wilor_pipe is not None:
                    self._override_hands_with_wilor(bgr, pose_frame)
                frames.append(pose_frame)
                frame_idx += 1
        finally:
            cap.release()
            if active_shape is not None and active_shape in self._timestamp_offsets:
                # Advance monotonic clock by >= 60s between unrelated videos so MediaPipe's tracker resets
                self._timestamp_offsets[active_shape] = last_ts + 60_000

        if not frames:
            raise ValueError(f"No readable frames in video: {video_path}")

        cleaned_frames, anchor_hand = _clean_captured_frames(frames)
        return PoseSequence(
            sign_id=sign_id.strip().upper().replace("-", "_").replace(" ", "_"),
            language=language,
            fps=fps,
            source="mocap_mediapipe",
            license=license_id,
            frames=cleaned_frames,
            anchor_hand=anchor_hand,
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
