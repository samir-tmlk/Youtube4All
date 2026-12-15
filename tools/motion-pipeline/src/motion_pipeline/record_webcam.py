"""Interactive macOS/Linux webcam sign recorder CLI (`youtube4all-record`).

Lets open-source contributors record their own CC0/CC-BY sign video and optionally
retarget it straight into a validated VRM 1.0 `.signclip.json` via MediaPipe HolisticLandmarker.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .extract_pose import export_clip_from_sequence, extract_video_with_mediapipe


def sanitize_sign_id(raw: str) -> str:
    cleaned = raw.strip().upper().replace("-", "_").replace(" ", "_")
    if not cleaned:
        raise ValueError("sign_id must not be empty")
    return cleaned


def record_webcam_video(
    output_video_path: Path,
    *,
    duration_seconds: float = 2.0,
    countdown_seconds: int = 3,
    fps: int = 30,
    camera_index: int = 0,
) -> Path:
    """Capture a short webcam clip to disk using OpenCV (`uv sync --extra mediapipe`)."""
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Webcam recording requires opencv-python. Install with: uv sync --extra mediapipe"
        ) from exc

    if duration_seconds <= 0.2 or duration_seconds > 10.0:
        raise ValueError("duration_seconds must be between 0.2 and 10.0")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam index {camera_index}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        for sec in range(countdown_seconds, 0, -1):
            print(f"Recording starts in {sec}...")
            time.sleep(1.0)

        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, float(fps), (width, height))
        try:
            deadline = time.monotonic() + duration_seconds
            frame_count = 0
            print(f"Recording ({duration_seconds:.1f}s)...")
            while time.monotonic() < deadline:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
                frame_count += 1
        finally:
            writer.release()

        if frame_count == 0:
            raise RuntimeError("No frames captured from webcam")
        print(f"Saved {frame_count} frames -> {output_video_path}")
        return output_video_path
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Record an original sign via webcam and optionally export a VRM 1.0 .signclip.json."
    )
    parser.add_argument("--sign-id", required=True, help="Canonical sign_id (e.g. THANK_YOU)")
    parser.add_argument("--video-out", type=Path, required=True, help="Temporary/raw .mp4 output path")
    parser.add_argument("--clip-out", type=Path, default=None, help="Optional .signclip.json output path")
    parser.add_argument("--mediapipe-model", type=Path, default=None, help="Path to holistic_landmarker.task")
    parser.add_argument("--duration-s", type=float, default=2.0)
    parser.add_argument("--countdown-s", type=int, default=3)
    parser.add_argument("--language", default="ASL", choices=["ASL", "LSF", "BSL", "DGS", "ISL"])
    parser.add_argument("--license", default="CC0-1.0")
    parser.add_argument("--anchor-hand", default="right", choices=["right", "left", "both"])
    args = parser.parse_args(argv)

    sign_id = sanitize_sign_id(args.sign_id)
    record_webcam_video(
        args.video_out,
        duration_seconds=args.duration_s,
        countdown_seconds=args.countdown_s,
    )

    if args.clip_out is not None:
        if args.mediapipe_model is None:
            parser.error("--mediapipe-model is required when --clip-out is specified")
        seq = extract_video_with_mediapipe(
            args.video_out,
            model_asset_path=args.mediapipe_model,
            sign_id=sign_id,
            language=args.language,
            license_id=args.license,
            anchor_hand=args.anchor_hand,
        )
        clip = export_clip_from_sequence(seq, args.clip_out)
        print(f"Exported validated SignClip '{clip.sign_id}' -> {args.clip_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
