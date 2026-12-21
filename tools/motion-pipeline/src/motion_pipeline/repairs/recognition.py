"""Rendering clips on the avatar and scoring them with the sign recognizers, for the revert rule."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .engine import EXTENSION_DIR

CAPTURE_BATCH_NOTE = (
    "Videos are rendered in batches; a sign's neighbours in a batch can change its video slightly, "
    "so both versions of a sign are rendered from sign lists of the same order."
)


def render(pack_dir: Path, signs: list[str], out_dir: Path, log: Path) -> Path:
    """One webcam-view video per sign (`<SIGN>.mp4`), skipping a folder that already has them all."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / f"{s}.mp4").is_file() for s in signs):
        return out_dir
    signs_file = out_dir / "signs.txt"
    signs_file.write_text("\n".join(signs) + "\n", encoding="utf-8")
    # Node directly rather than `npm run capture`: npm is a .cmd shim on Windows.
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is required to render videos")
    script = EXTENSION_DIR / "scripts" / "capture-avatar.mjs"
    cmd = [node, str(script), "--pack", str(pack_dir), "--signs-file", str(signs_file)]
    cmd += ["--view", "webcam", "--out", str(out_dir)]
    with log.open("w", encoding="utf-8") as out:
        done = subprocess.run(
            cmd, cwd=EXTENSION_DIR, stdout=out, stderr=subprocess.STDOUT, check=False
        )
    if done.returncode != 0:
        raise RuntimeError(f"capture failed, see {log}")
    return out_dir


def evaluate(
    video_dir: Path, model: Path, labels: Path, holistic: Path, out_json: Path, log: Path
) -> dict[str, dict[str, Any]]:
    """Per-sign records of `motion_pipeline.recognition.evaluate_videos` (signs it knows only)."""
    if not out_json.is_file():
        cmd = [sys.executable, "-m", "motion_pipeline.recognition.evaluate_videos"]
        cmd += ["--model-path", str(model), "--labels-path", str(labels)]
        cmd += ["--holistic-model", str(holistic), "--video-dir", str(video_dir)]
        cmd += ["--output-json", str(out_json)]
        with log.open("w", encoding="utf-8") as out:
            done = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"evaluate_videos failed, see {log}")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    return {Path(r["video"]).stem: r for r in data["video_eval"]["records"]}
