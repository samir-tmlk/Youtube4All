"""Reads video paths on stdin, writes the 3D hands WiLoR sees in each video next to it, answers one line per video."""

import functools
import inspect
import os
import sys

answers = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)  # Libraries print to the log, only answers go back.
inspect.getargspec = getattr(
    inspect, "getargspec", inspect.getfullargspec
)  # An old dependency still asks for it.
import cv2
import numpy as np
import torch

torch.load = functools.partial(
    torch.load, weights_only=False
)  # The checksums of these files were verified.
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
    WiLorHandPose3dEstimationPipeline,
)

GROUP = int(os.environ.get("BATCH", "16"))


def predict_group(model, frames):
    """The library's own predict() for many frames, with each network run once for the whole group.

    predict() runs twice: first to collect the hand crops of every frame, then with the finished answers."""
    detector, network = model.hand_detector, model.wilor_model
    found = detector(frames, conf=0.3, verbose=False)
    crops = []

    class Collected(Exception):
        pass

    def collect(patches):
        crops.append(patches)
        raise Collected

    try:
        model.wilor_model = collect
        counts = []
        for frame, boxes in zip(frames, found):
            model.hand_detector = lambda image, boxes=boxes, **_: [boxes]
            before = len(crops)
            try:
                model.predict(frame)
            except Collected:
                pass
            counts.append(len(crops[-1]) if len(crops) > before else 0)
        if not crops:
            return [[] for _ in frames]
        with torch.no_grad():
            parts = [network(part) for part in torch.cat(crops).split(2 * GROUP)]
        whole = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        out, start = [], 0
        for frame, boxes, count in zip(frames, found, counts):
            model.hand_detector = lambda image, boxes=boxes, **_: [boxes]
            mine = {k: v[start : start + count] for k, v in whole.items()}
            model.wilor_model = lambda patches, mine=mine: mine
            out.append(model.predict(frame) if count else [])
            start += count
        return out
    finally:
        model.hand_detector, model.wilor_model = detector, network


def read_groups(path):
    video, group = cv2.VideoCapture(path), []
    while True:
        ok, image = video.read()
        if ok:
            group.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if group and (not ok or len(group) == GROUP):
            yield group
            group = []
        if not ok:
            break
    video.release()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WiLorHandPose3dEstimationPipeline(
        device=torch.device(device), dtype=torch.float32, verbose=False
    )
    print("ready", file=answers, flush=True)
    for line in sys.stdin:
        path = line.strip()
        try:
            i = 0
            rows = {k: [] for k in ("frame", "right", "box", "k3", "k2", "orient", "pose", "cam")}
            for group in read_groups(path):
                for hands in predict_group(model, group):
                    for hand in hands:
                        seen = hand["wilor_preds"]
                        values = (
                            i,
                            hand["is_right"],
                            hand["hand_bbox"],
                            seen["pred_keypoints_3d"][0],
                            seen["pred_keypoints_2d"][0],
                            seen["global_orient"][0],
                            seen["hand_pose"][0],
                            seen["pred_cam_t_full"][0],
                        )
                        for key, value in zip(rows, values):
                            rows[key].append(value)
                    i += 1
            np.savez(
                path + ".hands.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}
            )
            print("ok", file=answers, flush=True)
        except Exception as error:
            print(f"{type(error).__name__}: {error}".replace("\n", " "), file=answers, flush=True)


main()
