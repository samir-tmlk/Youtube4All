"""Run SAM 3D Body on every frame of chosen ASL Citizen videos and keep only the 3D pose numbers."""

import contextlib
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
KEEP = (
    "pred_joint_coords",
    "pred_global_rots",
    "pred_keypoints_3d",
    "pred_keypoints_2d",
    "pred_cam_t",
    "focal_length",
    "global_rot",
    "body_pose_params",
    "hand_pose_params",
    "scale_params",
    "shape_params",
    "expr_params",
    "mhr_model_params",
    "lhand_bbox",
    "rhand_bbox",
)


# Signers whose recordings already looked right on the avatar go first, then those who recorded the most signs.
TRUSTED = ("P40", "P37", "P33", "P16")
SAVE = os.environ.get("SAVE")  # A folder that outlives the machine, such as Google Drive.
PART_VIDEOS = int(os.environ.get("PART_VIDEOS", "25" if SAVE else "200"))


def all_takes(archive, first, pack, per_sign, only_pack=False):
    """Every recording of every sign, ordered so that each sign is covered once before any gets a second take."""
    rows = []
    for split in ("train", "val", "test"):
        text = archive.read(f"ASL_Citizen/splits/{split}.csv").decode("utf-8-sig")
        rows += csv.DictReader(io.StringIO(text))
    signs_of = defaultdict(set)
    by_sign = defaultdict(list)
    for row in rows:
        signs_of[row["Participant ID"]].add(row["Gloss"])
        by_sign[row["Gloss"]].append((row["Participant ID"], row["Video file"]))
    ranked = sorted(
        signs_of,
        key=lambda p: (
            p not in TRUSTED,
            TRUSTED.index(p) if p in TRUSTED else 0,
            -len(signs_of[p]),
            p,
        ),
    )
    rank = {p: i for i, p in enumerate(ranked)}
    ours = set(pack)
    in_pack = {g: re.sub(r"\d+$", "", g.upper()) in ours for g in by_sign}
    rounds = []
    for gloss, videos in by_sign.items():
        if only_pack and not in_pack[gloss]:
            continue
        seen = Counter()
        entries = []
        for person, video in videos:
            seen[person] += 1
            entries.append((seen[person], rank[person], person, video))
        safe = re.sub(r"[^A-Za-z0-9_-]", "-", gloss)
        for turn, (again, _, person, video) in enumerate(sorted(entries)[:per_sign]):
            name = f"{safe}~{safe}~{person}" + (f"~{again}" if again > 1 else "")
            rounds.append((turn, not in_pack[gloss], gloss, name, video))
    takes = dict(first)
    used = set(first.values())
    for *_, name, video in sorted(rounds):
        if video not in used:
            takes[name] = video
    return takes


def load(folder):
    """Load the model in the number format the card runs fast, falling back to full precision."""
    import torch
    import sam_3d_body.build_models as bm
    from sam_3d_body import SAM3DBodyEstimator

    hub_load = torch.hub.load
    backbone = str(
        Path(folder).parent / "dinov3"
    )  # Same pinned copy for every process, no download here.
    torch.hub.load = lambda repo, *args, **kwargs: hub_load(
        backbone, *args, **{**kwargs, "source": "local"}
    )
    read_config = bm.get_config
    native = torch.cuda.get_device_capability()[0] >= 8  # A T4 (7.5) has no bfloat16 hardware.

    def attempt(kind):
        def config(path):
            cfg = read_config(path)
            cfg.defrost()
            if kind == "float32":
                cfg.TRAIN.USE_FP16 = False
            elif kind == "float16":
                cfg.TRAIN.FP16_TYPE = "float16"
            cfg.freeze()
            return cfg

        bm.get_config = config
        model, cfg = bm.load_sam_3d_body(
            f"{folder}/model.ckpt", "cuda", f"{folder}/assets/mhr_model.pt"
        )
        return SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)

    return attempt, (["as released", "float32"] if native else ["float16", "float32"])


PER_PERSON = (
    "img",
    "img_size",
    "ori_img_size",
    "bbox_center",
    "bbox_scale",
    "bbox",
    "affine_trans",
    "mask",
    "mask_score",
    "person_valid",
)


class Frames:
    """Several video frames that pass for one photo: the model then treats frame i as person i of that photo."""

    def __init__(self, frames):
        self.frames, self.shape = frames, frames[0].shape

    def __getitem__(self, key):  # The model only flips the photo left to right.
        return Frames([np.ascontiguousarray(f[key]) for f in self.frames])


def allow_groups():
    """Crop person i out of frame i. Everything after the crop already works on groups."""
    import sam_3d_body.models.meta_arch.sam3d_body as network
    import sam_3d_body.sam_3d_body_estimator as wrapper
    from sam_3d_body.data.utils.prepare_batch import prepare_batch

    pool = ThreadPoolExecutor(4)

    def prepare(img, transform, boxes, masks=None, masks_score=None, cam_int=None):
        if not isinstance(img, Frames):
            return prepare_batch(img, transform, boxes, masks, masks_score, cam_int)
        import torch

        one = lambda i: prepare_batch(img.frames[i], transform, boxes[i : i + 1], cam_int=cam_int)
        singles = list(pool.map(one, range(len(boxes))))
        out = {}
        for key, value in singles[0].items():
            if key in ("cam_int", "img_ori"):  # One camera for the whole video.
                out[key] = value
            elif key in PER_PERSON:  # 1 x person x ...
                out[key] = torch.cat([s[key] for s in singles], dim=1)
            elif torch.is_tensor(value):
                out[key] = torch.cat([s[key] for s in singles], dim=0)
            else:
                out[key] = [x for s in singles for x in s[key]]
        return out

    network.prepare_batch = wrapper.prepare_batch = prepare


def predict(estimator, frames):
    """The pose in every frame of a group."""
    h, w = frames[0].shape[:2]
    photo = Frames(frames) if len(frames) > 1 else frames[0]
    boxes = np.array([[0, 0, w, h]] * len(frames), dtype=np.float32)
    with contextlib.redirect_stdout(io.StringIO()):  # The library prints several lines per call.
        people = estimator.process_one_image(photo, bboxes=boxes)
    return [{k: np.asarray(p[k], dtype=np.float32) for k in KEEP} for p in people]


def predict_video(estimator, frames, size):
    """All frames in groups of one fixed size (a new size would make the model compile itself again)."""
    rows = []
    for i in range(0, len(frames), size):
        group = frames[i : i + size]
        rows += predict(estimator, group + [group[-1]] * (size - len(group)))[: len(group)]
    return rows


def choose_group(estimator, frames, size):
    """Use groups only if they give the same poses as single frames and fit on the card."""
    import torch

    picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, 4)]
    single = [predict(estimator, [f])[0] for f in picks]
    while size > 1:
        try:
            grouped = predict_video(estimator, (picks * size)[:size], size)[: len(picks)]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            size //= 2
            continue
        except Exception as error:
            print(
                f"Groups do not work here ({type(error).__name__}: {error}): reading single frames instead",
                flush=True,
            )
            break
        gap = [
            np.linalg.norm(a["pred_keypoints_3d"] - b["pred_keypoints_3d"], axis=1).mean() * 1000
            for a, b in zip(single, grouped)
        ]
        print(
            f"Groups of {size} frames: {np.median(gap):.1f} mm from single frames (worst {max(gap):.1f} mm)",
            flush=True,
        )
        if np.median(gap) < 10 and all(finite(g) for g in grouped):
            return size
        print("That is too different: reading single frames instead", flush=True)
        break
    return 1


def finite(result):
    return all(np.isfinite(v).all() for v in result.values())


class Hands:
    """WiLoR in its own process: it needs other library versions than SAM 3D Body."""

    def __init__(self, root):
        self.root, self.process = Path(root), None

    def ask(self, line):
        if line:
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
        answer = self.process.stdout.readline().strip()
        if not answer:
            self.process.wait()
            self.process = None
            raise RuntimeError("the hand model stopped, see the lines above")
        return answer

    def open(self):
        if self.process is None or self.process.poll() is not None:
            env = {**os.environ, "PYTHONPATH": str(self.root / "wilor")}
            self.process = subprocess.Popen(
                [self.root / "env-hands/bin/python", self.root / "wilor_worker.py"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=env,
            )
            self.ask("")
            print("Hand model works", flush=True)

    def start(self, clip):
        self.open()
        self.process.stdin.write(f"{clip}\n")
        self.process.stdin.flush()

    def finish(self, clip):
        answer = self.ask("")
        if answer != "ok":
            raise RuntimeError(f"hand model: {answer}")
        found = Path(f"{clip}.hands.npz")
        with np.load(found) as data:
            out = {f"hands_{k}": data[k] for k in data.files}
        found.unlink()
        return out

    def close(self):
        if self.process:
            self.process.stdin.close()
            self.process.wait()


def read_video(path):
    video = cv2.VideoCapture(str(path))
    fps, frames = video.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, image = video.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    video.release()
    return fps, frames


def folders(root):
    keep = Path(SAVE) if SAVE else root
    return keep / "parts", root / "results-hands", keep / "done-hands"


def pack_parts(root, mine, label, minimum):
    """Move finished results into a zip, so they can be downloaded while the run goes on."""
    parts, results, marks = folders(root)
    new = [results / f"{n}.npz" for n in mine if (results / f"{n}.npz").exists()]
    if len(new) < max(minimum, 1):
        return
    number = 1
    while (marks / f"{label}-part{number:03d}.zip").exists() or (
        parts / f"{label}-part{number:03d}.zip"
    ).exists():
        number += 1
    target = parts / f"{label}-part{number:03d}.zip"
    draft, local = target.with_suffix(".draft"), root / f"{target.stem}.tmp"
    with zipfile.ZipFile(local, "w") as out:
        for path in new:
            out.write(path, path.name)
    shutil.copyfile(local, draft)
    if draft.stat().st_size != local.stat().st_size:
        raise OSError(f"{draft} was not saved completely")
    local.unlink()
    draft.rename(target)
    (marks / target.name).touch()  # Marks survive if the zip is deleted after its download.
    for path in new:
        (marks / path.stem).touch()
        path.unlink()
    print(
        f"Ready to download: {target} ({target.stat().st_size / 1e6:.0f} MB, {len(new)} videos)",
        flush=True,
    )


def open_archive():
    from remotezip import RemoteZip

    return RemoteZip(URL, support_suffix_range=False)


def fetch_video(archive, source, target):
    """Download one video, reconnecting if the site drops a long-lived connection."""
    part = target.with_suffix(".part")
    for wait in (2, 10, 60, None):
        try:
            with archive[0].open("ASL_Citizen/videos/" + source) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst)
            part.rename(target)
            return
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)
            with contextlib.suppress(Exception):
                archive[0] = open_archive()


def main(root, load=load):
    root = Path(root)
    shard, shards = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
    label = f"signs-{shard}of{shards}"
    videos = root / "videos" / label
    parts, results, marks = folders(root)
    for folder in (videos, results, marks, parts):
        folder.mkdir(parents=True, exist_ok=True)
    listed = json.loads((root / "takes.json").read_text())
    archive = [open_archive()]
    takes = listed["test"]
    signs = os.environ.get("SIGNS", "test")
    if signs not in ("test", "ours", "all"):
        sys.exit("SIGNS must be test, ours or all.")
    if signs != "test":
        takes = all_takes(
            archive[0], takes, listed["pack"], int(os.environ.get("TAKES", "1")), signs == "ours"
        )
    limit = int(os.environ.get("LIMIT", "0")) or None
    mine = list(takes)[shard::shards][:limit]
    todo = [n for n in mine if not (results / f"{n}.npz").exists() and not (marks / n).exists()]
    print(f"{len(mine)} videos in this run, {len(todo)} still to do", flush=True)
    failed, estimator, frames_done, done, busy, lost = [], None, 0, 0, 0.0, 0
    size = int(os.environ.get("BATCH", "16"))
    hands = Hands(root)
    if todo:
        print("Loading the models...", flush=True)
        attempt, kinds = load(root / "model")
        allow_groups()

    def get(name):
        clip = videos / f"{name}.mp4"
        fetch_video(archive, takes[name], clip)
        return read_video(clip)

    ahead = ThreadPoolExecutor(1)  # One video is downloaded while the previous one is read.
    waiting = {}
    for i, name in enumerate(todo, 1):
        clip = videos / f"{name}.mp4"
        try:
            for later in todo[i - 1 : i + 2]:
                if later not in waiting:
                    waiting[later] = ahead.submit(get, later)
            fps, frames = waiting.pop(name).result()
            if not frames:
                raise ValueError("no readable frames")
            lost = 0
        except Exception as error:  # One broken video must not end the run, a dead connection must.
            clip.unlink(missing_ok=True)
            failed.append(name)
            lost += 1
            print(f"[{i}/{len(todo)}] {name} SKIPPED: {type(error).__name__}: {error}", flush=True)
            if lost == 10:
                sys.exit(
                    "Ten downloads in a row failed. Run the same command again later: it will resume."
                )
            continue
        try:
            while estimator is None:
                kind = kinds.pop(0)
                estimator = attempt(kind)
                if finite(predict(estimator, [frames[len(frames) // 2]])[0]):
                    print(f"Model works in {kind}", flush=True)
                    size = choose_group(estimator, frames, size)
                    hands.open()  # Loading time does not count as reading time.
                elif kinds:
                    print(f"{kind} gave invalid numbers, trying {kinds[0]}", flush=True)
                    estimator = None
                else:
                    sys.exit("The model gives invalid numbers on this card.")
            started = time.time()
            hands.start(clip)  # Hands are read at the same time as the body.
            try:
                rows = predict_video(estimator, frames, size)
            finally:
                seen = hands.finish(clip)
            busy += time.time() - started
            bad = sum(not finite(r) for r in rows)
            part = results / f"{name}.part"
            with open(part, "wb") as handle:
                np.savez_compressed(
                    handle,
                    fps=fps,
                    size=np.array(frames[0].shape[:2]),
                    bad_frames=bad,
                    **{k: np.stack([r[k] for r in rows]) for k in KEEP},
                    **seen,
                )
            part.rename(results / f"{name}.npz")
            frames_done += len(frames)
            done += 1
            hours = busy / done * (len(todo) - i) / 3600
            print(
                f"[{i}/{len(todo)}] {name}: {len(frames)} frames, {busy / frames_done:.2f} s/frame, "
                f"about {hours:.1f} h left" + (f", {bad} BAD FRAMES" if bad else ""),
                flush=True,
            )
            pack_parts(root, mine, label, PART_VIDEOS)
        except Exception as error:
            if "out of memory" in str(error).lower():
                sys.exit(f"The graphics card ran out of memory: {error}")
            if estimator is None or (hands.process is None and not done):
                raise
            failed.append(name)
            print(f"[{i}/{len(todo)}] {name} FAILED: {type(error).__name__}: {error}", flush=True)
        finally:
            clip.unlink(missing_ok=True)  # The recording is not needed once its poses are read.
    hands.close()
    pack_parts(root, mine, label, 1)
    shutil.rmtree(videos)
    print(
        f"FINISHED: {len(mine) - len(todo) + done} done, {len(failed)} failed {failed or ''}",
        flush=True,
    )
    print(f"Download the zip files in {parts}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
