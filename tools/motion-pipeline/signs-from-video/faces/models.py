"""Finds the face models, and downloads those that may be downloaded without an account: python -m faces.models

FLAME 2020 has to come from you: its licence does not let anyone pass it on. Make an account on https://flame.is.tue.mpg.de,
accept the licence (non-commercial), download "FLAME 2020" and put FLAME2020.zip in SIGNS_DATA/model/."""

import hashlib
import io
import os
import pickle
import sys
import urllib.request
import zipfile

import numpy as np

import paths

FOLDER = paths.DATA + "model/faces/"
SMIRK = "https://raw.githubusercontent.com/georgeretsi/smirk/c7de404c4389f073906a6db1adabf62efcea3f35/assets/"
#: name: (address, SHA-256). The first is the address of the file that SMIRK's own quick_install.sh downloads.
FILES = {
    "SMIRK_em1.pt": (
        "https://drive.usercontent.google.com/download?id=1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE&export=download&confirm=t",
        "26b234e3cc31a5de226bcba4321bb5d7343a2ad48234c028b57a1c2f8c2d22d0",
    ),
    "SHeaP_expressive.pt": (
        "https://github.com/nlml/sheap/releases/download/v1.0.0/model_expressive.pt",
        "4d769f493072aa2e98770ed1b71db784bc3ee0a2132a0fd36aab841ee591c5e2",
    ),
    "2DFAN4.pth.tar": (
        "https://www.adrianbulat.com/downloads/python-fan/2DFAN4-11f355bf06.pth.tar",
        "11f355bf0693120222f5955ce3f9dc8fb5763ebb30a47d7906e509490d32e4aa",
    ),
    "FLAME_masks.pkl": (
        SMIRK + "FLAME_masks/FLAME_masks.pkl",
        "ccefbe1ac0774ff78c68caf2c627b4abc067a6555ebeb0be5d5b0812366ab492",
    ),
    "mediapipe_landmark_embedding.npz": (
        SMIRK + "mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz",
        "8863363013fc6fe3752d4318ea02a1784970200616a54b785920cdd0568816fc",
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
}
#: SHA-256 of generic_model.pkl inside FLAME2020.zip.
FLAME = "efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b"
WHERE = f"""FLAME 2020 is missing. It is free for non-commercial use, but only its makers may hand it out:
  1. make an account on https://flame.is.tue.mpg.de and accept the licence
  2. on the download page, get "FLAME 2020" (not FLAME 2023: its expressions are numbered differently)
  3. put FLAME2020.zip in {paths.DATA}model/ and run this again"""


class _Array:
    """Stands in for chumpy.Ch, an old library whose objects only wrap an array here."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"x": state})


class _Plain(pickle.Unpickler):
    """Opens the .pkl files without letting them run anything: only numbers and arrays are accepted."""

    ALLOWED = frozenset(
        [
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("_codecs", "encode"),
            ("scipy.sparse.csc", "csc_matrix"),
            ("copy_reg", "_reconstructor"),
            ("__builtin__", "object"),
            ("__builtin__", "set"),
        ]
    )
    MOVED = {"scipy.sparse.csc": "scipy.sparse", "numpy.core.multiarray": "numpy._core.multiarray"}  # noqa: RUF012

    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Array
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused: {module}.{name}")
        return super().find_class(self.MOVED.get(module, module), name)


def unpickle(data):
    d = _Plain(io.BytesIO(data), encoding="latin1").load()
    return {k: v.x if isinstance(v, _Array) and hasattr(v, "x") else v for k, v in d.items()}


def file(name):
    """The path of a downloaded model."""
    if not os.path.exists(FOLDER + name):
        raise SystemExit(f"{name} is missing: run python -m faces.models first")
    return FOLDER + name


def flame():
    """FLAME 2020's generic head, from the user's own FLAME2020.zip (or generic_model.pkl)."""
    model = paths.DATA + "model/"
    if os.path.exists(model + "generic_model.pkl"):
        with open(model + "generic_model.pkl", "rb") as f:
            data = f.read()
    elif os.path.exists(model + "FLAME2020.zip"):
        with zipfile.ZipFile(model + "FLAME2020.zip") as z:
            inside = [n for n in z.namelist() if os.path.basename(n) == "generic_model.pkl"]
            if not inside:
                raise SystemExit("FLAME2020.zip has no generic_model.pkl: is it another version?")
            data = z.read(inside[0])
    else:
        raise SystemExit(WHERE)
    if hashlib.sha256(data).hexdigest() != FLAME:
        print(
            "Warning: this is not the FLAME 2020 file the results were made with.", file=sys.stderr
        )
    return unpickle(data)


def masks():
    with open(file("FLAME_masks.pkl"), "rb") as f:
        return {k: np.asarray(v) for k, v in unpickle(f.read()).items()}


def download():
    os.makedirs(FOLDER, exist_ok=True)
    for name, (url, sha) in FILES.items():
        if os.path.exists(FOLDER + name):
            continue
        print("downloading", name, flush=True)
        ask = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(ask, timeout=120) as answer:
            data = answer.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name}: unexpected content at {url}")
        with open(FOLDER + name + ".part", "wb") as f:
            f.write(data)
        os.replace(FOLDER + name + ".part", FOLDER + name)


if __name__ == "__main__":
    flame()  # First: without it the downloads are useless.
    download()
    print("face models ready in", FOLDER)
