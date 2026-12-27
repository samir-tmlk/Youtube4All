"""Where the code finds its data. Nothing under DATA belongs in Git: it holds videos of people and movements copied from them.

SIGNS_DATA  the working folder: model/, and run/ with run/results/ (from the graphics card) and everything the steps write. Its neighbours
            ../packs and ../studio hold the packs and the pages for voting. Default: datasets/signs/work.
BASE_PACK   the pack being improved. Default: ../packs/base if it exists, else packs/asl-starter."""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
REPO = os.path.abspath(HERE + "../../..") + "/"
DATA = os.path.abspath(os.environ.get("SIGNS_DATA", REPO + "datasets/signs/work")) + "/"
RUN = DATA + "run/"
PACKS, STUDIO = os.path.abspath(DATA + "../packs") + "/", os.path.abspath(DATA + "../studio") + "/"
BASE = (
    os.path.abspath(
        os.environ.get("BASE_PACK")
        or (PACKS + "base" if os.path.isdir(PACKS + "base") else REPO + "packs/asl-starter")
    )
    + "/"
)
AVATAR = REPO + "packs/asl-starter/avatars/woman-a.glb"


def read(name, default=None):
    """A file of RUN that people may not have, such as votes."""
    if not os.path.exists(RUN + name):
        return {} if default is None else default
    with open(RUN + name) as f:
        return json.load(f)
