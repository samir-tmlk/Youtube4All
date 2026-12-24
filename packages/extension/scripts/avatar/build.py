"""Builds `woman-b.glb` and `man-a.glb` from `woman-a.glb` in one step: Blender, assembly, checks.

    uv run --no-project --python 3.12 --with numpy --with scipy --with pillow python scripts/avatar/build.py [woman-b] [man-a] [--draft]

Needs Blender 4 or newer: on the PATH, in its usual place, or named by BLENDER=path. Working files, also the
.blend to look at, go to `packages/extension/dist/avatar`, which git ignores. Blender runs again only when
something it uses has changed.
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import compare
from assemble import assemble
from look import MAN_A, WOMAN_B

HERE = Path(__file__).resolve().parent
AVATARS = HERE.parents[3] / "packs/asl-starter/avatars"
WORK = HERE.parents[1] / "dist/avatar"
PLACES = ("C:/Program Files/Blender Foundation/*/blender.exe", "/Applications/Blender.app/Contents/MacOS/Blender", "/snap/bin/blender")


def blender():
    found = [os.environ.get("BLENDER"), shutil.which("blender")]
    for place in PLACES:
        root, _, pattern = place.partition("*")
        found += sorted(map(str, Path(root).glob("*" + pattern)), reverse=True) if pattern else [place]
    for f in found:
        if f and Path(f).exists():
            return f
    raise SystemExit("Blender not found; set BLENDER to its path")


#: Every avatar: its Blender script, what else that uses, and its look.
AVATARS_MADE = {
    "woman-b": ("woman_b.py", (), WOMAN_B),
    "man-a": ("man_a.py", ("man_a.py", "man_shape.bin"), MAN_A),
}


def mesh(script, more, source, poses, npz, blend):
    """Runs the Blender stages, unless their result for the same scripts and input is still there."""
    used = [source, poses, *(HERE / f"{x}.py" for x in ("woman_b", "hands", "head", "deform", "light", "blender_mesh")), *(HERE / x for x in more)]
    state, seal = hashlib.sha1(b"".join(hashlib.sha1(f.read_bytes()).digest() for f in used)).hexdigest(), npz.with_suffix(".sha1")
    if npz.exists() and seal.exists() and seal.read_text() == state:
        return
    seal.unlink(missing_ok=True)
    log = subprocess.run(
        [blender(), "--background", "--factory-startup", "--python-exit-code", "1", "--python", HERE / script, "--", source, poses, npz, blend],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if log.returncode:
        raise SystemExit(log.stdout + log.stderr)
    print("\n".join(x for x in log.stdout.splitlines() if x.startswith(("FIT", "SKIN", "HEAD", "SHAPE", "LIGHT"))))
    seal.write_text(state)


def main(argv):
    WORK.mkdir(parents=True, exist_ok=True)
    source, poses = AVATARS / "woman-a.glb", WORK / "poses.bin"
    subprocess.run(["node", HERE / "poses.mjs", AVATARS.parent, source, poses], check=True)
    failed = False
    for name in [a for a in argv if a in AVATARS_MADE] or AVATARS_MADE:
        script, more, look = AVATARS_MADE[name]
        npz, out = WORK / f"{name}.npz", AVATARS / f"{name}.glb"
        mesh(script, more, source, poses, npz, WORK / f"{name}.blend")
        assemble(source, npz, out, look)
        print(name)
        options = [a for a in argv if a.startswith("--")] + (["--other-body"] if look.man else [])
        failed |= compare.main([str(source), str(out), *options])
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
