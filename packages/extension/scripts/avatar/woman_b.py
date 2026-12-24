"""Models `woman-b` from `woman-a`. Runs inside Blender:

    blender --background --factory-startup --python-exit-code 1 --python woman_b.py -- IN.glb POSES OUT.npz OUT.blend

POSES comes from poses.mjs. Every stage changes the meshes in place. With no stages, the result is an unchanged
copy of the input, which is how the pipeline itself was tested. `build.py` runs this and everything around it.
"""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).parent))
from blender_mesh import load_avatar, save_meshes  # noqa: E402
from hands import hands_and_arms  # noqa: E402
from head import head  # noqa: E402
from light import studio  # noqa: E402

#: The order of the meshes matters: transparent hair is drawn in this order.
ORDER = ("face", "skin", "outfit", "hair", "eyes", "teeth", "tongue", "nails", "lashes", "strands")

STAGES = (hands_and_arms, head)


def main(src, poses, npz, blend, stages=STAGES):
    meshes = load_avatar(src)
    more = {}
    for stage in stages:  # a stage can also hand on arrays for the textures
        more.update(stage(meshes, poses) or {})
    more.update(studio(meshes))
    save_meshes(npz, [meshes[n] for n in ORDER if n in meshes], more)
    bpy.ops.wm.save_as_mainfile(filepath=blend)


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1 :])
