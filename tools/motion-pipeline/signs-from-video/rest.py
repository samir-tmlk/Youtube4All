"""The avatar's rest pose next to the body model's: writes model/rest.npz. Needs model/mhr_model.pt (from run_sam3d.sh) and PyTorch."""

import json
import os
import struct

import numpy as np
import torch

import paths

model = torch.jit.load(paths.DATA + "model/mhr_model.pt", map_location="cpu")
with torch.no_grad():
    s = model(torch.zeros(1, 45), torch.zeros(1, 204), torch.zeros(1, 72))[1][0].numpy()
f = open(paths.AVATAR, "rb").read()
g = json.loads(f[20 : 20 + struct.unpack("<I", f[12:16])[0]])
nodes, joints = g["nodes"], g["skins"][0]["joints"]
parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}


def place(i):
    return np.array(nodes[i].get("translation", [0, 0, 0])) + (
        place(parent[i]) if i in parent else 0
    )


np.savez(
    os.environ.get("OUT", paths.DATA + "model/rest.npz"),
    p0=s[:, :3] / 100,
    q0=s[:, 3:7],
    names=[nodes[i]["name"] for i in joints],
    glb=np.array([place(i) for i in joints]),
)
