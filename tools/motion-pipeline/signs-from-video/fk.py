"""Joint positions of every video, from the stored parameters: python fk.py [LIMIT]. Skips finished ones."""

import glob
import os
import sys
import time

import numpy as np
import torch

import paths

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
D = paths.RUN
shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
os.makedirs(D + "fk", exist_ok=True)
m = torch.jit.load(paths.DATA + "model/mhr_model.pt", map_location="cpu")
todo = [
    f
    for f in sorted(glob.glob(D + "results/*.npz"))[shard::shards]
    if not os.path.exists(D + "fk/" + os.path.basename(f))
]
if len(sys.argv) > 1:
    todo = todo[: int(sys.argv[1])]
start, frames = time.time(), 0
for f in todo:
    z = np.load(f)
    a, b = torch.tensor(z["shape_params"]).float(), torch.tensor(z["mhr_model_params"]).float()
    P, Q = [], []
    for i in range(0, len(a), 16):
        with torch.no_grad():
            s = m(a[i : i + 16], b[i : i + 16], torch.zeros(len(a[i : i + 16]), 72))[1]
        P.append(s[:, :, :3].numpy() / 100)
        Q.append(s[:, :, 3:7].numpy())
    out = D + "fk/" + os.path.basename(f)
    np.savez(out + ".tmp.npz", p=np.concatenate(P), q=np.concatenate(Q), fps=z["fps"])
    os.rename(out + ".tmp.npz", out)
    frames += len(a)
print(
    len(todo),
    "videos",
    frames,
    "frames",
    round((time.time() - start) / max(frames, 1), 4),
    "s/frame",
)
