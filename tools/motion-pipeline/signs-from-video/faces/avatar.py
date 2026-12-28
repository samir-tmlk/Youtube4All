"""The avatar's face: its points, its face shapes, and which of its points belongs to each point of FLAME's lips."""

import json
import struct

import numpy as np
from scipy.spatial import cKDTree

NUMBERS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load(path, mesh):
    """(points, triangles, {shape: movement of the points}) of a mesh in a .glb file."""
    with open(path, "rb") as f:
        b = f.read()
    n = struct.unpack("<I", b[12:16])[0]
    g, raw = json.loads(b[20 : 20 + n]), b[28 + n :]

    def view(i, offset, count, kind, width):
        v, kind = g["bufferViews"][i], np.dtype(NUMBERS[kind])
        step = v.get("byteStride") or kind.itemsize * width
        start = v.get("byteOffset", 0) + offset
        rows = np.frombuffer(raw, "u1", (count - 1) * step + kind.itemsize * width, start)
        rows = np.lib.stride_tricks.sliding_window_view(rows, kind.itemsize * width)[::step]
        return np.frombuffer(rows.tobytes(), kind).reshape(count, width)

    def get(i):
        a = g["accessors"][i]
        width, kind = WIDTH[a["type"]], a["componentType"]
        x = np.zeros((a["count"], width))
        if "bufferView" in a:
            x[:] = view(a["bufferView"], a.get("byteOffset", 0), a["count"], kind, width)
        if a.get("normalized"):
            x /= np.iinfo(NUMBERS[kind]).max
        if "sparse" in a:
            s = a["sparse"]
            i, v = s["indices"], s["values"]
            k = view(i["bufferView"], i.get("byteOffset", 0), s["count"], i["componentType"], 1)
            x[k[:, 0]] = view(v["bufferView"], v.get("byteOffset", 0), s["count"], kind, width)
        return x

    m = next(m for m in g["meshes"] if m["name"] == mesh)
    p = m["primitives"][0]
    names = (m.get("extras") or {}).get("targetNames") or []
    shapes = {k: get(t["POSITION"]) for k, t in zip(names, p.get("targets", []), strict=False)}
    return get(p["attributes"]["POSITION"]), get(p["indices"]).astype(int).reshape(-1, 3), shapes


def normals(points, triangles):
    a, b, c = (points[triangles[:, i]] for i in range(3))
    n = np.zeros_like(points)
    for i in range(3):
        np.add.at(n, triangles[:, i], np.cross(b - a, c - a))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def fit(head, points, triangles, eyes, jaw_open):
    """Shapes FLAME's head like the avatar's, step by step, so that their points can be paired.

    Returns the paired points (FLAME's, the avatar's), FLAME's head in the avatar's shape and place, and its scale."""
    mask, size = head.mask, head.person.shape[2]
    balls = [mask["left_eyeball"], mask["right_eyeball"]]
    parts = ("face", "lips", "eye_region", "nose", "forehead")
    face = np.setdiff1d(np.concatenate([mask[p] for p in parts]), np.concatenate(balls))
    centres = lambda v: np.stack([v[b].mean(0) for b in balls])
    goal_eyes = np.stack([eyes[eyes[:, 0] > 0].mean(0), eyes[eyes[:, 0] < 0].mean(0)])
    front = np.where(points[:, 2] > 0.06)[0]
    out = normals(points, triangles)
    # Lips are paired with lips by how they move when the jaw opens.
    drop = head.opened(head.rest, np.array([0.35, 0, 0])) - head.rest
    drop = drop[face] * np.abs(jaw_open[front]).max() / np.abs(drop).max()
    like = lambda v, n, d: np.hstack([v, 0.012 * n, 0.35 * d])
    tree = cKDTree(like(points[front], out[front], jaw_open[front]))
    person, scale, place = np.zeros(size), 1.0, goal_eyes.mean(0) - centres(head.rest).mean(0)
    where = lambda: scale * (head.rest + head.person @ person) + place
    pairs = lambda v: tree.query(like(v[face], normals(v, head.triangles)[face], drop))

    def change(v, shapes):
        """How the points v answer to the person's numbers, the place (3) and the scale."""
        n = len(v)
        return np.concatenate(
            [
                scale * shapes.reshape(3 * n, -1),
                np.tile(np.eye(3), (n, 1)),
                (v - place).reshape(-1, 1) / scale,
            ],
            1,
        )

    for step in range(60):
        v = where()
        far, j = pairs(v)
        j = front[j]
        near = far < max(0.03 * 0.93**step, 0.006)
        f, goal, n = face[near], points[j[near]], out[j[near]]
        A, y = change(v[f], head.person[f]), goal - v[f]
        # Points may slide along the avatar's skin, but the eyes have to meet.
        A = [np.einsum("ni,nik->nk", n, A.reshape(len(f), 3, -1)), 0.3 * A]
        y = [np.einsum("ni,ni->n", n, y), 0.3 * y.ravel()]
        seen = centres(v)
        A.append(15 * change(seen, np.stack([head.person[b].mean(0) for b in balls])))
        y.append(15 * (goal_eyes - seen).ravel())
        A, y = np.concatenate(A), np.concatenate(y)
        keep = np.r_[np.full(size, 50 * 2e-3**2), np.zeros(4)]
        now = np.r_[person, np.zeros(4)]
        x = np.linalg.solve(A.T @ A + np.diag(keep + 1e-9), A.T @ y - keep * now)
        person, place, scale = person + x[:size], place + x[size : size + 3], scale + x[size + 3]
    v = where()
    j = front[pairs(v)[1]]
    ok = np.linalg.norm(points[j] - v[face], axis=1) < 0.006
    return face[ok], j[ok], v, scale
