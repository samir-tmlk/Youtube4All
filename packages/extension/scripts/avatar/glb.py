"""Minimal reader and writer for binary glTF files, on numpy arrays."""

import json
import struct

import numpy as np

TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    def __init__(self, path):
        data = open(path, "rb").read()
        size = struct.unpack("<I", data[12:16])[0]
        self.j = json.loads(data[20 : 20 + size])
        body = data[28 + size :]
        self.views = [bytes(body[v.get("byteOffset", 0) :][: v["byteLength"]]) for v in self.j["bufferViews"]]

    def _read(self, view, offset, component, width, count):
        t = np.dtype(TYPES[component])
        stride = self.j["bufferViews"][view].get("byteStride") or t.itemsize * width
        at = offset + np.arange(count)[:, None] * stride + np.arange(t.itemsize * width)[None]
        return np.frombuffer(self.views[view], np.uint8)[at].reshape(-1).view(t).reshape(count, width)

    def raw(self, i):
        a = self.j["accessors"][i]
        width = WIDTH[a["type"]]
        if "bufferView" in a:
            out = self._read(a["bufferView"], a.get("byteOffset", 0), a["componentType"], width, a["count"]).copy()
        else:
            out = np.zeros((a["count"], width), TYPES[a["componentType"]])
        if "sparse" in a:
            s = a["sparse"]
            k, v = s["indices"], s["values"]
            rows = self._read(k["bufferView"], k.get("byteOffset", 0), k["componentType"], 1, s["count"])[:, 0]
            out[rows] = self._read(v["bufferView"], v.get("byteOffset", 0), a["componentType"], width, s["count"])
        return out

    def get(self, i):
        r = self.raw(i)
        if self.j["accessors"][i].get("normalized"):
            return np.maximum(r / float(np.iinfo(r.dtype).max), -1)
        return r.astype(np.float64) if r.dtype == np.float32 else r

    def view(self, data, **extra):
        self.views.append(bytes(data))
        self.j["bufferViews"].append({"buffer": 0, "byteLength": len(data), **extra})
        return len(self.views) - 1

    def add(self, values, kind, component, normalized=False, target=None, minmax=False):
        v = np.asarray(values, TYPES[component]).reshape(-1, WIDTH[kind])
        size = v.dtype.itemsize * v.shape[1]
        extra = {"target": target} if target else {}
        data = v.tobytes()
        if target == 34962:  # vertex attributes start on 4-byte boundaries
            pad = -size % 4
            extra["byteStride"] = size + pad
            if pad:
                rows = np.frombuffer(data, np.uint8).reshape(len(v), size)
                data = np.concatenate([rows, np.zeros((len(v), pad), np.uint8)], 1).tobytes()
        a = {"bufferView": self.view(data, **extra), "componentType": component, "count": len(v), "type": kind}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"], a["max"] = v.min(0).tolist(), v.max(0).tolist()
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def add_sparse(self, values, kind, component, rows, normalized=False, minmax=False):
        """An accessor that is zero except in the given rows (a mask), such as a face shape."""
        v = np.asarray(values, TYPES[component]).reshape(-1, WIDTH[kind])
        at = np.where(rows)[0]
        a = {"componentType": component, "count": len(v), "type": kind}
        if normalized:
            a["normalized"] = True
        if len(at):
            index = {"bufferView": self.view(at.astype(np.uint16).tobytes()), "componentType": 5123}
            a["sparse"] = {"count": len(at), "indices": index, "values": {"bufferView": self.view(v[at].tobytes())}}
        if minmax:
            used = np.where(np.asarray(rows)[:, None], v, 0)
            a["min"], a["max"] = used.min(0).tolist(), used.max(0).tolist()
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def prune(self):
        """Drops accessors and data that nothing uses any more, and keeps the order of the rest."""
        users = [(s, "inverseBindMatrices") for s in self.j["skins"]]
        for m in self.j["meshes"]:
            for p in m["primitives"]:
                users.append((p, "indices"))
                users += [(d, k) for d in (p["attributes"], *p.get("targets", [])) for k in d]
        self._renumber("accessors", users)
        users = [(i, "bufferView") for i in self.j["images"]] + [(a, "bufferView") for a in self.j["accessors"] if "bufferView" in a]
        users += [(a["sparse"][k], "bufferView") for a in self.j["accessors"] if "sparse" in a for k in ("indices", "values")]
        self.views = [self.views[i] for i in self._renumber("bufferViews", users)]

    def _renumber(self, kind, users):
        kept = sorted({d[k] for d, k in users})
        new = {old: i for i, old in enumerate(kept)}
        self.j[kind] = [self.j[kind][i] for i in kept]
        for d, k in users:
            d[k] = new[d[k]]
        return kept

    def mesh(self, name):
        return next(m for m in self.j["meshes"] if m["name"] == name)["primitives"][0]

    def save(self, path):
        out = bytearray()
        for v, d in zip(self.j["bufferViews"], self.views):
            out += b"\0" * (-len(out) % 4)
            v["byteOffset"], v["byteLength"] = len(out), len(d)
            out += d
        out += b"\0" * (-len(out) % 4)
        self.j["buffers"] = [{"byteLength": len(out)}]
        head = json.dumps(self.j, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 4)
        with open(path, "wb") as f:
            f.write(b"glTF" + struct.pack("<II", 2, 28 + len(head) + len(out)))
            f.write(struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(out), b"BIN\0") + out)
