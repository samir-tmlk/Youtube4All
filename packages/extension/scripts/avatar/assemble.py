"""Puts meshes modelled in Blender into a copy of an existing avatar.

Skeleton nodes, skin and inverse bind matrices are taken over from the original file as they are: joints are
matched by name, and nothing about them is read from Blender.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from glb import Glb
from paint import paint_arms
from paint_cloth import paint_outfit
from paint_head import eye_texture, hair_colours, hair_textures, paint_face, paint_head, strand_texture
from polish import jpeg

FLOAT, U8, I8, U16, U32 = 5126, 5121, 5120, 5123, 5125
VERTICES, INDICES = 34962, 34963
#: Face shapes leave most vertices alone; smaller moves than this (m) are rounding.
STILL_M = 2e-7


def whole(weights, total=255):
    """Weights as integers that add up to exactly `total`, with the smallest possible change."""
    x = weights * total
    out = np.floor(x + 1e-6).astype(int)
    missing = total - out.sum(1)
    order = np.argsort(-(x - out), axis=1)
    for k in range(weights.shape[1]):
        out[np.arange(len(x)), order[:, k]] += missing > k
    return out


def empty_copy(g):
    """Drops every mesh and all their data; keeps skeleton, skin, materials and textures."""
    skin = g.j["skins"][0]
    bind = g.raw(skin["inverseBindMatrices"])
    images = [g.views[i["bufferView"]] for i in g.j["images"]]
    keep = [i for i, n in enumerate(g.j["nodes"]) if "mesh" not in n]
    if keep != list(range(len(keep))):
        raise SystemExit("mesh nodes must come after the skeleton")
    g.j["nodes"] = g.j["nodes"][: len(keep)]
    g.j["scenes"][0]["nodes"] = [i for i in g.j["scenes"][0]["nodes"] if i < len(keep)]
    g.j["meshes"], g.j["accessors"], g.j["bufferViews"], g.views = [], [], [], []
    skin["inverseBindMatrices"] = g.add(bind, "MAT4", FLOAT)
    for entry, data in zip(g.j["images"], images):
        entry["bufferView"] = g.view(data)


def relax(a, resting):
    """Moves a mesh into the resting expression. Every shape still ends exactly where it did at full strength."""
    if "targets" not in a:
        return
    for k, name in enumerate(a["targets"].tolist()):
        share = next((s for n, s in resting if name in (f"{n}Left", f"{n}Right")), 0)
        a["position"] = a["position"] + share * a["target_position"][k]
        a["normal"] = a["normal"] + share * a["target_normal"][k]
        a["target_position"][k] *= 1 - share
        a["target_normal"][k] *= 1 - share


def add_mesh(g, name, material, a):
    number = {g.j["nodes"][j]["name"]: i for i, j in enumerate(g.j["skins"][0]["joints"])}
    unknown = set(a["joint_names"][np.unique(a["joints"][a["weights"] > 0])]) - set(number)
    if unknown:
        raise SystemExit(f"{name}: weights for joints that do not exist: {sorted(unknown)}")
    lookup = np.array([number.get(n, 0) for n in a["joint_names"]])
    weights = whole(a["weights"])
    joints = np.where(weights > 0, lookup[a["joints"]], 0)
    count = len(a["position"])
    if count > 65535:
        raise SystemExit(f"{name}: {count} vertices do not fit 16-bit indices")
    n = a["normal"] / np.maximum(np.linalg.norm(a["normal"], axis=1, keepdims=True), 1e-12)
    m = next(i for i, x in enumerate(g.j["materials"]) if x["name"] == material)
    prim = {
        "attributes": {
            "POSITION": g.add(a["position"], "VEC3", FLOAT, target=VERTICES, minmax=True),
            "NORMAL": g.add(np.round(n * 127), "VEC3", I8, True, VERTICES),
            "TEXCOORD_0": g.add(np.round(np.clip(a["uv"], 0, 1) * 65535), "VEC2", U16, True, VERTICES),
            "JOINTS_0": g.add(joints, "VEC4", U8, target=VERTICES),
            "WEIGHTS_0": g.add(weights, "VEC4", U8, True, VERTICES),
        },
        "indices": g.add(a["indices"].reshape(-1), "SCALAR", U16, target=INDICES),
        "material": m,
    }
    if "colour" in a:
        prim["attributes"]["COLOR_0"] = g.add(np.round(np.clip(a["colour"], 0, 1) * 255), "VEC4", U8, True, VERTICES)
    mesh = {"name": name, "primitives": [prim]}
    if "targets" in a:
        lit = "KHR_materials_unlit" not in g.j["materials"][m].get("extensions", {})
        prim["targets"] = []
        for move, turn in zip(a["target_position"], a["target_normal"]):
            target = {"POSITION": g.add_sparse(move, "VEC3", FLOAT, np.abs(move).max(1) > STILL_M, minmax=True)}
            if lit:
                small = np.clip(np.round(turn * 127), -127, 127)
                target["NORMAL"] = g.add_sparse(small, "VEC3", I8, small.any(1), normalized=True)
            prim["targets"].append(target)
        mesh["extras"] = {"targetNames": a["targets"].tolist()}
        mesh["weights"] = [0] * len(a["targets"])
    g.j["meshes"].append(mesh)
    g.j["nodes"].append({"name": name, "mesh": len(g.j["meshes"]) - 1, "skin": 0})
    g.j["scenes"][0]["nodes"].append(len(g.j["nodes"]) - 1)


def assemble(base, npz, out, look):
    g = Glb(base)
    data = dict(np.load(npz))
    with ProcessPoolExecutor(5) as pool:  # none of these needs another one's result
        face = pool.submit(paint_face, g, data, look)
        head = [pool.submit(eye_texture), pool.submit(strand_texture), pool.submit(hair_textures, look)]
        cloth = pool.submit(paint_outfit, g, data, look)
        skin = paint_arms(g, data, face.result, look)
        data["hair/colour"] = hair_colours(data, skin[0], look)
        paint_head(g, skin, [x.result() for x in head])
        for i, img, quality in zip((1, 6, 7), cloth.result(), (84, 87, 80)):
            g.views[g.j["images"][i]["bufferView"]] = jpeg(img, quality, 1024 if i != 6 else None)
    for m in g.j["materials"]:
        if m["name"] in ("skin", "outfit"):  # the first channel of their roughness texture
            if m["name"] == "outfit":  # cotton has next to no shine
                m["extensions"] = {"KHR_materials_specular": {"specularFactor": 0.35}}
            m["occlusionTexture"] = {"index": m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]}
    empty_copy(g)
    for m in json.loads(str(data["meta"])):
        prefix = f"{m['name']}/"
        arrays = {k[len(prefix) :]: data[k] for k in data if k.startswith(prefix)}
        relax(arrays, look.resting)
        add_mesh(g, m["name"], m["material"], arrays)
    g.save(out)
