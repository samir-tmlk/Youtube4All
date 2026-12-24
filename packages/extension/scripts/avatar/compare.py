"""Checks that an avatar can replace `woman-a.glb` without changing any sign, and measures how far its body moved.

    uv run --no-project --with numpy --with scipy --with pillow python compare.py woman-a.glb woman-b.glb [--draft] [--other-body]

Exits with an error on any difference in the skeleton, on missing meshes, materials or face shapes, on bad
weights and on an exceeded budget. `--draft` allows the parts that are still to be modelled to be missing.
"""

import io
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from glb import Glb

MESHES = ("face", "skin", "outfit", "eyes")
MATERIALS = ("skin", "outfit", "eyes", "lashes", "nails")
ATTRIBUTES = ("POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0")
#: Parts that woman-a does not have.
NEW_MESHES = ("teeth", "tongue")
NEW_SHAPES = ("mouthClose", "tongueOut")
#: Everything in the lower jaw has to follow the only shape that opens the mouth.
JAW_MESHES = ("face", "teeth", "tongue")
EXTENSIONS = {"KHR_mesh_quantization", "KHR_materials_unlit", "KHR_materials_specular", "KHR_materials_clearcoat", "KHR_materials_sheen", "KHR_materials_ior"}
BUDGET = {"triangles": 80_000, "draw calls": 10, "megabytes": 8.0, "texture px": 2048}
#: Hand contacts were solved on this surface; it should stay this close (mm).
SURFACE_MM = 3.0
#: Pupils further than this from the middle between the lids look drowsy or startled.
PUPIL_MM = 1.2
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


class Report:
    def __init__(self):
        self.failures, self.warnings = [], []

    def check(self, ok, text):
        if not ok:
            self.failures.append(text)

    def warn(self, ok, text):
        if not ok:
            self.warnings.append(text)


def skeleton(g):
    """The joint nodes with everything that places them, in file order."""
    parent = {c: i for i, n in enumerate(g.j["nodes"]) for c in n.get("children", [])}
    names = [n.get("name") for n in g.j["nodes"]]
    return [
        {"name": n.get("name"), "parent": names[parent[i]] if i in parent else None, "translation": n.get("translation", [0, 0, 0])}
        for i, n in enumerate(g.j["nodes"])
        if "mesh" not in n
    ]


def check_skeleton(a, b, r):
    sa, sb = skeleton(a), skeleton(b)
    r.check(len(sb) == len(sa) == 127, f"{len(sb)} joints instead of {len(sa)}")
    for x, y in zip(sa, sb):
        r.check(x == y, f"joint differs: {x} -> {y}")
    r.check(b.j["nodes"][0].get("name") == "body_world", "node 0 is not body_world")
    turned = [n.get("name") for n in b.j["nodes"] if {"rotation", "scale", "matrix"} & set(n)]
    r.check(not turned, f"nodes with a rotation, scale or matrix: {turned}")
    r.check(len(b.j["skins"]) == 1, f"{len(b.j['skins'])} skins")
    ja, jb = a.j["skins"][0], b.j["skins"][0]
    order = [[g.j["nodes"][i]["name"] for i in s["joints"]] for g, s in ((a, ja), (b, jb))]
    r.check(order[0] == order[1], "the skin lists the joints in another order")
    r.check(ja.get("skeleton") == jb.get("skeleton"), "the skin has another root")
    r.check(np.array_equal(a.raw(ja["inverseBindMatrices"]), b.raw(jb["inverseBindMatrices"])), "inverse bind matrices differ")
    r.check(not b.j.get("animations"), "the file has animations")


def shapes(mesh):
    return mesh.get("extras", {}).get("targetNames", [])


def check_meshes(a, b, r, draft):
    meshes = {m["name"]: m for m in b.j["meshes"]}
    missing = r.warn if draft else r.check
    for n in MESHES:
        r.check(n in meshes, f"mesh missing: {n}")
    for n in NEW_MESHES:
        missing(n in meshes, f"mesh missing: {n}")
    materials = [m["name"] for m in b.j["materials"]]
    for n in MATERIALS:
        r.check(n in materials, f"material missing: {n}")
    for n in ("face", "skin"):
        r.check(n in meshes and materials[meshes[n]["primitives"][0]["material"]] == "skin", f"{n} does not use the material 'skin'")
    wanted = shapes(next(m for m in a.j["meshes"] if m["name"] == "face"))
    have = shapes(meshes.get("face", {}))
    r.check(not set(wanted) - set(have), f"face shapes missing: {sorted(set(wanted) - set(have))}")
    missing(not set(NEW_SHAPES) - set(have), f"face shapes missing: {sorted(set(NEW_SHAPES) - set(have))}")
    for n in JAW_MESHES:
        if n in meshes:
            r.check("jawOpen" in shapes(meshes[n]), f"{n} does not follow jawOpen")
    if "tongue" in meshes:
        r.check("tongueOut" in shapes(meshes["tongue"]), "tongue does not follow tongueOut")
    unknown = (set(b.j.get("extensionsUsed", [])) | set(b.j.get("extensionsRequired", []))) - EXTENSIONS
    r.check(not unknown, f"extensions the loader may not read: {sorted(unknown)}")
    r.check("MHR" in b.j["asset"].get("copyright", ""), "asset.copyright lost the MHR notice")

    placed = [n["mesh"] for n in b.j["nodes"] if "mesh" in n]
    r.check(sorted(placed) == list(range(len(b.j["meshes"]))), "every mesh must be placed exactly once")
    for n in b.j["nodes"]:
        if "mesh" in n:
            r.check(not {"translation", "rotation", "scale", "matrix"} & set(n) and n.get("skin") == 0, f"{n.get('name')}: moved or not skinned")
    for name, m in meshes.items():
        check_geometry(b, name, m, r)
    if "eyes" in meshes and "face" in meshes:
        off = pupils_off_centre(b, meshes)
        r.check(off < PUPIL_MM, f"eyes: pupils are {off:.2f} mm away from the middle between the lids")


def pupils_off_centre(b, meshes):
    """How far (mm) the pupils of polar mapped eyeballs lie above or below the middle between the lids."""
    pos, uv = (b.get(meshes["eyes"]["primitives"][0]["attributes"][k]) for k in ("POSITION", "TEXCOORD_0"))
    skin = b.get(meshes["face"]["primitives"][0]["attributes"]["POSITION"])
    worst = 0.0
    for s in (-1, 1):
        mine = np.sign(pos[:, 0]) == s
        pupil = pos[mine][np.linalg.norm(uv[mine] - 0.5, axis=1).argmin()]
        lids = skin[(np.abs(skin[:, 0] - pupil[0]) < 0.003) & (np.abs(skin[:, 1] - pupil[1]) < 0.012) & (skin[:, 2] > 0.105), 1]
        gap = np.sort(lids)
        k = np.diff(gap).argmax()  # the opening is the widest stretch without skin
        worst = max(worst, abs(pupil[1] - (gap[k] + gap[k + 1]) / 2) * 1000)
    return worst


def check_geometry(b, name, m, r):
    r.check(len(m["primitives"]) == 1, f"{name}: {len(m['primitives'])} primitives")
    p = m["primitives"][0]
    at = p["attributes"]
    lost = [k for k in ATTRIBUTES if k not in at]
    r.check(not lost, f"{name}: no {lost}")
    if lost:
        return
    r.check(p.get("mode", 4) == 4, f"{name}: not triangles")
    r.check(not any("sparse" in b.j["accessors"][at[k]] for k in ATTRIBUTES), f"{name}: sparse vertex data")
    r.check("JOINTS_1" not in at and "WEIGHTS_1" not in at, f"{name}: more than four joints per vertex")
    count = {b.j["accessors"][i]["count"] for i in at.values()}
    r.check(len(count) == 1, f"{name}: attributes of different lengths")
    index, pos = b.raw(p["indices"]).reshape(-1), b.get(at["POSITION"])
    r.check(index.max() < len(pos), f"{name}: index out of range")
    r.check(np.isfinite(pos).all(), f"{name}: bad positions")
    w, j = b.get(at["WEIGHTS_0"]), b.raw(at["JOINTS_0"])
    r.check(np.abs(w.sum(1) - 1).max() < 1e-3, f"{name}: weights add up to {w.sum(1).min():.3f}..{w.sum(1).max():.3f}")
    r.check(j.max() < 127, f"{name}: joint out of range")
    n = b.get(at["NORMAL"])
    r.check(np.abs(np.linalg.norm(n, axis=1) - 1).max() < 0.03, f"{name}: normals are not unit length")
    if name == "eyes":
        names = [b.j["nodes"][i]["name"] for i in b.j["skins"][0]["joints"]]
        for side, s in (("l_eye", 1), ("r_eye", -1)):
            mine = np.sign(pos[:, 0]) == s
            held = (w * (j == names.index(side)))[mine].sum(1)
            r.check(mine.any() and held.min() > 0.999, f"eyes: not fully on {side}")
    for i, t in enumerate(p.get("targets", [])):
        a = b.j["accessors"][t["POSITION"]]
        r.check(a["count"] == len(pos), f"{name}: face shape {i} has another length")


def check_budget(b, r):
    triangles = sum(b.j["accessors"][m["primitives"][0]["indices"]]["count"] // 3 for m in b.j["meshes"])
    used = {"triangles": triangles, "draw calls": sum(len(m["primitives"]) for m in b.j["meshes"])}
    used["megabytes"] = round(sum(len(v) for v in b.views) / 1e6, 2)
    sizes = []
    for i in b.j["images"]:
        r.check(i["mimeType"] in ("image/jpeg", "image/png"), f"texture type {i['mimeType']}")
        sizes += Image.open(io.BytesIO(b.views[i["bufferView"]])).size
    used["texture px"] = max(sizes)
    for k, limit in BUDGET.items():
        r.check(used[k] <= limit, f"budget: {used[k]} {k}, at most {limit}")
    return used


# --- how far the surface moved --------------------------------------------------------------------


def region(joint, mesh):
    """The body part a vertex belongs to, from the joint that holds it most."""
    if mesh in ("face", "skin"):
        part = joint.split("_", 1)[-1]
        if joint in ("c_head", "c_jaw"):
            return "face"
        if joint.startswith("c_neck"):
            return "neck"
        if part.startswith(FINGERS):
            return "fingers"
        if part == "wrist":
            return "hands"
        if part.startswith(("uparm", "lowarm", "wrist_twist")):
            return "arms"
        return "chest" if joint.startswith(("c_spine", "l_clav", "r_clav")) else None
    if mesh == "outfit" and joint.startswith(("c_spine", "l_clav", "r_clav")):
        return "torso"
    return None


def parts(g):
    names = [g.j["nodes"][i]["name"] for i in g.j["skins"][0]["joints"]]
    out = {}
    for m in g.j["meshes"]:
        if m["name"] not in ("face", "skin", "outfit"):
            continue
        p = m["primitives"][0]
        pos, w = g.get(p["attributes"]["POSITION"]).astype(float), g.raw(p["attributes"]["WEIGHTS_0"])
        j = g.raw(p["attributes"]["JOINTS_0"])[np.arange(len(w)), w.argmax(1)]
        of = np.array([region(names[k], m["name"]) or "" for k in range(len(names))])[j]
        tri = pos[g.raw(p["indices"]).reshape(-1, 3).astype(int)]
        out[m["name"]] = (pos, of, tri)
    return out


def closest(p, a, b, c):
    """Distance from points to triangles, row by row."""
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda x, y: (x * y).sum(-1)  # noqa: E731
    d1, d2, d3, d4, d5 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac)
    det = np.where(np.abs(d1 * d3 - d2 * d2) < 1e-24, 1, d1 * d3 - d2 * d2)
    v, w = (d3 * d4 - d2 * d5) / det, (d1 * d5 - d2 * d4) / det
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = np.where(inside, np.linalg.norm(ap - v[..., None] * ab - w[..., None] * ac, axis=-1), np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        t = np.clip(dot(p - s, e - s) / np.maximum(dot(e - s, e - s), 1e-24), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - s - t[..., None] * (e - s), axis=-1))
    return best


def distance(points, tri, near=48):
    """Distance of every point to a triangle mesh (m)."""
    _, k = cKDTree(tri.mean(1)).query(points, k=min(near, len(tri)), workers=-1)
    t = tri[k]
    return closest(points[:, None], t[:, :, 0], t[:, :, 1], t[:, :, 2]).min(1)


def surface(a, b):
    """Largest distance between the two surfaces per body part, measured both ways (mm)."""
    pa, pb, out = parts(a), parts(b), {}
    body = [np.concatenate([p[m][2] for m in ("face", "skin")]) for p in (pa, pb)]
    for source, other, skin in ((pa, pb, body[1]), (pb, pa, body[0])):
        for mesh, (pos, of, _) in source.items():
            d = distance(pos, other["outfit"][2] if mesh == "outfit" else skin) * 1000
            for part in sorted(set(of) - {""}):
                out[part] = max(out.get(part, 0.0), float(d[of == part].max()))
    return out


def main(argv):
    draft = "--draft" in argv
    a, b = (Glb(p) for p in [x for x in argv if not x.startswith("--")][:2])
    r = Report()
    check_skeleton(a, b, r)
    check_meshes(a, b, r, draft)
    used = check_budget(b, r)
    print("budget:  " + ", ".join(f"{v:,} of {BUDGET[k]:,} {k}" for k, v in used.items()))
    moved = surface(a, b)
    print("surface: " + ", ".join(f"{k} {v:.3f} mm" for k, v in moved.items()))
    own = ("fingers", "hands") if "--other-body" in argv else tuple(moved)  # hands are the same on every body
    for k, v in moved.items():
        if k in own:
            r.warn(v <= SURFACE_MM, f"{k} moved {v:.1f} mm, target {SURFACE_MM:.0f} mm")
    for w in r.warnings:
        print(f"WARNING  {w}")
    for f in r.failures:
        print(f"FAILED   {f}")
    print("compare: " + ("FAILED" if r.failures else "ok" + (f", {len(r.warnings)} warning(s)" if r.warnings else "")))
    return bool(r.failures)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
