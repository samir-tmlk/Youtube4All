"""Moves the avatar's meshes in and out of Blender. Runs inside Blender, never exports the skeleton.

Blender's own glTF exporter writes bone rotations, which the engine's loader cannot use. So only mesh data
leaves Blender, as a plain `.npz`; `assemble.py` puts it into a copy of the original GLB.
"""

import json

import bpy
import numpy as np

#: Joint influences per vertex that the engine reads.
INFLUENCES = 4


def to_gltf(v):
    """Blender is Z up and faces -Y; glTF is Y up and faces +Z."""
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def from_gltf(v):
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


def load_avatar(path):
    """Imports a GLB into an empty scene and returns its meshes by name."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    return {o.name: o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)}


def _read(collection, attribute, width, dtype=np.float32):
    out = np.empty(len(collection) * width, dtype)
    collection.foreach_get(attribute, out)
    return out.reshape(-1, width) if width > 1 else out


def smooth_normals(p, tris, weld):
    """Unit normals averaged over all faces around a point; `weld` numbers the points that share a place."""
    a, b, c = (p[tris[:, k]] for k in range(3))
    n = np.zeros((weld.max() + 1, 3))
    face = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, weld[tris[:, k]], face)
    n = n[weld]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def mesh_arrays(obj):
    """One mesh as glTF arrays: a vertex is split where its normal, UV or colour differs between faces."""
    me = obj.data
    me.calc_loop_triangles()
    loops = _read(me.loop_triangles, "loops", 3, np.int32)
    of_loop = _read(me.loops, "vertex_index", 1, np.int32)
    hidden = me.attributes.get("hidden")
    if hidden:  # faces that a stage took away
        loops = loops[~_read(hidden.data, "value", 1, bool)[_read(me.loop_triangles, "polygon_index", 1, np.int32)]]
    p = _read(me.vertices, "co", 3).astype(float)
    # Blender rounds custom normals and loses a few on thin faces, so a stage can leave exact ones.
    exact = me.attributes.get("exact_normal")
    normals = _read(exact.data, "vector", 3)[of_loop] if exact else _read(me.corner_normals, "vector", 3)
    corner = [normals, _read(me.uv_layers.active.uv, "vector", 2)]
    colour = me.color_attributes.active_color
    if colour:
        rgba = _read(colour.data, "color", 4)
        corner.append(rgba if colour.domain == "CORNER" else rgba[of_loop])

    # Corners that agree in everything become one vertex again, in the original vertex order.
    key = np.concatenate([of_loop[:, None], *(np.round(c * 4000) for c in corner[:1]), *(np.round(c * 65535) for c in corner[1:])], 1)
    _, first, index = np.unique(key.astype(np.int64), axis=0, return_index=True, return_inverse=True)
    index = index.reshape(-1)
    used = np.unique(index[loops])
    v = of_loop[first[used]]
    tris = np.searchsorted(used, index[loops])
    first = first[used]
    out = {"position": to_gltf(p)[v], "normal": to_gltf(corner[0][first]), "indices": tris}
    out["uv"] = np.stack([corner[1][first, 0], 1 - corner[1][first, 1]], 1)
    if colour:
        out["colour"] = corner[2][first]

    names = [g.name for g in obj.vertex_groups]
    joints, weights = np.zeros((len(p), INFLUENCES), int), np.zeros((len(p), INFLUENCES))
    for i, vertex in enumerate(me.vertices):
        for k, g in enumerate(sorted((g for g in vertex.groups if g.weight > 0), key=lambda g: -g.weight)[:INFLUENCES]):
            joints[i, k], weights[i, k] = g.group, g.weight
    total = weights.sum(1, keepdims=True)
    if (total == 0).any():
        raise SystemExit(f"{obj.name}: {(total == 0).sum()} vertices without a joint")
    out["joints"], out["weights"], out["joint_names"] = joints[v], (weights / total)[v], np.array(names)

    extra = me.attributes.get("occlusion")
    if extra:
        out["occlusion"] = _read(extra.data, "value", 1)[v]
    before = me.attributes.get("canon")
    if before:  # where the vertex was before the body took on another shape: textures are painted there
        out["canon"] = to_gltf(_read(before.data, "vector", 3))[v]

    keys = me.shape_keys.key_blocks[1:] if me.shape_keys else []
    if keys:
        _, weld = np.unique(np.round(p, 6), axis=0, return_inverse=True)
        weld, faces = weld.reshape(-1), of_loop[loops]
        rest = smooth_normals(p, faces, weld)
        moved = [_read(k.data, "co", 3).astype(float) for k in keys]
        out["targets"] = np.array([k.name for k in keys])
        out["target_position"] = np.stack([to_gltf(m - p)[v] for m in moved]).astype(np.float32)
        out["target_normal"] = np.stack([to_gltf(smooth_normals(m, faces, weld) - rest)[v] for m in moved]).astype(np.float32)
    return out


def save_meshes(path, objects, more):
    """Writes the meshes, in this order, and the arrays in `more` to one `.npz`."""
    data, meta = dict(more), []
    for o in objects:
        arrays = mesh_arrays(o)
        meta.append({"name": o.name, "material": o.material_slots[0].material.name})
        data.update({f"{o.name}/{k}": a for k, a in arrays.items()})
    np.savez(path, meta=json.dumps(meta), **data)
