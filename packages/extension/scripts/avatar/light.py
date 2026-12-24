"""Soft studio light on woman-b, traced by Blender's Cycles and kept as textures. Runs inside Blender.

The extension lights the avatar with a few lamps in real time. What it cannot do is light that comes from a large
surface and bounces: the soft shade in the eye sockets, beside the nose, under the chin and in the folds of the
cloth. That part is computed here once, for the resting pose. The lamps stand in the middle, so the result is the
same on both sides and stays believable when the head turns.

Light of the lamps and light from all around are kept apart: arms turn while they sign and only take the second.
"""

import bpy
import numpy as np
from mathutils import Vector

from blender_mesh import from_gltf

SIZE, SAMPLES = 1024, 128
#: Position, target (m, glTF axes), edge length (m) and power (W) of the lamps: one large in front and above, one low.
LAMPS = (((0, 3.0, 2.3), (0, 1.5, 0), 1.5, 150), ((0, 1.0, 3.0), (0, 1.4, 0), 2.4, 34))

#: What the surfaces throw back on each other.
BOUNCE = {"skin": (0.42, 0.20, 0.12), "outfit": (0.30, 0.30, 0.32), "hair": (0.02, 0.015, 0.012)}


def visible_copy(obj, kind):
    """The mesh as it is exported, at rest: without faces that a stage took away, shape keys or bones."""
    me = obj.data
    me.calc_loop_triangles()
    flag = me.attributes.get("hidden")
    gone = np.zeros(len(me.polygons), bool)
    if flag:
        flag.data.foreach_get("value", gone)
    co, uv = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loops) * 2, np.float32)
    me.vertices.foreach_get("co", co), me.uv_layers.active.uv.foreach_get("vector", uv)
    loops, polygon = np.empty(len(me.loop_triangles) * 3, np.int32), np.empty(len(me.loop_triangles), np.int32)
    vertex = np.empty(len(me.loops), np.int32)
    me.loop_triangles.foreach_get("loops", loops), me.loop_triangles.foreach_get("polygon_index", polygon)
    me.loops.foreach_get("vertex_index", vertex)
    loops = loops.reshape(-1, 3)[~gone[polygon]]
    return solid(f"lit_{obj.name}", co.reshape(-1, 3), vertex[loops], uv.reshape(-1, 2)[loops], kind)


def solid(name, p, tris, uv, kind):
    """A plain smooth mesh from Blender coordinates, with one UV per corner. Points in one place become one."""
    _, first, place = np.unique(p.round(5), axis=0, return_index=True, return_inverse=True)
    tris = place.reshape(-1)[tris]
    whole = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    me = bpy.data.meshes.new(name)
    me.from_pydata(p[first].tolist(), [], tris[whole].tolist())
    me.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv[whole].astype(np.float32).reshape(-1))
    me.shade_smooth()
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    diffuse, out = nodes.new("ShaderNodeBsdfDiffuse"), nodes.new("ShaderNodeOutputMaterial")
    diffuse.inputs["Color"].default_value = (*BOUNCE[kind], 1)
    mat.node_tree.links.new(diffuse.outputs[0], out.inputs["Surface"])
    me.materials.append(mat)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def set_up(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.max_bounces = SAMPLES, 4
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
        except TypeError:
            continue
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            break
    print(f"LIGHT on {scene.cycles.device}")
    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    scene.world = world
    for at, target, edge, power in LAMPS:
        data = bpy.data.lights.new("lamp", "AREA")
        data.size, data.energy = edge, power
        lamp = bpy.data.objects.new("lamp", data)
        a, b = (Vector(from_gltf(np.array(x, float))) for x in (at, target))
        lamp.location, lamp.rotation_euler = a, (b - a).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lamp)


def switch(lamps, sky):
    """Turns the lamps and the light from all around on or off."""
    for o in bpy.context.scene.objects:
        if o.type == "LIGHT":
            o.hide_render = not lamps
    bpy.context.scene.world.node_tree.nodes["Background"].inputs[1].default_value = sky


def traced(objects, size=SIZE):
    """Light from the lamps, and from all around, over the shared texture layout of the objects: two RGBA images."""
    out = []
    for lamps, sky in ((True, 0.0), (False, 1.0)):
        switch(lamps, sky)
        out.append(once(objects, size))
    return np.stack(out)


def once(objects, size):
    img = bpy.data.images.new("light", size, size, alpha=True, float_buffer=True)
    img.generated_color = (0, 0, 0, 0)
    for o in objects:
        nodes = o.data.materials[0].node_tree.nodes
        node = nodes.new("ShaderNodeTexImage")
        node.image = img
        nodes.active = node
    for i, o in enumerate(objects):
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, margin=0, use_clear=i == 0)
    out = np.empty(size * size * 4, np.float32)
    img.pixels.foreach_get(out)
    return out.reshape(size, size, 4)[::-1].astype(np.float16)


def studio(meshes):
    """Bakes the light on skin and clothes."""
    scene = bpy.context.scene
    before = {o: o.hide_render for o in bpy.data.objects}
    for o in before:
        o.hide_render = True
    set_up(scene)
    face, skin, outfit = (visible_copy(meshes[n], k) for n, k in (("face", "skin"), ("skin", "skin"), ("outfit", "outfit")))
    visible_copy(meshes["hair"], "hair")
    out = {"light/outfit": traced([outfit]), "light/skin": traced([face, skin])}
    for o in [o for o in bpy.data.objects if o not in before]:
        bpy.data.objects.remove(o)
    for o, hidden in before.items():
        o.hide_render = hidden
    return out
