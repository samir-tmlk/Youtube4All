"""Stage 2 of woman-b: hands and arms. Runs inside Blender."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from blender_mesh import smooth_normals, to_gltf
from deform import Smoother, fit, load_poses, varied

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
#: Longest edge (m) on the arms and close to the elbow.
EDGE_M, ELBOW_EDGE_M, ELBOW_M = 0.022, 0.0105, 0.06
#: Skin this close (m) to the shirt keeps its weights, because the sleeve moves with them.
SLEEVE_M = (0.05, 0.085)
RAYS, REACH_M = 64, 0.03
#: Poses the weights are fitted to, and edges (m) too short to keep: they only make slivers when split.
POSES, SHORT_M = 160, 0.0015
#: The furthest (m) that evening out the arms may move a vertex.
EVEN_M = 0.002
#: A single vertex that stands this far (m) off its neighbours is a flaw, not anatomy.
SPIKE_M = 0.001
#: Half the length (m) of the elbow's bend.
BEND_M = 0.036


def names_of(obj):
    return [g.name for g in obj.vertex_groups]


def positions(me):
    p = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", p)
    return p.reshape(-1, 3).astype(float)


def triangles(me):
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    return t.reshape(-1, 3)


def read_weights(obj):
    w = np.zeros((len(obj.data.vertices), len(obj.vertex_groups)))
    for i, v in enumerate(obj.data.vertices):
        for g in v.groups:
            w[i, g.group] = g.weight
    return w / w.sum(1, keepdims=True)


def write_weights(obj, w):
    """Sets all weights of a mesh, at most four per vertex."""
    top = np.argsort(-w, 1)[:, :4]
    every = [int(i) for i in range(len(w))]
    for g in obj.vertex_groups:
        g.remove(every)
    for i, js in enumerate(top):
        x = w[i, js] / w[i, js].sum()
        for j, value in zip(js, x):
            if value > 1e-4:
                obj.vertex_groups[int(j)].add([i], float(value), "REPLACE")


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Shell:
    """A mesh as arrays, with one vertex per place: texture seams live in the UVs of the face corners."""

    def __init__(self, obj):
        me = obj.data
        p, tris, w = positions(me), triangles(me), read_weights(obj)
        loops = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("loops", loops)
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.uv.foreach_get("vector", uv)
        n = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", n)
        _, first, place = np.unique(p.round(6), axis=0, return_index=True, return_inverse=True)
        place = place.reshape(-1)
        self.p, self.w, self.tris = p[first], w[first], place[tris]
        self.uv = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2).astype(float)
        self.n = np.zeros_like(self.p)
        self.n[self.tris.reshape(-1)] = n.reshape(-1, 3)[loops]

    def smooth(self):
        return smooth_normals(self.p, self.tris, np.arange(len(self.p)))

    def collapse(self, length, where):
        """Joins the ends of very short edges, away from texture seams."""
        t = self.tris
        flat, uv = t.reshape(-1), self.uv.reshape(-1, 2)
        first = np.zeros((len(self.p), 2))
        first[flat] = uv
        seam = np.zeros(len(self.p), bool)
        np.logical_or.at(seam, flat, np.abs(uv - first[flat]).max(1) > 1e-6)
        edges = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
        size = np.linalg.norm(self.p[edges[:, 0]] - self.p[edges[:, 1]], axis=1)
        near = [set() for _ in self.p]
        for a, b in edges:
            near[a].add(b), near[b].add(a)
        to, busy = np.arange(len(self.p)), np.zeros(len(self.p), bool)
        for i in np.argsort(size):
            a, b = edges[i]
            if size[i] > length:
                break
            if seam[b]:
                a, b = b, a
            around = near[a] | near[b]
            if where[a] and where[b] and not seam[b] and len(near[a] & near[b]) == 2 and not busy[list(around)].any():
                to[b] = a
                busy[list(around)] = True
        t = to[t]
        # A corner that moved to another vertex takes that vertex's place in the texture, from a face they share.
        moved = np.where(to[flat] != flat)[0]
        for c in moved:
            a, b = to[flat[c]], flat[c]
            face = np.where((self.tris == a).any(1) & (self.tris == b).any(1))[0][0]
            self.uv[c // 3, c % 3] = self.uv[face][self.tris[face] == a][0]
        good = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        left = np.unique(t[good])
        new = np.zeros(len(self.p), int)
        new[left] = np.arange(len(left))
        self.tris, self.uv = new[t[good]], self.uv[good]
        self.p, self.w, self.n = self.p[left], self.w[left], self.n[left]

    def refine(self, limit):
        """Splits edges longer than their limit (m, per vertex); new vertices follow the curve of the surface.

        An edge is split for both of its faces or for none, so no gap can open.
        """
        t, normal = self.tris, self.smooth()
        e = np.stack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1)
        edges, of = np.unique(np.sort(e, 2).reshape(-1, 2), axis=0, return_inverse=True)
        long = np.linalg.norm(self.p[edges[:, 0]] - self.p[edges[:, 1]], axis=1) > limit[edges].min(1)
        if not long.any():
            return False
        new = np.where(long, len(self.p) + np.cumsum(long) - 1, -1)[of.reshape(-1)].reshape(-1, 3)
        ends = edges[long]
        mid = self.p[ends].mean(1)
        # Phong tessellation: between the edge and the tangent planes of its ends.
        lift = -sum(((mid - self.p[ends[:, k]]) * normal[ends[:, k]]).sum(1)[:, None] * normal[ends[:, k]] for k in (0, 1)) / 2
        count = len(self.p)
        self.p = np.concatenate([self.p, mid])
        self.w, self.n = (np.concatenate([x, x[ends].mean(1)]) for x in (self.w, self.n))
        faces, uvs, parent = [], [], []
        for f, (tri, uv, m) in enumerate(zip(t, self.uv, new)):
            ids, at = [], []  # the outline, with the new vertices between the old ones
            for k in range(3):
                ids.append(tri[k]), at.append(uv[k])
                if m[k] >= 0:
                    ids.append(m[k]), at.append((uv[k] + uv[(k + 1) % 3]) / 2)
            split = (m >= 0).sum()
            if split == 0:
                cut = [(0, 1, 2)]
            elif split == 3:
                cut = [(0, 1, 5), (1, 2, 3), (3, 4, 5), (1, 3, 5)]
            else:
                # Start at a new vertex: one fan from there covers the outline without thin slivers.
                s = next(i for i, v in enumerate(ids) if v >= count)
                n = len(ids)
                cut = [(s, (s + i) % n, (s + i + 1) % n) for i in range(1, n - 1)]
            for c in cut:
                faces.append([ids[i] for i in c]), uvs.append([at[i] for i in c]), parent.append(f)
        self.tris, self.uv = np.array(faces), np.array(uvs)
        # Lift the new vertices, except where that would fold a thin face over.
        old = np.cross(self.p[t[:, 1]] - self.p[t[:, 0]], self.p[t[:, 2]] - self.p[t[:, 0]])[parent]
        lift = np.concatenate([np.zeros((count, 3)), 0.75 * lift])
        for _ in range(4):
            q = self.p + lift
            now = np.cross(q[self.tris[:, 1]] - q[self.tris[:, 0]], q[self.tris[:, 2]] - q[self.tris[:, 0]])
            turned = (now * old).sum(1) < 0.8 * np.linalg.norm(now, axis=1) * np.linalg.norm(old, axis=1)
            lift[self.tris[turned].reshape(-1)] = 0
        self.p = self.p + lift
        return True

    def even_out(self, amount):
        """Takes bumps and slivers of the coarse mesh out of the surface without shrinking it (Taubin smoothing)."""
        mean = Smoother(len(self.p), self.tris)
        for _ in range(6):
            off = 2 * (self.p - mean(self.p, 1))
            size = np.linalg.norm(off, axis=1)
            self.p = self.p - off * (np.clip(1 - SPIKE_M / np.maximum(size, 1e-12), 0, 1) * (amount > 0.99))[:, None]
        q = self.p
        for step in (0.6, -0.63) * 8:
            q = q + 2 * step * (mean(q, 1) - q) * amount[:, None]
        move = q - self.p
        size = np.linalg.norm(move, axis=1, keepdims=True)
        self.p = self.p + move * np.minimum(1, EVEN_M / np.maximum(size, 1e-12))

    def write(self, obj, normal):
        """Replaces the object's mesh; Blender rounds custom normals, so the exact ones go along as an attribute."""
        old = obj.data
        me = bpy.data.meshes.new(old.name)
        me.from_pydata(self.p.tolist(), [], self.tris.tolist())
        me.materials.append(old.materials[0])
        me.uv_layers.new(name=old.uv_layers.active.name).uv.foreach_set("vector", self.uv.astype(np.float32).reshape(-1))
        groups = names_of(obj)
        obj.data = me
        if not obj.vertex_groups:  # they go away with the old mesh
            for name in groups:
                obj.vertex_groups.new(name=name)
        write_weights(obj, self.w)
        me.normals_split_custom_set_from_vertices(normal.tolist())
        me.attributes.new("exact_normal", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", normal.astype(np.float32).reshape(-1))


def occlusion(p, n, tris, rows):
    """How open the space above each vertex is, 0 to 1, looking no further than REACH_M."""
    tree = BVHTree.FromPolygons([Vector(x) for x in p], tris.tolist())
    k = np.arange(RAYS) + 0.5
    r, phi = np.sqrt(k / RAYS), np.pi * (1 + 5**0.5) * k
    local = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)], 1)
    out = np.ones(len(p))
    for i in rows:
        z = n[i]
        x = np.cross(z, [0.0, 0, 1] if abs(z[2]) < 0.9 else [1.0, 0, 0])
        x /= np.linalg.norm(x)
        o, blocked = Vector(p[i] + z * 0.0004), 0.0
        for d in local @ np.stack([x, np.cross(z, x), z]):
            far = tree.ray_cast(o, Vector(d), REACH_M)[3]
            if far is not None:
                blocked += 1 - far / REACH_M
        out[i] = 1 - blocked / RAYS
    return out


def attach(part, skin):
    """Gives a mesh that lies on the skin the weights of the skin under it."""
    p, tris, w = positions(skin.data), triangles(skin.data), read_weights(skin)
    tree = BVHTree.FromPolygons([Vector(x) for x in p], tris.tolist())
    order = [names_of(skin).index(n) for n in names_of(part)]
    new = np.zeros((len(part.data.vertices), len(order)))
    for i, x in enumerate(positions(part.data)):
        at, _, f, _ = tree.find_nearest(Vector(x))
        a, b, c = p[tris[f]]
        m = np.clip(np.linalg.lstsq(np.stack([a, b, c], 1), np.array(at), rcond=None)[0], 0, 1)
        new[i] = ((m / m.sum()) @ w[tris[f]])[order]
    write_weights(part, new)


def hinge(shell, groups, bone, s):
    """Starts the elbow from one clean bend: the share of the forearm grows evenly across the joint."""
    lower = np.array([g.startswith(f"{s}_lowarm") or g in (f"{s}_wrist_twist", f"{s}_wrist") for g in groups])
    upper = np.array([g.startswith(f"{s}_uparm") for g in groups])
    e = bone[f"{s}_lowarm"]
    down, up = (v / np.linalg.norm(v) for v in (bone[f"{s}_wrist"] - e, e - bone[f"{s}_uparm"]))
    along = (shell.p - e) @ ((down + up) / np.linalg.norm(down + up))
    mine = (shell.w[:, lower | upper].sum(1) > 0.5) & (np.abs(along) < 2 * BEND_M)
    share = np.zeros((len(shell.p), 2))
    share[:, 0], share[:, 1] = shell.w[:, upper].sum(1), shell.w[:, lower].sum(1)
    want = smoothstep(-BEND_M, BEND_M, along)
    trust = 1 - smoothstep(BEND_M, 2 * BEND_M, np.abs(along))
    # Vertices that hang on one side only get the joint right at the elbow for the other one.
    w = shell.w.copy()
    near = {0: groups.index(f"{s}_uparm_twist4_proc"), 1: groups.index(f"{s}_lowarm")}
    for k, (of, amount) in enumerate(((upper, 1 - want), (lower, want))):
        total = share[:, k]
        part = np.where(of, w, 0) / np.maximum(total, 1e-9)[:, None]
        part[total < 1e-3] = 0
        part[total < 1e-3, near[k]] = 1
        blend = np.where(of, part * amount[:, None], 0) * trust[:, None] + np.where(of, w, 0) * (1 - trust[:, None])
        w[mine] = np.where(of, blend, w)[mine]
    shell.w = w / w.sum(1, keepdims=True)


def knuckles(shell, bone, groups):
    """Fingers are a little thicker at the middle joint and thinner beside it, and the fist gets its knuckles."""
    n, move = shell.smooth(), np.zeros(len(shell.p))
    for s in "lr":
        along = bone[f"{s}_middle1"] - bone[f"{s}_wrist"]
        back = np.cross(along, bone[f"{s}_index1"] - bone[f"{s}_pinky1"])
        back = back / np.linalg.norm(back) * np.sign(back[2])
        for f in FINGERS[1:]:
            held = np.array([g.startswith(f"{s}_{f}") for g in groups])
            mine = shell.w[:, held].sum(1)
            j1, j2, j3 = (bone[f"{s}_{f}{k}"] for k in (1, 2, 3))
            d = (j3 - j2) / np.linalg.norm(j3 - j2)
            t = (shell.p - j2) @ d
            top = np.clip(n @ back, 0, 1)
            move += mine * (0.0006 * np.exp(-((t / 0.0055) ** 2)) * (0.45 + 0.55 * top))
            r = np.linalg.norm(shell.p - (j1 + back * 0.009), axis=1)
            move += 0.0010 * np.exp(-((r / 0.007) ** 2)) * top
    shell.p = shell.p + n * move[:, None]
    return move


def hands_and_arms(meshes, poses):
    skin = meshes["skin"]
    matrices, joints, labels = load_poses(poses)
    groups = names_of(skin)
    bone = {b.name: np.array(b.head_local) for o in bpy.data.objects if o.type == "ARMATURE" for b in o.data.bones}
    limb = np.array(["lowarm" in g or "uparm" in g or "wrist_twist" in g for g in groups])
    hand = np.array([g.endswith("_wrist") or g[2:].startswith(FINGERS) for g in groups])
    finger = np.array([g[2:].startswith(FINGERS[1:]) for g in groups])

    cloth = KDTree(len(meshes["outfit"].data.vertices))
    for i, v in enumerate(meshes["outfit"].data.vertices):
        cloth.insert(v.co, i)
    cloth.balance()

    def by_sleeve(p):
        """1 for skin at the sleeve, which stays as it is; hands hang beside the trousers and do not count."""
        gap = np.array([cloth.find(Vector(x))[2] for x in p])
        return np.where(np.abs(p[:, 0]) < abs(bone["l_lowarm"][0]), 1 - smoothstep(*SLEEVE_M, gap), 0.0)

    shell = Shell(skin)
    shell.collapse(SHORT_M, shell.w[:, limb].sum(1) > 0.5)
    for _ in range(3):
        elbow = np.minimum(*(np.linalg.norm(shell.p - bone[f"{s}_lowarm"], axis=1) for s in "lr"))
        limit = np.where(elbow < ELBOW_M, ELBOW_EDGE_M, EDGE_M)
        if not shell.refine(np.where((shell.w[:, limb].sum(1) > 0.5) & (by_sleeve(shell.p) < 1), limit, 1.0)):
            break
    shell.even_out(smoothstep(0.5, 0.95, shell.w[:, limb].sum(1)) * (1 - by_sleeve(shell.p)))
    given = shell.w
    for s in "lr":
        hinge(shell, groups, bone, s)

    sleeve = by_sleeve(shell.p)
    shell.w = given * sleeve[:, None] + shell.w * (1 - sleeve[:, None])
    arm = shell.w[:, limb | hand].sum(1) > 0.5
    # The four fingers bend well as they are; the thumb base, the wrist and the elbow do not.
    keep = np.maximum(np.where(arm, sleeve, 1.0), smoothstep(0.1, 0.5, shell.w[:, finger].sum(1)))

    arms = [i for i, g in enumerate(joints) if "arm" in g or g.endswith("_wrist")]
    chosen = varied(matrices[:, arms], POSES, sum(x.startswith("letter") for x in labels))
    m = matrices[chosen][:, [joints.index(g) for g in groups]]
    rest, held = to_gltf(shell.p), np.clip(shell.w[:, hand].sum(1), 0, 1)
    results = [(label, share, fit(rest, shell.tris, shell.w, m, times, pre, keep)) for label, share, times, pre in (("hand", held, 10, 6), ("arm", 1 - held, 16, 6))]
    shell.w = sum(share[:, None] * r[0] for _, share, r in results)
    for label, share, (_, _, (old, new)) in results:
        mine = (share > 0.5)[keep < 0.5]
        print(f"FIT {label}: off by {old[mine].mean() * 1000:.2f} -> {new[mine].mean() * 1000:.2f} mm on average, worst {old[mine].max() * 1000:.1f} -> {new[mine].max() * 1000:.1f} mm")

    lifted = knuckles(shell, bone, groups)
    normal = np.where(arm[:, None], shell.smooth(), shell.n / np.linalg.norm(shell.n, axis=1, keepdims=True))
    shell.write(skin, normal)
    rows = np.where(held > 0.5)[0]
    shade = occlusion(shell.p, normal, shell.tris, rows)
    skin.data.attributes.new("occlusion", "FLOAT", "POINT").data.foreach_set("value", shade.astype(np.float32))
    attach(meshes["nails"], skin)
    print(f"SKIN {len(shell.p)} vertices, {len(shell.tris)} triangles; knuckles up to {lifted.max() * 1000:.1f} mm; occlusion {shade[rows].min():.2f}..1")
