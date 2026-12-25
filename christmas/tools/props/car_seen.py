"""Leaves out what nobody can see: backs of seats against the doors, metal under the snow, whatever lies behind something else from every place one can stand. That was a fifth of a car's faces."""

from __future__ import annotations

from mathutils import Vector
from mathutils.bvhtree import BVHTree
from shape import Array, Fine, np


def eyes(half: tuple[float, float], far: bool) -> Array:
    """Where a camera can be, in the kit's axes: all round, close by and further off, on the car's own level, below it and up a slope."""
    out = []
    for away, high, many in ((9.0, 1.6, 20), (14.0, 3.0, 14), (14.0, 0.7, 14)) if far else ((0.30, 1.62, 36), (0.30, 1.32, 36), (0.45, 1.05, 24), (0.7, 1.45, 30), (1.3, 1.62, 30), (1.3, 2.1, 20), (3.5, 1.62, 26), (3.5, 0.9, 20), (9.0, 1.7, 20), (9.0, 3.2, 14), (1.0, 1.1, 24)):
        t = (np.arange(many) + 0.37 * high) / many * 2 * np.pi
        c, s = np.cos(t), np.sin(t)
        # Round a box, not a circle: always as far from the metal.
        k = lambda v: np.sign(v) * np.abs(v) ** 0.5
        out.append(np.stack([k(c) * half[0] + c * away, k(s) * half[1] + s * away, np.full(many, high)], -1))
    return np.vstack(out)


def unseen(m: Fine, half: tuple[float, float], far: bool = False, always: tuple[str, ...] = ("snow",), within: tuple[tuple[float, float], ...] = (), held: tuple[tuple[int, int], ...] = ()) -> int:
    """Takes out of the mesh every face that is seen from nowhere; returns how many triangles that were. Snow stays whole: the page reads from it where its rims are.
    within: places inside its outline where one can stand. held: from, to: faces that stay whatever happens, so that no odd corner to look from finds a hole."""
    v = np.vstack(m.verts)
    # Snow hides nothing near its rims: there the page breaks it up into grains, and what lies under it shows between them.
    snow = [i for i, x in enumerate(m.mats) if x == "snow"]
    kept = {i: m.tints[i] for i in snow}
    m.rims()
    thin = {i for i in snow if np.min(m.tints[i][:, 2]) < 0.49}
    for i, t in kept.items():
        m.tints[i] = t
    tree = BVHTree.FromPolygons([tuple(p) for p in v.tolist()], [list(f) for i, f in enumerate(m.faces) if i not in thin], epsilon=0.0)
    e = np.vstack([eyes(half, far), *(np.array([(x, y, z)]) for x, y in within for z in (1.2, 1.62))])
    rng = np.random.default_rng(1)
    e = e[rng.permutation(len(e))]
    looks = [Vector(p) for p in e.tolist()]
    keep = []
    before = m.triangles
    last = 0
    for i, f in enumerate(m.faces):
        if m.mats[i] in always or any(a <= i < b for a, b in held):
            keep.append(i)
            continue
        p = v[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0]) if len(f) == 3 else np.cross(p[2] - p[0], p[3] - p[1])
        long = np.linalg.norm(n)
        if long < 1e-12:
            continue
        n = n / long
        mid = p.mean(0)
        # Looked for at more places the larger it is: every four centimetres or so, and close to each corner.
        spots = [mid, *(mid * 0.06 + q * 0.94 for q in p[:8])]
        for k in range(1, min(len(p), 8) - 1):
            q, a, b = p[0], p[k] - p[0], p[k + 1] - p[0]
            many = min(6, int(np.sqrt(np.linalg.norm(np.cross(a, b))) / 0.035) + 1)
            spots += [q + a * ((g + 0.5) / many) * (1 - (h + 0.5) / many) + b * ((h + 0.5) / many) for g in range(many) for h in range(many)] if many > 1 else []
        front = np.flatnonzero((e - mid) @ n > 1e-4)
        # Whoever saw the face before this one most likely sees this one too.
        order = np.r_[last, front] if last in front else front
        # Of a large face each spot is looked for from some of the places only, every time others: together that is every place many times over.
        some = max(1, len(spots) * len(order) // 3000)
        found = False
        for i_, s in enumerate(spots):
            o = Vector((s + n * 0.0006).tolist())
            for k in order[i_ % some :: some]:
                d = looks[k] - o
                reach = d.length
                if tree.ray_cast(o, d, reach)[0] is None:
                    found, last = True, k
                    break
            if found:
                break
        if found:
            keep.append(i)
    used, new = np.unique(np.concatenate([m.faces[i] for i in keep]), return_inverse=True)
    at, faces = 0, []
    for i in keep:
        k = len(m.faces[i])
        faces.append(tuple(int(q) for q in new[at : at + k]))
        at += k
    m.faces, m.verts, m.count = faces, [v[used]], len(used)
    for name in ("uvs", "mats", "tints", "smooth", "normals"):
        old = getattr(m, name)
        setattr(m, name, [old[i] for i in keep])
    return before - m.triangles
