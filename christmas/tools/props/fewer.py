"""Thins a painted mesh out by collapsing edges, cheapest first (quadric error), and never smears one paint into another: lines between paints bend only as much as the shape does.
Blender's own thinning knows nothing of paint. Plain Python, about 3000 collapses a second."""

from __future__ import annotations

import heapq

import numpy as np

Array = np.ndarray


def fewer(v: Array, f: Array, label: Array, target: int, line: float = 4.0, longest: float = 1e9) -> tuple[Array, Array, Array]:
    """Corners, triangles and each one's paint, thinned to `target` triangles. line: how dear it is to move a paint line. longest: no edge grows beyond this."""
    p = v[f]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area, 1e-15)[:, None]
    plane = np.concatenate([n, -np.sum(n * p[:, 0], 1, keepdims=True)], 1)
    q = np.zeros((len(v), 4, 4))
    k = plane[:, :, None] * plane[:, None, :] * area[:, None, None] / 6
    for c in range(3):
        np.add.at(q, f[:, c], k)
    # Edges between two paints (or on a rim): a plane standing on them holds them in place.
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    face = np.tile(np.arange(len(f)), 3)
    key = np.sort(e, 1) @ np.array([len(v), 1])
    order = np.argsort(key, kind="stable")
    ks = key[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    start = np.flatnonzero(first)
    size = np.diff(np.r_[start, len(ks)])
    a, b = order[start], order[np.minimum(start + 1, len(ks) - 1)]
    edge = (size != 2) | (label[face[a]] != label[face[b]])
    for i in (a[edge], b[edge & (size == 2)]):
        u, w = v[e[i, 0]], v[e[i, 1]]
        m = np.cross(w - u, n[face[i]])
        long = np.linalg.norm(m, axis=1, keepdims=True)
        m /= np.maximum(long, 1e-15)
        pl = np.concatenate([m, -np.sum(m * u, 1, keepdims=True)], 1)
        kk = pl[:, :, None] * pl[:, None, :] * (long[:, 0] ** 2 * line)[:, None, None]
        np.add.at(q, e[i, 0], kk)
        np.add.at(q, e[i, 1], kk)
    on_line = np.zeros(len(v), bool)
    on_line[e[a[edge]].ravel()] = True
    borders = {tuple(sorted(x)) for x in e[a[edge]].tolist()}

    pos = [tuple(x) for x in v.tolist()]
    iu = np.triu_indices(4)
    quad = [tuple(x) for x in q[:, iu[0], iu[1]].tolist()]
    tri = [list(x) for x in f.tolist()]
    alive = [True] * len(tri)
    around: list[set[int]] = [set() for _ in pos]
    for i, t in enumerate(tri):
        for c in t:
            around[c].add(i)
    stamp = [0] * len(pos)
    lined = on_line.tolist()
    heap: list[tuple] = []
    limit = longest * longest

    def cost(u: int, w: int) -> None:
        if u > w:
            u, w = w, u
        if lined[u] and lined[w] and (u, w) not in borders:
            return
        xx, xy, xz, xd, yy, yz, yd, zz, zd, dd = map(float.__add__, quad[u], quad[w])
        au, aw = pos[u], pos[w]
        dx, dy, dz = au[0] - aw[0], au[1] - aw[1], au[2] - aw[2]
        long = dx * dx + dy * dy + dz * dz

        def err(x: float, y: float, z: float) -> float:
            return x * (xx * x + 2 * (xy * y + xz * z + xd)) + y * (yy * y + 2 * (yz * z + yd)) + z * (zz * z + 2 * zd) + dd
        mid = ((au[0] + aw[0]) / 2, (au[1] + aw[1]) / 2, (au[2] + aw[2]) / 2)
        if lined[u] and not lined[w]:
            tries = [au]
        elif lined[w] and not lined[u]:
            tries = [aw]
        else:
            tries = [au, aw, mid]
            c0, c1, c2 = yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy
            det = xx * c0 + xy * c1 + xz * c2
            tr = xx + yy + zz
            if abs(det) > 1e-5 * tr * tr * tr:
                x = -(c0 * xd + c1 * yd + c2 * zd) / det
                y = -(c1 * xd + (xx * zz - xz * xz) * yd + (xy * xz - xx * yz) * zd) / det
                z = -(c2 * xd + (xy * xz - xx * yz) * yd + (xx * yy - xy * xy) * zd) / det
                if (x - mid[0]) ** 2 + (y - mid[1]) ** 2 + (z - mid[2]) ** 2 < long:
                    tries.append((x, y, z))
        best, at = min((err(*t), t) for t in tries)
        # A little for length, so flat places come out in even triangles.
        heapq.heappush(heap, (max(best, 0.0) + 1e-7 * long * (1 + 0.02 * long / 1e-3), u, w, stamp[u], stamp[w], at))

    seen = set()
    for t in tri:
        for i in range(3):
            u, w = t[i], t[(i + 1) % 3]
            if u > w:
                u, w = w, u
            if (u, w) not in seen:
                seen.add((u, w))
                cost(u, w)
    count = len(tri)
    while heap and count > target:
        _, u, w, su, sw, at = heapq.heappop(heap)
        if stamp[u] != su or stamp[w] != sw or not around[u] or not around[w]:
            continue
        both = around[u] & around[w]
        ring_u, ring_w = {c for i in around[u] for c in tri[i]}, {c for i in around[w] for c in tri[i]}
        if len((ring_u & ring_w) - {u, w}) != len(both) or not both:
            continue
        # A paint line must stay one line: its ends may not grow a third arm.
        if lined[u] and lined[w] and any(lined[c] and ((min(c, u), max(c, u)) in borders) and ((min(c, w), max(c, w)) in borders) for c in (ring_u & ring_w) - {u, w}):
            continue
        ok = True
        ax, ay, az = at
        if longest < 1e8 and any((pos[c][0] - ax) ** 2 + (pos[c][1] - ay) ** 2 + (pos[c][2] - az) ** 2 > limit for c in (ring_u | ring_w) - {u, w}):
            continue
        for s in (u, w):
            for i in around[s] - both:
                t = tri[i]
                j = t.index(s)
                b, c, o = pos[t[(j + 1) % 3]], pos[t[(j + 2) % 3]], pos[s]
                e1, e2 = (c[0] - b[0], c[1] - b[1], c[2] - b[2]), (o[0] - b[0], o[1] - b[1], o[2] - b[2])
                e3 = (ax - b[0], ay - b[1], az - b[2])
                n0 = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
                n1 = (e1[1] * e3[2] - e1[2] * e3[1], e1[2] * e3[0] - e1[0] * e3[2], e1[0] * e3[1] - e1[1] * e3[0])
                d = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]
                l0, l1 = n0[0] ** 2 + n0[1] ** 2 + n0[2] ** 2, n1[0] ** 2 + n1[1] ** 2 + n1[2] ** 2
                if d <= 0 or d * d < 0.2 * l0 * l1:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        for i in both:
            alive[i] = False
            for c in tri[i]:
                around[c].discard(i)
        count -= len(both)
        for i in around[w]:
            t = tri[i]
            t[t.index(w)] = u
        around[u] |= around[w]
        around[w] = set()
        for c in ring_w:
            if c != u and (min(c, w), max(c, w)) in borders:
                borders.discard((min(c, w), max(c, w)))
                borders.add((min(c, u), max(c, u)))
        borders.discard((min(u, w), max(u, w)))
        lined[u] = lined[u] or lined[w]
        pos[u], quad[u] = at, tuple(map(float.__add__, quad[u], quad[w]))
        stamp[u] += 1
        stamp[w] += 1
        for c in {c for i in around[u] for c in tri[i]} - {u}:
            cost(u, c)
    keep = np.array(alive)
    g = np.array(tri)[keep]
    used, g = np.unique(g, return_inverse=True)
    return np.array(pos)[used], g.reshape(-1, 3), label[keep]
