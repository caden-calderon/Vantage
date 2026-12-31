"""Trees indoors, garlands and wreaths, of cards that carry a picture of a real spray (`sprig`). The page draws only the front of a face, so every card is turned to whoever stands at the window,
and has two faces where it could be seen edge-on. Bulbs, tinsel and ornaments hang outside the needles, where they shine."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import clay
from kit import BULB, Asset, Mesh, Tint, srgb
from prints import SNAPS_SCHOOL
from prints import hang as picture
from things import at, ball, dim, globe, glow, rounded, slab, star, star_points, sugar

GOLDEN = math.pi * (3 - math.sqrt(5))
LIGHTS = {
    "multi": ("red", "green", "amber", "blue", "white", "pink"),
    "warm": ("white",),
    "red": ("red", "white"),
    "blue": ("blue", "blue", "green"),
    "amber": ("amber", "orange", "white"),
}


SPRAYS = {"small": (0.29, 0.71, 0.73, 0.94), "middle": (0.075, 0.895, 0.39, 0.69), "large": (0.04, 0.93, 0.02, 0.36)}
"""Where each lies in the picture: u from tip to stem, v from edge to edge."""


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def spray(p: Mesh, root: np.ndarray, way: np.ndarray, long: float, tint: Tint, eye: np.ndarray, kind: str = "middle", droop: float = 0.15, roll: float = 0.0, fat: float = 1.25, bends: int = 2, both: bool | None = None,
          deep: float = 0.55, flip: bool = False, ground: float = -9) -> np.ndarray:
    """One twig from its root along `way`, sinking by droop times its length at the tip. eye: the point it turns its face to, roll: radians off that. both: two faces; None: only where it is seen nearly
    edge-on. deep: how dark it is at the stem. ground: nothing hangs lower. Gives back its tip."""
    way = unit(np.asarray(way, float))
    u0, u1, v0, v1 = SPRAYS[kind]
    s = np.linspace(0, 1, bends + 1)
    line = root + np.outer(s * long, way) - np.outer(s**2 * droop * long, (0, 0, 1.0))
    look = unit(eye - line.mean(0))
    n = look - way * float(look @ way)
    n = unit(n if np.linalg.norm(n) > 0.05 else np.array([0, 0, 1.0]) - way * way[2])
    side = np.cross(way, n)
    n, side = n * math.cos(roll) + side * math.sin(roll), side * math.cos(roll) - n * math.sin(roll)
    half = long * (v1 - v0) / (u1 - u0) * fat / 2
    v = np.vstack([line - side * half, line + side * half])
    v[:, 2] = np.maximum(v[:, 2], ground)
    lo, hi = (v1, v0) if flip else (v0, v1)
    u = u1 + (u0 - u1) * s
    uv = np.vstack([np.c_[u, np.full(len(s), lo)], np.c_[u, np.full(len(s), hi)]])
    k = bends + 1
    faces = [(i, i + 1, k + i + 1, k + i) for i in range(bends)]
    shade = np.array([dim(tint, deep + (1 - deep) * t) for t in s])
    front = float(np.cross(way, side) @ look)
    if front < 0:
        faces = [q[::-1] for q in faces]
    if both or (both is None and abs(front) < 0.45):
        faces = faces + [q[::-1] for q in faces]
    p.add(v, faces, "sprig", np.vstack([shade, shade]), uv, smooth=True)
    return line[-1]


def stain(p: Mesh, first: int, bulbs: Sequence[dict], reach: float = 0.1) -> None:
    """The needles round a coloured bulb take its colour, more than a picture of light so coarse can show: tints of the sprays built since `first`, by how near each corner is to a bulb that burns."""
    lit = [b for b in bulbs if not b["dead"]]
    rows = [i for i in range(first, len(p.faces)) if p.mats[i] == "sprig"]
    if not lit or not rows:
        return
    at_ = np.array([b["at"] for b in lit])
    dye = np.array([BULB[b["color"]][0] for b in lit]) ** 0.6
    much = np.array([1.0 if b["kind"] in ("c7", "c9") else 0.6 for b in lit])
    every, where = np.vstack(p.verts), np.array([k for i in rows for k in p.faces[i]])
    d2 = ((every[where][:, None] - at_[None]) ** 2).sum(-1)
    w = much * np.exp(-d2 / (reach * 0.55) ** 2)
    k = np.clip(w.sum(1), 0, 1)
    hue = (w @ dye) / np.maximum(w.sum(1), 1e-9)[:, None]
    j = 0
    for i in rows:
        n = len(p.faces[i])
        t = np.array(p.tints[i], float)
        q, c = k[j : j + n, None], hue[j : j + n]
        bright = t[:, :3].max(1, keepdims=True)
        t[:, :3] = np.clip(t[:, :3] * (1 - 0.6 * q) + bright * c * q * 1.15, 0, 1)
        p.tints[i] = t
        j += n


TWIGS = ((0.70, 0.845, 0.285, 0.838, 0.105), (0.52, 0.535, 0.07, 0.585, 0.105), (0.70, 0.845, 0.285, 0.838, 0.105), (0.93, 0.205, 0.5, 0.2, 0.088))
"""Where in the picture of sprays a short needled twig can be had: seen a hand long, the side shoots of a spray are its needles, and they end by themselves and not at a cut. Foot (u, v), tip (u, v), half its width.
The last is cut from the middle of a spray, and has to be drawn to a point."""


class Fir:
    """The growth of a fir: branches in whorls round a trunk, each a line that sinks and turns up at its tip, needled twigs along its outer half on both sides, and at the top a leader with a few short ones round it.
    It is laid out first and drawn last, so that what hangs in it can find a twig to hang from and pull it down. Frame of the tree: z 0 the foot of its lowest boughs, body its height."""

    def __init__(self, seed: int, body: float, reach: Callable[[float], float], many: int, view: np.ndarray, whole: bool, lights: np.ndarray) -> None:
        self.rng = rng = np.random.default_rng(seed)
        self.body, self.whole, self.view, self.reach = body, whole, view, reach
        self.scale = k = float(np.clip(body / 1.8, 0.5, 1.0)) * (1.0 if whole else 1.22)
        self.roots: list[np.ndarray] = []  # of every twig
        self.ways: list[np.ndarray] = []
        self.longs: list[float] = []
        self.tones: list[float] = []
        self.of: list[tuple[int, float]] = []  # which branch, how far along it
        self.kinds: list[int] = []  # 0 a side twig, 1 the end of a branch
        self.lines: list[np.ndarray] = []  # the branches
        self.shade: list[float] = []
        floors = max(5, round(body / (0.165 if whole else 0.19)))
        levels = [1 - (1 - (i + 0.35) / floors) ** 0.93 for i in range(floors)]
        weight = np.array([float(reach(s)) + 0.1 for s in levels])
        each = np.maximum(3, np.round(weight / weight.sum() * many * 0.7)).astype(int)
        spots = [(s + float(rng.normal(0, 0.011)), 2 * math.pi * (i + float(rng.uniform(-0.26, 0.26))) / n + j * 1.9, 1.0) for j, (s, n) in enumerate(zip(levels, each)) for i in range(n)]
        spots += [(1 - math.sqrt(1 - 0.94 * (i + 0.5) / (many * 0.3)), i * GOLDEN + 0.8, 0.88) for i in range(round(many * 0.3))]  # and weaker ones between the whorls
        # Two thin places, where fewest lights would hang in the air.
        tries = [(float(rng.uniform(0.2, 0.68)), math.atan2(view[1], view[0]) + float(rng.uniform(-1.2, 1.2))) for _ in range(24)]
        where = lambda s, a: np.array([float(reach(s)) * math.cos(a), float(reach(s)) * math.sin(a), s * body])
        tries.sort(key=lambda q: -float(np.sort(np.linalg.norm(lights - where(*q), axis=1))[:3].mean()) if len(lights) else 0.0)
        gaps = tries[:1] + [q for q in tries[1:] if abs(q[0] - tries[0][0]) > 0.15][:1]
        for s, ang, strong in spots:
            s = float(np.clip(s, 0.0, 0.965))
            out = np.array([math.cos(ang), math.sin(ang), 0.0])
            facing = float(out @ view)
            if not whole and facing < -0.22 and s < 0.85:
                continue
            big = float(reach(s)) * strong * float(rng.uniform(0.86, 1.05)) * (1 + 0.05 * math.sin(2 * ang + 1.1) + 0.04 * math.sin(5 * ang + s * 9)) * (1 - 0.27 * float(np.clip((-facing - 0.3) / 0.7, 0, 1)) ** 0.7)
            if any(abs(s - g) < 0.055 and abs((ang - b + math.pi) % (2 * math.pi) - math.pi) < 0.3 for g, b in gaps):
                big *= 0.68
            self.branch(s, out, big)
        # Above, where the boughs are short, young twigs stand close about the trunk itself.
        for i in range(round((46 if whole else 20) * (0.6 + 0.4 * k))):
            u, a = 0.5 + 0.43 * (i + 0.5) / (46 if whole else 20), i * GOLDEN + 0.3
            out = np.array([math.cos(a), math.sin(a), 0.0])
            if whole or out @ view > -0.2:
                self.twig(out * 0.006 + (0, 0, u * body), out + (0, 0, float(rng.uniform(0.35, 0.9))), float(np.clip(0.75 * float(reach(u)), 0.07 * k, 0.15 * k)) * float(rng.uniform(0.9, 1.15)), 0.85, -1, 1.0, 0)
        # The leader and the shoots about it: the same twigs, standing up.
        for i in range(11):
            a, z = i * GOLDEN, body * (0.985 - 0.016 * i)
            tilt = 0.32 + 0.075 * i
            self.twig(np.array([0.004 * math.cos(a), 0.004 * math.sin(a), z - 0.05 * k]), unit(np.array([math.cos(a) * tilt, math.sin(a) * tilt, 1.0])), (0.085 + 0.004 * i) * k, 1.05, -1, 1.0, 0)
        for i in range(2):
            self.twig(np.array([0, 0, body - (0.1 + 0.09 * i) * k]), np.array([0.02, 0.01 * i, 1.0]), 0.15 * k, 1.1, -1, 1.0, 1)

    def twig(self, root: np.ndarray, way: np.ndarray, long: float, tone: float, branch: int, t: float, kind: int) -> None:
        self.roots.append(np.asarray(root, float)), self.ways.append(unit(np.asarray(way, float))), self.longs.append(long), self.tones.append(tone), self.of.append((branch, t)), self.kinds.append(kind)

    def branch(self, s: float, out: np.ndarray, big: float) -> None:
        rng, k = self.rng, self.scale
        rise, bend = np.interp(s, [0, 0.35, 0.7, 1.0], [0.12, 0.3, 0.55, 1.15]), np.interp(s, [0, 0.35, 0.7, 1.0], [-0.42, -0.36, -0.2, 0.0])
        rise += float(rng.uniform(-0.1, 0.1))
        end = s * self.body + 0.045
        foot = min(end - big * (rise + bend), self.body * 0.985)
        t = np.linspace(0, 1, 9)
        side = np.cross((0, 0, 1.0), out)
        sway = float(rng.uniform(-0.09, 0.09))
        up = foot + (end - foot) * (rise * t + bend * t**2) / (rise + bend) if abs(rise + bend) > 0.03 else foot + big * (rise * t + bend * t**2)
        line = np.outer(t * big, out) + np.outer(sway * big * t**2, side) + np.c_[t * 0, t * 0, up + 0.05 * k * np.clip(t - 0.72, 0, 1) ** 1.5 * 6 * (s < 0.75)]
        line[:, 2] = np.maximum(line[:, 2], -0.07)
        n = len(self.lines)
        self.lines.append(line)
        tone = float(rng.uniform(0.82, 1.14))
        self.shade.append(tone)
        point = lambda q: np.array([np.interp(q, t, line[:, i]) for i in range(3)])
        gap = 0.068 * k / big
        q = max(0.3, 1 - 0.46 / big) if self.whole else max(0.36, 1 - 0.4 / big)
        turn = 1 if rng.random() < 0.5 else -1
        while q < 0.965:
            c, d = point(q), unit(point(min(1, q + 0.06)) - point(q - 0.06))
            across = unit(np.cross((0, 0, 1.0), d))
            open_ = math.radians(float(rng.uniform(38, 58)))
            way = d * math.cos(open_) + across * turn * math.sin(open_) + np.array([0, 0, float(rng.uniform(0.02, 0.42))])
            long = float(np.clip(0.07 * k + 0.6 * (1 - q) * big, 0.07 * k, 0.175 * k)) * float(rng.uniform(0.85, 1.18))
            deep = 0.78 + 0.22 * (q - 0.3) / 0.7
            self.twig(c, way, long, tone * deep, n, q, 0)
            if long > 0.14 * k and self.whole:  # the longer ones fork again
                w = unit(way)
                self.twig(c + w * long * 0.42, w * 0.75 + d * 0.8 + (0, 0, 0.12), long * 0.55, tone * deep * 1.06, n, q, 0)
            turn = -turn
            q += gap * float(rng.uniform(0.8, 1.2))
        d = unit(line[-1] - line[-2])
        self.twig(line[-1] - d * 0.03 * k, d + (0, 0, 0.12), 0.105 * k * float(rng.uniform(0.9, 1.2)), tone * 1.08, n, 1.0, 1)

    def tips(self) -> np.ndarray:
        return np.array(self.roots) + np.array(self.ways) * np.array(self.longs)[:, None]

    def pull(self, i: int, much: float) -> None:
        """Something hangs on twig i: its branch gives way, most at its end, and the twig a little more."""
        n, t = self.of[i]
        if n >= 0:
            self.lines[n][:, 2] -= much * np.linspace(0, 1, 9) ** 2 / max(t, 0.3) ** 2
            for j, (m, q) in enumerate(self.of):
                if m == n:
                    self.roots[j] = self.roots[j] - (0, 0, much * (q / max(t, 0.3)) ** 2)
        self.ways[i] = unit(self.ways[i] - (0, 0, 0.8 * much / max(self.longs[i], 0.05)))

    def hold(self, q: np.ndarray, near: float = 0.05) -> None:
        """Sees to it that a light at q sits on a twig, growing one from the nearest branch if there is none."""
        if float(np.linalg.norm(self.tips() - q, axis=1).min()) < near:
            return
        c = np.array([line[j] for line in self.lines for j in (5, 6, 7, 8)])
        far = np.linalg.norm(c - q, axis=1) + 0.6 * np.maximum(c[:, 2] - q[2], 0)
        j = int(np.argmin(far))
        root, way = c[j], q - c[j]
        long = float(np.linalg.norm(way))
        most = 0.19 * self.scale
        if long > most:  # it comes out of the green from further in
            root, long = q - way / long * most, most
        self.twig(root, way, max(long, 0.06), 1.0, j // 4, 0.9, 0)

    def near(self, q: np.ndarray, along: float) -> tuple[int, np.ndarray]:
        """The twig that passes nearest to q at so much of its length, and where that is."""
        c = np.array(self.roots) + np.array(self.ways) * np.array(self.longs)[:, None] * along
        i = int(np.argmin(np.linalg.norm(c - q, axis=1)))
        return i, c[i]

    def drape(self, path: np.ndarray, wanted: np.ndarray) -> np.ndarray:
        """A rope wound along the path, laid on the twigs by hand: over the end of one every two hands' breadths, and hanging from it to the next in front of what lies between."""
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        c = np.array(self.roots) + np.array(self.ways) * np.array(self.longs)[:, None] * 0.72
        ends = self.tips()
        rad, ang, high = np.hypot(ends[:, 0], ends[:, 1]), np.arctan2(ends[:, 1], ends[:, 0]), ends[:, 2]
        held, at_ = [], []
        for x in np.arange(0, run[-1], 0.33 * self.scale):
            j = int(np.searchsorted(run, x).clip(0, len(path) - 1))
            if not wanted[j]:
                continue
            q = path[j]
            i = int(np.argmin(np.linalg.norm((c - q) * (1, 1, 2.0), axis=1) - 0.5 * np.hypot(c[:, 0], c[:, 1]) + 9 * (np.abs(c[:, 2] - q[2]) > 0.05) + 9 * (np.hypot(c[:, 0], c[:, 1]) > np.hypot(q[0], q[1]) + 0.04)))
            if np.linalg.norm(c[i] - q) < 0.17:
                held.append(c[i] + (0, 0, 0.012)), at_.append(j)
        if len(held) < 3:
            return path
        turn = np.unwrap([math.atan2(q[1], q[0]) for q in held])
        x = run[at_]
        a = np.interp(run, x, turn)
        r_ = np.interp(run, x, np.hypot(*np.array(held)[:, :2].T))
        z = np.interp(run, x, np.array(held)[:, 2])
        k = np.searchsorted(x, run, side="right").clip(1, len(x) - 1)
        u = ((run - x[k - 1]) / np.maximum(x[k] - x[k - 1], 1e-6)).clip(0, 1)
        dip = 4 * u * (1 - u)
        z -= 0.05 * self.scale * dip
        for i in range(len(run)):  # never through the green
            by = (np.abs((ang - a[i] + math.pi) % (2 * math.pi) - math.pi) * rad < 0.07) & (np.abs(high - z[i]) < 0.055)
            if by.any():
                r_[i] = max(r_[i], (float(rad[by].max()) - 0.012) * dip[i] ** 0.5 + r_[i] * (1 - dip[i] ** 0.5))
        for _ in range(3):
            r_[1:-1] = (r_[:-2] + 2 * r_[1:-1] + r_[2:]) / 4
            z[1:-1] = (z[:-2] + 2 * z[1:-1] + z[2:]) / 4
        return np.c_[r_ * np.cos(a), r_ * np.sin(a), z]

    def draw(self, p: Mesh, green: Tint, ground: float) -> None:
        rng, k, view = self.rng, self.scale, self.view
        g = np.array(green[:3])
        for root, way, long, tone, kind in zip(self.roots, self.ways, self.longs, self.tones, self.kinds):
            c = root + way * long * 0.6
            out = np.array([c[0], c[1], 0.0])
            out = out / max(np.linalg.norm(out), 1e-6)
            if self.whole:  # it is walked round: each shows its face outward and up, to whoever stands before that side of the tree
                look = unit(out + (0, 0, 0.55) + rng.normal(0, 0.35, 3))
            else:
                look = unit(view * 2.7 + (0, 0, 1.0 * k) - c + rng.normal(0, 0.55, 3))
            n = look - way * float(look @ way)
            if np.linalg.norm(n) < 0.12:
                n = np.cross(way, (0, 0, 1.0)) + (0, 0, 1e-3)
            n = unit(n)
            hue = np.array([float(rng.uniform(0.82, 1.2)), 1.0, float(rng.uniform(0.8, 1.15))])
            which = int(rng.integers(len(TWIGS)))
            u0, v0, u1, v1, half = TWIGS[which]
            half_ = half if rng.random() < 0.5 else -half  # as often the other way up
            wide = long * half / abs(u1 - u0) * float(rng.uniform(0.85, 1.1))
            for turn in (0.0, math.pi / 2) if kind and (self.whole or c @ view > 0) else (0.0,):  # a branch's end is round, seen from any side
                nn = n * math.cos(turn) + np.cross(way, n) * math.sin(turn)
                side = np.cross(way, nn)
                curl = np.array([0, 0, 0.1 * long]) if way[2] < 0.7 else 0 * way
                foot, end = root, root + way * long + curl
                mid = root + way * long * 0.66 + curl * 0.3
                pointed = which == 3
                corners = [(0, -1), (0, 1), (0.66, -1), (0.66, 1), (1, 0)] if pointed else [(0, -1), (0, 1), (1, -1), (1, 1)]
                at_ = {0: foot, 0.66: mid, 1: end}
                v = np.array([at_[m] + side * wide * q for m, q in corners])
                uv = np.array([(u0 + (u1 - u0) * m, v0 + (v1 - v0) * m + q * half_) for m, q in corners])
                f = [(0, 2, 3, 1), (2, 4, 3)] if pointed else [(0, 2, 3, 1)]
                v[:, 2] = np.maximum(v[:, 2], ground)
                light_ = {0: np.array((0.72, 0.72, 0.7)), 0.66: np.array((1.12, 1.05, 1.0)), 1: np.array((1.5, 1.28, 1.1))}
                dye = np.array([g * hue * tone * light_[m] for m, _ in corners])
                if np.cross(v[2] - v[0], v[3] - v[0]) @ nn < 0:
                    f = [q[::-1] for q in f]
                if turn or (self.whole and rng.random() < (0.05 if root[2] < 0.5 * self.body else 0.55)):  # above there is little behind it to fill the gaps
                    f = f + [q[::-1] for q in f]
                p.add(v, f, "sprig", np.c_[np.clip(dye, 0, 1), np.zeros(len(v))], uv, smooth=True)
        # Wood: the trunk, seen low down and here and there between the whorls, and the bare inner part of the stronger branches.
        p.tube([(0, 0, -0.06), (0.004, 0.003, self.body * 0.4), (-0.003, 0, self.body * 0.75), (0, 0, self.body * 0.985)], [0.031 * k + 0.004, 0.024 * k, 0.014 * k, 0.005], "bark_spruce", 12 if self.whole else 9, (0.5, 0.46, 0.42, 0), caps=False)
        for i, (line, tone) in enumerate(zip(self.lines, self.shade)):
            if self.whole and i % 5 < 2 and line[-1][2] < self.body * 0.8:
                p.tube([line[0], line[5]], [0.0085, 0.004], "bark_spruce", 4, (0.42, 0.38, 0.34, 0), caps=False)
            # Old needles close to the trunk, broad and in shade: the green one looks into.
            for q, (j0, j1) in enumerate(((1, 6),)):
                d = line[j1] - line[j0]
                far = float(np.linalg.norm(d))
                way = unit(unit(d) + np.array([0, 0, 0.25 if q else -0.35]) + rng.normal(0, 0.16, 3))
                out = unit(np.array([line[-1][0], line[-1][1], 0.0]) + 1e-9)
                spray(p, line[j0], way, max(far * 1.15, 0.12 * k), dim((*(g * (1.0, 0.9, 0.9)), 0), 1.0 * tone), (out if self.whole else view) * 3 + line[j1] + (0, 0, 1.0), "middle" if far > 0.2 else "small", 0.1, float(rng.uniform(-0.5, 0.5)), 1.7, 1, None, 0.75, bool(i % 2), ground)


def frond(p: Mesh, root: np.ndarray, way: np.ndarray, long: float, wide: float, tint: Tint, eye: np.ndarray, sag: float = 0.12, teeth: int = 5, deep: float = 0.62) -> None:
    """A strip of cut foil, for the aluminium tree: a saw-edged leaf folded a little along its middle, turned to the eye."""
    way = unit(way)
    look = unit(eye - root)
    side = unit(np.cross(way, look) + np.cross(way, (0, 0, 0.7)))
    up = np.cross(side, way)
    s = np.linspace(0, 1, teeth + 1)
    spine = root + np.outer(s * long, way) - np.outer(s**2 * sag * long, (0, 0, 1.0))
    v, t = [*spine], [dim(tint, deep + (1 - deep) * k**1.1) for k in s]
    faces = []
    for i in range(teeth):
        reach = wide / 2 * (1 - 0.55 * s[i]) * (0.75 if i == 0 else 1)
        for sign in (-1, 1):
            tip = spine[i] * 0.35 + spine[i + 1] * 0.65 + way * long * 0.13 + side * sign * reach - up * reach * 0.28
            faces.append((i, len(v), i + 1) if sign < 0 else (i, i + 1, len(v)))
            v.append(tip)
            t.append(dim(tint, 0.75 + 0.55 * s[i]))
    q0 = np.array(v)[list(faces[2])]
    front = float(unit(np.cross(q0[1] - q0[0], q0[2] - q0[0])) @ look)
    if front < 0:
        faces = [q[::-1] for q in faces]
    if abs(front) < 0.6:
        faces += [q[::-1] for q in faces]
    p.add(np.array(v), faces, "tinsel", np.array(t), smooth=True)


def pompom(p: Mesh, c: np.ndarray, way: np.ndarray, r: float, tint: Tint, eye: np.ndarray, n: int = 11, turn: float = 0.0) -> None:
    """The end of a branch of the aluminium tree: cut foil that bursts open round its tip like a flower of blades, some in the light and some not. Its face is toward the eye."""
    look = unit(eye - c)
    axis = unit(look * 0.75 + unit(way) * 0.45)
    side = unit(np.cross(axis, (0.1, 0.2, 1.0)))
    up = np.cross(axis, side)
    if np.cross(side, up) @ axis < 0:
        up = -up
    a = turn + np.arange(n) / n * 2 * math.pi
    long = r * (0.72 + 0.28 * np.sin(a * 5 + turn * 7))
    half = 2.1 / n
    v, t, f = [], [], []
    for i in range(n):
        ray = lambda q: side * math.cos(q) + up * math.sin(q)
        tone = (1.25, 0.55, 0.9)[i % 3]
        v += [c + ray(a[i] - half) * r * 0.2, c + ray(a[i]) * long[i] - axis * r * (0.42 if i % 2 else 0.12), c + ray(a[i] + half) * r * 0.2]
        t += [dim(tint, tone * 0.55), dim(tint, tone), dim(tint, tone * 0.7)]
        f.append((3 * i, 3 * i + 1, 3 * i + 2))
    p.add(np.array(v), f, "tinsel", np.array(t))


def soft(outline: Sequence[tuple[float, float]], fine: int = 3) -> list[tuple[float, float]]:
    """A closed outline without its corners."""
    q = np.asarray(outline, float)
    out = []
    for i in range(len(q)):
        a, b, c, d = (q[(i + k) % len(q)] for k in (-1, 0, 1, 2))
        for u in np.arange(fine) / fine:
            spline = 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u**3)
            out.append(tuple(0.75 * spline + 0.25 * (b * (1 - u) + c * u)))
    return out


def stick(p: Mesh, half: float, wide: float, middle: tuple[float, float, float], hue: str) -> None:
    """A flat stick of wood lying across, round at both its ends."""
    t = np.linspace(-math.pi / 2, math.pi / 2, 4)
    ends = [(half - wide + wide * math.cos(x), wide * math.sin(x)) for x in t] + [(-half + wide - wide * math.cos(x), -wide * math.sin(x)) for x in t]
    with at(p, middle):
        slab(p, ends, 0.0018, "paint", srgb(hue))


def tree(a: Asset, room: str, rng: np.random.Generator, h: float = 2.05, r: float = 0.68, green: Tint = (0.62, 1.0, 0.66, 0), mat: str = "sprig", fronds: int = 118, lights: str = "multi", minis: int = 52, c7: int = 26,
         balls: int = 56, tinsel: int = 4, top: str = "star", lean: float = 1.6, seen: float = -90, stand: float = 0.13, strands: int = 0, skirt: str = "#8c1c20", dyes: Sequence[str] | None = None,
         odd: bool = True, string: int = 60, whole: bool = False, rope: str = "tinsel") -> None:
    """At the origin, h high over the floor with its topper. seen: direction (degrees) the viewer is in; its far side is left bare. tinsel: turns of garland. strands: hanging foil icicles.
    lean: degrees off plumb, for no one ever got it straight. top: star, angel, or none. fronds: how thick it is. minis, c7: lights that can be seen.
    rope: what the garland is of: tinsel, or paper (rings of coloured paper, and every other turn popcorn on a thread).
    whole: one walks round it: green on every side, and half as many lights again at its back (strings string + 2 and + 3). The aluminium one (mat tinsel) has boughs of its own."""
    p, first, burning = a.near, len(a.near.faces), len(a.bulbs)
    view = np.array([math.cos(math.radians(seen)), math.sin(math.radians(seen)), 0])
    body = h - stand - 0.17
    if skirt:
        k = 20  # it lies in soft folds, and its fur edge is thick
        an = np.arange(k) / k * 2 * math.pi
        wave = np.sin(an * 7 + 1) + 0.6 * np.sin(an * 4 + 2)
        rad = r * 0.72 * (1 + 0.03 * wave)
        ring = np.c_[rad * np.cos(an), rad * np.sin(an), 0.014 + 0.007 * wave]
        half = np.c_[ring[:, :2] * 0.5, 0.045 + 0.012 * wave]
        t = srgb(skirt, "cloth_plain")
        dye_ = np.vstack([np.outer(1 + 0.12 * wave, t[:3]), np.outer(0.85 + 0.12 * wave, t[:3]), [np.array(t[:3]) * 0.5]])
        p.add(np.vstack([ring, half, (0, 0, 0.075)]), [*((i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)), *((k + i, k + (i + 1) % k, 2 * k) for i in range(k))], "cloth_plain", np.c_[np.clip(dye_, 0, 1), np.zeros(2 * k + 1)], smooth=True)
        rim_ = [ring * [s_, s_, 1] + [0, 0, z_] for s_, z_ in ((0.985, 0.004), (1.03, 0.018), (1.085, 0.0))]
        rim_[-1][:, 2] = 0.002
        p.add(np.vstack(rim_), [((j + 1) * k + i, (j + 1) * k + (i + 1) % k, j * k + (i + 1) % k, j * k + i) for j in range(2) for i in range(k)], "wool", (0.9, 0.87, 0.8, 0), smooth=True)
    tin, m = srgb("#1f4a2c", "metal"), 16 if whole else 12
    p.lathe([(0.13, 0.0), (0.133, 0.009), (0.108, 0.026), (0.062, 0.043), (0.046, 0.062), (0.0445, stand - 0.01), (0.0475, stand + 0.004), (0.043, stand + 0.006)], "metal", m, tint=tin)
    if whole:  # a tin stand; three screws with wings hold the trunk in it
        p.lathe([(0.043, stand + 0.006), (0.041, stand - 0.02), (0.0005, stand - 0.021)], "metal", m, tint=dim(tin, 0.4))
        for i in range(3):
            with at(p, (0, 0, stand - 0.016), 120 * i + 25), at(p, (0.044, 0, 0), roll=90):
                p.lathe([(0.0042, -0.012), (0.0042, 0.018)], "chrome", 6, tint=(0.5, 0.5, 0.48, 0))
                p.tube([(-0.0145, 0, 0.026), (0, 0, 0.0185), (0.0145, 0, 0.026)], [0.0026, 0.0038, 0.0026], "chrome", 5, (0.5, 0.5, 0.48, 0))
    p.push((0, 0, stand), yaw=seen + 90 + 35, roll=lean)
    turned = p.frames[-1][:3, :3]
    view = np.linalg.solve(turned, p.frames[-2][:3, :3] @ view)
    view[2] = 0
    view /= np.linalg.norm(view)
    eye = view * 2.7 + (0, 0, 1.15 - stand if h > 1.2 else 0.4)

    def reach(s: float | np.ndarray) -> np.ndarray:  # outline: full low down, a little ragged, thin at the top
        s = np.asarray(s, float)
        return r * (np.clip(1.04 - s, 0, 1) ** 0.86) * (0.86 + 0.14 * np.clip(s / 0.12, 0, 1)) * (1 + 0.045 * np.sin(s * 34 + 1))

    leaf = mat == "sprig"
    if leaf:  # The heart of it: old needles in the shade round every whorl, and between them one may see as far as the trunk.
        tiers, prof = max(3, round(0.54 * body / 0.27)), []
        for i in range(tiers):
            u, d = 0.54 * (i + 0.35) / tiers, 0.54 / tiers
            prof += [(0.022, (u - 0.1 * d) * body), (float(reach(u)) * 0.3, (u + 0.12 * d) * body), (float(reach(u)) * 0.17, (u + 0.5 * d) * body)]
        prof.append((0.012, 0.58 * body))
        p.lathe(prof, "needles", 9, tint=(0.42, 0.66, 0.42, 0))
    else:
        p.lathe([(reach(0.0) * 0.3, 0.05), (reach(0.04) * 0.42, 0.1), (reach(0.4) * 0.36, 0.4 * body), (reach(0.8) * 0.25, 0.8 * body), (0.004, 0.97 * body)], mat, 9, tint=dim(green, 0.5))

    def bough(s: float, out: np.ndarray, tone: float, inner: float = 1.0) -> None:
        """One of the aluminium tree's."""
        big = float(reach(s))
        long = float(np.clip(big * 0.86, 0.17 * min(1, h), 0.5)) * float(rng.uniform(0.86, 1.14))
        rng.random(2)
        across = np.cross((0, 0, 1), out)
        end = out * big * inner * float(rng.uniform(0.9, 1.05)) + (0, 0, s * body + 0.05)
        t = (min(1, green[0] * tone * float(rng.uniform(0.8, 1.25))), min(1, green[1] * tone), min(1, green[2] * tone * float(rng.uniform(0.85, 1.15))), 0)
        way = unit(out + across * 0.2 + (0, 0, 0.45 + 0.5 * s))  # they stand up and outward, a burst of foil at the end of each and another further in
        size = 0.062 + long * 0.12
        pompom(p, end, way, size, t, eye, 11, float(way[0]) * 9)
        if inner == 1.0:
            pompom(p, end - way * size * 1.3, way, size * 1.15, dim(t, 0.6), eye, 9, float(way[1]) * 9)

    # An inner coat first, dark and close, then boughs in rough storeys, fewer and shorter toward the top.
    for layer, count, inner, tone in ((0, fronds // 3, 0.7, 0.5), (1, fronds, 1.0, 1.0)):
        for i in range(count):
            s = 1 - (1 - (i + 0.5) / count * 0.98) ** 0.6
            if layer:
                s = min(0.95, round(s * 14 + float(rng.uniform(-0.3, 0.3))) / 14 * 0.5 + s * 0.5)
            ang = i * GOLDEN + layer + float(rng.uniform(-0.2, 0.2))
            out = np.array([math.cos(ang), math.sin(ang), 0])
            if out @ view > (-0.3 if layer else -0.1) or (s > 0.9 and layer):
                if leaf:  # dice only: the green one grows by its own (Fir), and whatever is placed after it stays where it was
                    rng.random(19)
                else:
                    bough(s, out, tone * float(rng.uniform(0.75, 1.2)), inner)
    if not leaf:  # the leader, and shoots round it
        for i in range(5):
            ang = i * 2.51
            frond(p, np.array([0, 0, body * 0.88]), np.array([math.cos(ang) * 0.35, math.sin(ang) * 0.35, 1.0]) if i else np.array([0.02, 0, 1.0]), body * 0.13, 0.1, green, eye, 0, 3)

    def place(n: int, phase: float, lo: float = 0.03, hi: float = 0.95, g: np.random.Generator = rng, back: bool = False) -> list[tuple[float, np.ndarray]]:
        """About n places on the side that is seen, spread evenly over it; back: on the other."""
        got = []
        m = round(n / 0.6)
        for i in range(m):
            s = lo + (hi - lo) * (1 - math.sqrt(1 - (i + 0.5) / m))
            ang = i * GOLDEN + phase + float(g.uniform(-0.2, 0.2))
            out = np.array([math.cos(ang), math.sin(ang), 0])
            if (out @ view > -0.3) != back:
                got.append((min(hi, max(lo, s + float(g.uniform(-0.02, 0.02)))), out))
        return got

    def press(out: np.ndarray) -> np.ndarray:
        """One that is walked round still has a flat side, where it was pushed back to the curtain; what one sees from the front is left as it is."""
        return 1 - 0.27 * np.clip((-(out @ view) - 0.3) / 0.7, 0, 1) ** 0.7 * whole

    # Lights, clipped to the ends of the twigs, outside the needles: big old bulbs standing up among the minis.
    names = LIGHTS[lights]
    big_ones = {"multi": ("red", "green", "amber", "blue", "orange"), "warm": ("white",), "blue": ("blue", "green", "blue"), "amber": ("orange", "red", "amber")}.get(lights, names)
    seats: list[np.ndarray] = []
    own = np.random.default_rng(string * 7 + 1)

    def light(many: int, many_big: int, g: np.random.Generator, first_: int, back: bool) -> None:
        for i, (s, out) in enumerate(place(many, 0.7, 0.02, 0.97, g, back)):
            q = out * (float(reach(s)) * float(g.uniform(1.02, 1.1)) + 0.012) * press(out) + (0, 0, s * body + float(g.uniform(-0.02, 0.05)))
            seats.append(q - out * 0.006)
            a.bulb("mini", str(names[i % len(names)]), q, out * 0.8 + g.normal(0, 0.4, 3) + (0, 0, 0.35), string=first_, dead=bool(g.random() < 0.03), blink=int(g.random() < 0.1), clear=lights == "warm")
        for i, (s, out) in enumerate(place(many_big, 2.2, 0.03, 0.9, g, back)):
            q = out * (float(reach(s)) * 1.04 + 0.018) * press(out) + (0, 0, s * body + 0.02)
            d = unit(out * 0.35 + g.normal(0, 0.12, 3) + (0, 0, 1.0))
            seats.append(q - d * 0.022)
            p.tube([q - d * 0.022, q - d * 0.0055, q + d * 0.002], [0.0068, 0.0076, 0.0093], "plastic", 5, (0.05, 0.13, 0.06, 0), caps=False)
            a.bulb("c7", str(big_ones[i % len(big_ones)]), q, d, string=first_ + 1, dead=bool(g.random() < 0.03), clear=lights == "warm")

    light(minis, c7, rng, string, False)
    if whole:
        light(round(minis * 0.8), round(c7 * 0.8), own, string + 2, True)
    fir = Fir(string + int(1000 * h + 100 * r), body, reach, round(fronds * 0.75) if whole else fronds, view, whole, np.array(seats)) if leaf else None
    if fir:
        for q in seats:
            fir.hold(q)
    # Garland: loops that sag between the boughs they rest on.
    if tinsel:
        fine = np.linspace(0, 1, 1200)
        turns = lambda u: u * tinsel * 2 * math.pi + 0.9 + 0.5 * np.sin(u * 17)
        run = np.r_[0, np.cumsum(np.hypot(np.diff(turns(fine)) * reach(0.06 + 0.84 * fine[1:]), 0))]
        u = np.interp(np.arange(0, run[-1], 0.034 if not whole else 0.057), run, fine)
        s, ang = 0.06 + 0.84 * u, turns(u)
        silver = (0.62, 0.62, 0.64, 0) if lights != "amber" else srgb("#c8a24a", "tinsel")
        bow = np.abs(np.sin(ang * 2.5))
        rad = reach(s) * (1.02 + 0.05 * bow) + 0.014
        pts = np.c_[rad * np.cos(ang), rad * np.sin(ang), s * body + 0.1 - 0.13 * bow * (1 - 0.5 * u)]
        near = (np.cos(ang) * view[0] + np.sin(ang) * view[1]) > (-0.35 if not whole else -2)
        if fir:
            pts = fir.drape(np.c_[(reach(s) * press(np.c_[np.cos(ang), np.sin(ang), ang * 0]))[:, None] * np.c_[np.cos(ang), np.sin(ang)], s * body + 0.05], near)
        cut = np.flatnonzero(np.diff(near.astype(int)))
        for part in np.split(np.arange(len(u)), cut + 1):
            if rope == "paper" and near[part[0]]:
                rings_of_paper(p, pts[part], np.c_[np.cos(ang[part]), np.sin(ang[part]), ang[part] * 0], round(float(ang[part].mean()) / (2 * math.pi)) % 2 == 1)
            elif len(part) > 3 and near[part[0]]:
                tinsel_rope(p, pts[part], np.c_[np.cos(ang[part]), np.sin(ang[part]), ang[part] * 0], 0.0175 * (1.05 - 0.3 * float(u[part].mean())), silver)
    if strands:
        for s, out in place(strands, 4.1, 0.05, 0.93):  # laid on one by one by somebody patient, thrown by somebody else
            q = out * (float(reach(s)) * float(rng.uniform(0.98, 1.09)) + 0.01) + (0, 0, s * body + 0.02)
            if fir:  # over a twig, a longer leg before it and a shorter behind
                q = fir.near(q, 0.8)[1] + (0, 0, 0.004)
            side = unit(np.cross((0, 0, 1), unit(eye - q)))
            long = float(rng.uniform(0.09, 0.2))
            for k, (off, far, wide_, bright) in enumerate(((0.0, 1.3, 0.0013, 1.0), (0.008, 0.9, 0.0011, 0.6))):  # by their own weight, plumb however the tree leans, and never two alike
                c = q + side * off
                p.add(np.array([c - side * wide_, c + side * wide_, c + side * wide_ * 0.7 - (0, 0, long * far), c - side * wide_ * 0.7 - (0, 0, long * far)]), [(3, 2, 1, 0)], "tinsel",
                      np.array([(0.95, 0.95, 1.0, 0), (0.95, 0.95, 1.0, 0), (0.5, 0.5, 0.55, 0), (0.5, 0.5, 0.55, 0)]) * (bright, bright, bright, 0))
    # Ornaments: forty years of them, no two the same size.
    dyes = dyes or ("#a81418", "#b8862c", "#a81418", "#1c5a34", "#b7b9c0", "#23407e", "#b8862c", "#9a3a62", "#b05020")
    def hang(i: int, s: float, out: np.ndarray, g: np.random.Generator) -> None:
        size = float(g.choice([0.024, 0.031, 0.038, 0.05])) * float(g.uniform(0.9, 1.1)) * (1.08 - 0.4 * s) * min(1.0, 0.45 + h / 3)
        q = out * (float(reach(s)) * float(g.uniform(0.99, 1.06)) + size * 0.5) * press(out) + (0, 0, s * body - 0.03)
        if fir:  # by its hook from the end of a twig, which gives a little
            j, _ = fir.near(q + (0, 0, size), 1.0)
            fir.pull(j, 0.006 + 0.42 * size * min(1.0, h))
            tip = fir.tips()[j]
            q = tip + unit(tip * (1, 1, 0) + 1e-9) * size * 0.35 - (0, 0, size * 1.2 + 0.006)
        t = srgb(dyes[int(g.integers(len(dyes)))], "chrome")
        kind = float(g.random()) if odd else 0.0
        face = math.degrees(math.atan2(out[1], out[0])) + 90 + float(g.uniform(-30, 30))
        if kind < 0.66:
            satin = odd and i % 3 == 1  # some are lacquered, not silvered
            globe(p, q, size, "glaze" if satin else "chrome", (*np.minimum(np.array(t[:3]) * (1.9 if satin else 1), 1), 0), (15 if size > 0.036 else 12) if whole else 13 if size > 0.036 else 10, (8 if size > 0.036 else 7) if whole else 7 if size > 0.036 else 5)
            gold = srgb("#c8a850", "chrome")
            n = 8 if whole else 6
            an = np.arange(n) / n * 2 * math.pi
            rim = [q + np.c_[size * e * np.cos(an), size * e * np.sin(an), np.full(n, size * z)] for e, z in ((0.23, 0.95), (0.19, 1.14))]
            p.add(np.vstack(rim), [*((k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)), range(n, 2 * n)], "chrome", gold, smooth=True)
            if whole:  # the wire it hangs by
                with at(p, q + (0, 0, size * 1.13), face):
                    w = size * 0.13
                    p.tube([(-w, 0, 0), (0, 0, w * 2.1), (w, 0, 0)], 0.0008, "chrome", 3, gold, caps=False)
                    p.tube([(0, 0, w * 1.9), (0, 0.001, size * 0.36 + 0.004)], 0.0006, "chrome", 3, dim(gold, 0.7), caps=False)
        elif kind < 0.74:  # a glass drop
            p.lathe(rounded([(0.0008, -size * 1.95), (size * 0.12, -size * 1.45), (size * 0.36, -size * 0.75), (size * 0.72, -size * 0.12), (size * 0.74, size * 0.22), (size * 0.42, size * 0.62), (size * 0.19, size * 0.8), (size * 0.17, size), (0.0005, size * 1.02)], 1), "chrome", 14 if whole else 9, q, t)
        elif kind < 0.81:  # felt or tin star
            with at(p, q, face):
                star(p, size * 1.5, "chrome", t, 0.012)
        elif kind < 0.88:  # gingerbread man, cut by a child
            k = size * 1.5
            with at(p, q, face, roll=float(g.uniform(-14, 14))):
                man = [(x * k, z * k) for x, z in ((-0.45, -1), (-0.1, -0.9), (0, -0.5), (0.1, -0.9), (0.45, -1), (0.32, -0.1), (0.8, 0.15), (0.7, 0.42), (0.3, 0.35), (0.36, 0.8), (0, 1.05), (-0.36, 0.8), (-0.3, 0.35), (-0.7, 0.42), (-0.8, 0.15), (-0.32, -0.1))]
                if whole:  # dough has no corners, and icing sugar runs where the bag was held
                    man, dough = soft(man, 2), srgb("#8a4c22")
                    slab(p, [(x * 0.955, z * 0.965) for x, z in man], 0.003, "paint", dough)
                    p.add(np.array([(x * e, y, z * e) for e, y in ((0.955, 0.0), (1.0, 0.0022)) for x, z in man]), [((i + 1) % len(man), i, len(man) + i, len(man) + (i + 1) % len(man)) for i in range(len(man))], "paint", dim(dough, 0.85), smooth=True)
                    ice = (0.95, 0.92, 0.84, 0)
                    for x, z, big in ((-0.12, 0.72, 0.9), (0.12, 0.7, 0.9), (0, 0.12, 1.3), (0.02, -0.16, 1.3), (-0.01, -0.42, 1.2)):
                        with at(p, (x * k, 0, z * k), pitch=90):
                            p.lathe([(0.0021 * big, -0.0005), (0.0003, 0.0014)], "plastic", 6, tint=ice)
                    p.tube([(x * k, -0.0008, z * k) for x, z in ((-0.17, 0.52), (-0.08, 0.45), (0.04, 0.44), (0.16, 0.5))], 0.0009, "plastic", 3, srgb("#a81e1c", "plastic"))
                else:
                    slab(p, man, 0.006, "paint", srgb("#8a4c22"))
        elif kind < 0.96:  # candy cane
            k = size * 1.6
            with at(p, q, face):
                if whole:
                    sugar(p, (-0.35 * k, 0, -0.9 * k), 1.95 * k, 0, 0.0055, 1)
                pts = [] if whole else [(0.35 * k * math.cos(x) - 0.0, 0, 0.7 * k + 0.35 * k * math.sin(x)) for x in np.linspace(0, math.pi, 4)] + [(-0.35 * k, 0, 0.1 * k), (-0.35 * k, 0, -0.9 * k)]
                if pts:
                    p.tube(pts, 0.0055, "plastic", 7, (0.9, 0.12, 0.1, 0) if i % 2 else (1, 0.95, 0.9, 0), caps=False)
        else:  # school photograph in a frame of glued sticks
            k = size * 1.15
            with at(p, q, face, roll=float(g.uniform(-12, 12))):
                if whole:  # four sticks from ice cream, crossed at their ends as glue and small fingers would have it
                    p.box((-k * 0.8, 0.002, -k * 0.8), (k * 0.8, 0.004, k * 0.8), "paper", srgb("#c8bfa8", "paper"))
                    school = ("girl5", "girl6", "girl7", "girl8") if a.name.startswith("ladder") else SNAPS_SCHOOL
                    picture(p, "snaps", school[(i * 5 + 2) % len(school)], k * 1.44, k * 1.44, 0.0012)
                    for q_, y in ((0, 0.0), (180, 0.0), (90, -0.0022), (270, -0.0022)):
                        with at(p, (0, y, 0), roll=q_ + (1.6, -2.1, 1.2, -1.0)[q_ // 90]):
                            stick(p, k * 1.12, 0.0046, (0, -0.0004, k * 0.82), ("#c89a5a", "#a83a2c", "#c89a5a", "#3a6a48")[q_ // 90])
                    return
                p.box((-k, 0, -k), (k, 0.006, k), "oak", skip="k")
                p.poly([(-k * 0.6, -0.002, -k * 0.6), (k * 0.6, -0.002, -k * 0.6), (k * 0.6, -0.002, k * 0.6), (-k * 0.6, -0.002, k * 0.6)], "paper", srgb("#8fa0b0", "paper"))
                ball(p, (0, -0.002, 0), k * 0.3, "paper", srgb("#c99a78", "paper"), 5, 2)
    for i, (s, out) in enumerate(place(round(balls * 0.62), 3.3, 0.04, 0.92)):
        hang(i, s, out, rng)
    if whole:
        for i, (s, out) in enumerate(place(round(balls * 0.28), 3.3, 0.04, 0.92, own, True)):
            hang(i, s, out, own)
    if fir:
        fir.draw(p, green, 0.02 - stand)
        stain(p, first, a.bulbs[burning:])
    tip = body + 0.02
    face = math.degrees(math.atan2(view[1], view[0])) + 90
    k_ = float(np.clip(h / 1.9, 0.5, 1))
    if top == "star":
        with at(p, (0, 0, tip + 0.09 * k_), face, roll=5, scale=k_):
            o = np.array([(x, 0, z) for x, z in star_points(0.1)] + [(0, -0.03, 0)])
            gold = srgb("#b08430", "chrome")
            for i in range(10):  # each point folded along its middle, one side of it in the light
                p.poly(o[[i, (i + 1) % 10, 10]], "chrome", dim(gold, 1.35 if i % 2 else 0.6))
            p.tube([*o[:10], o[0]], 0.004, "tinsel", 7 if whole else 5, srgb("#d8b860", "tinsel"), caps=False)
            star(p, 0.034, "lit", glow("#ffb040", 1.6), 0.042)
        for i in range(5):
            k = math.pi / 2 + i * 2 * math.pi / 5
            with at(p, (0, 0, tip + 0.09 * k_), face, roll=5, scale=k_):
                a.bulb("mini", "white", (0.085 * math.cos(k), -0.022, 0.085 * math.sin(k)), (0, -1, 0), string=string, clear=True)
    elif top == "angel":
        with at(p, (0, 0, tip - 0.05), face, roll=4):
            n = 28  # her gown is pleated paper lace over a cone of card
            an = np.arange(n + 1) / n * 2 * math.pi
            rows = [(0.084, 0.0, 0.0065), (0.052, 0.09, 0.004), (0.025, 0.165, 0.002), (0.013, 0.185, 0.0)]
            v = np.vstack([np.c_[(r_ + d_ * np.where(np.arange(n + 1) % 2, 1, -1)) * np.cos(an), (r_ + d_ * np.where(np.arange(n + 1) % 2, 1, -1)) * np.sin(an), np.full(n + 1, z_)] for r_, z_, d_ in rows])
            fold = np.where(np.tile(np.arange(n + 1), 4) % 2, 0.62, 0.46)
            p.add(v, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(3) for i in range(n)], "curtain", np.c_[np.outer(fold, (1, 0.94, 0.84)), np.zeros(len(v))], smooth=True)
            hair, skin, gold = srgb("#a87830"), srgb("#d8a888"), srgb("#b88a34", "chrome")
            globe(p, (0, 0, 0.212), 0.026, "paint", skin, 13, 8, 1.06)
            with at(p, (0, 0.0085, 0.2155), pitch=-24):  # brushed back from her forehead
                p.lathe(rounded([(0.024, -0.02), (0.0295, -0.004), (0.0275, 0.011), (0.017, 0.024), (0.0005, 0.029)], 1), "wool", 11, tint=hair)
            for sx in (-1, 1):  # a face put on with three strokes: she sleeps, or sings
                p.tube([(sx * x_, -0.0268 + 0.55 * (x_ - 0.0085) ** 2 * 60 + abs(x_ - 0.0085) * 0.32, 0.2165 - 0.0016 * math.cos((x_ - 0.0085) / 0.0042 * 1.5)) for x_ in (0.0045, 0.0065, 0.0085, 0.0105, 0.0125)], 0.0006, "paint", 4, srgb("#4a2a18"), caps=False)
                ball(p, (sx * 0.0125, -0.0205, 0.2065), 0.0045, "paint", srgb("#d88a78"), 8, 5, 0.8)
            ball(p, (0, -0.0252, 0.2035), 0.0022, "paint", srgb("#a83a34"), 8, 4, 0.8)
            for sx in (-1, 1):
                for z_ in (0.0, 0.015):
                    ball(p, (sx * (0.026 - 0.15 * z_), 0.006, 0.199 + z_), 0.0085, "wool", hair, 6, 4)
                arm = clay.smooth([(sx * 0.02, 0, 0.165, 0.011), (sx * 0.042, -0.014, 0.142, 0.014), (sx * 0.026, -0.044, 0.135, 0.0105), (sx * 0.004, -0.052, 0.143, 0.007)], 8)
                p.tube(arm[:, :3], arm[:, 3], "curtain", 8, (0.55, 0.51, 0.45, 0))
                ball(p, (sx * 0.0035, -0.056, 0.147), 0.006, "paint", skin, 8, 5, 1.5)
                # A wing of stiff foil: three rows of feathers, each a leaf folded along its middle
                for row, (many, long, y) in enumerate(((6, 0.105, 0.031), (5, 0.072, 0.026))):
                    for i in range(many):
                        way = math.radians(-28 + 96 * i / (many - 1))
                        d_, e_ = np.array([sx * math.cos(way), 0.12, math.sin(way)]), np.array([-sx * math.sin(way), 0, math.cos(way)])
                        c_ = np.array([sx * 0.008, y, 0.142 + 0.006 * i])
                        t_ = np.array([0, 0.45, 1.0])
                        w_ = 0.0135 * np.array([0.35, 1.0, 0.08])
                        q_ = c_ + np.outer(t_ * long * (0.75 + 0.25 * math.sin(math.pi * (i + 1) / many)), d_)
                        leaf_ = np.vstack([q_ - w_[:, None] * e_, q_ - [0, 0.0025, 0], q_ + w_[:, None] * e_])
                        f_ = [(j + 3 * k_2, j + 1 + 3 * k_2, j + 4 + 3 * k_2, j + 3 + 3 * k_2) for k_2 in range(2) for j in range(2)]
                        p.add(leaf_, [*f_, *(g[::-1] for g in f_)], "chrome", dim(gold, 0.8 + 0.14 * row + 0.12 * (i % 2)), smooth=True)
            p.tube([(0.021 * math.cos(x), 0.006 + 0.021 * math.sin(x), 0.254) for x in np.linspace(0, 2 * math.pi, 17)], 0.0013, "chrome", 3, srgb("#c8a850", "chrome"), caps=False)
            a.bulb("mini", "white", (0, -0.02, 0.1), (0, -1, 0.2), string=string, clear=True)
    p.pop()


def ceramic(a: Asset, room: str, rng: np.random.Generator, h: float = 0.38, snowed: bool = False) -> None:
    """The one every grandmother had: glazed, green, its boughs drawn out to points over a round foot, with little plastic lights and one bulb inside."""
    p = a.near
    k = h / 0.38
    t = srgb("#1f5a38", "glaze") if not snowed else (0.95, 0.95, 0.93, 0)
    p.lathe([(0.1 * k, 0), (0.108 * k, 0.008 * k), (0.104 * k, 0.022 * k), (0.07 * k, 0.05 * k)], "glaze", 26, tint=srgb("#d8d4c8", "glaze"))
    sides = 36
    an = np.arange(sides + 1) / sides * 2 * math.pi
    for i in range(5):
        z, r0 = 0.045 + 0.062 * i, 0.128 - 0.022 * i
        lobe = 0.5 + 0.5 * np.cos(an * 9 + i * math.pi)
        rows = [(r0 - 0.012, z + 0.006, 0.0), (r0 * 0.97, z - 0.002, 1.0), (r0, z + 0.007, 1.0), (r0 - 0.02, z + 0.034, 0.45), (r0 - 0.046, z + 0.072, 0.1)]
        v = np.vstack([np.c_[(r + 0.011 * w * lobe) * np.cos(an), (r + 0.011 * w * lobe) * np.sin(an), np.full(sides + 1, zz) - 0.006 * w * lobe] for r, zz, w in rows]) * k
        tone = np.concatenate([w_ * (0.82 + 0.3 * lobe) for w_ in (0.4, 0.9, 1.1, 1.0, 0.75)])
        n = sides + 1
        p.add(v, [(j * n + q, j * n + q + 1, (j + 1) * n + q + 1, (j + 1) * n + q) for j in range(4) for q in range(sides)], "glaze", np.c_[np.clip(np.outer(tone, t[:3]), 0, 1), np.zeros(5 * n)], smooth=True)
        for j in range(7 - i):
            q_ = j / (7 - i) * 6.283 + i
            q = np.array([r0 * 0.97 * k * math.cos(q_), r0 * 0.97 * k * math.sin(q_), (z + 0.014) * k])
            c = ("#ff3018", "#ffb020", "#30d050", "#3070ff", "#ff60a0")[(i + j) % 5]
            p.lathe([(0.0052 * k, 0), (0.0062 * k, 0.0075 * k), (0.0004, 0.021 * k)], "lit", 7, q, glow(c, 2.2))
    with at(p, (0, 0, 0.385 * k)):
        star(p, 0.03 * k, "lit", glow("#ffc040", 2.5), 0.008)
    a.lamp("figure", (0, -0.17 * k, 0.16 * k), 0.012, (1, 0.45, 0.15), 0.08, room)


def rings_of_paper(p: Mesh, c: np.ndarray, out: np.ndarray, corn: bool) -> None:
    """Along c, out pointing away from the tree. Links lie flat and stand on edge by turns; or, corn: popcorn sewn on a thread."""
    if corn:
        p.tube(c, 0.0015, "cloth_plain", 3, (0.6, 0.56, 0.48, 0), caps=False)
        for i, q in enumerate(c):
            ball(p, q + out[i] * 0.004, 0.0105 + 0.002 * math.sin(i * 2.3), "wool", srgb(("#ece2c4", "#e0cc98", "#f0e8d4")[i % 3], "wool"), 5, 3)
        return
    for i in range(len(c) - 1):
        t, q = srgb(("#a82420", "#c8a040", "#2f6a40", "#d8ccb0", "#34609a")[i % 5], "paper"), (c[i] + c[i + 1]) / 2
        along, up = unit(c[i + 1] - c[i]), np.array([0, 0, 1.0])
        flat = i % 2 == 0
        side = up if flat else unit(up * 0.35 + out[i])
        a = np.linspace(-1, 1, 5)
        v = np.vstack([q + np.outer(a * 0.025, along) + np.outer(0.016 * (1 - a**2), out[i]) + side * s * (0.0105 if flat else 0.006) for s in (-1, 1)])
        f = [(k, k + 1, 6 + k, 5 + k) for k in range(4)]
        n = np.cross(v[1] - v[0], v[5] - v[0])
        p.add(v, f if n @ out[i] > 0 else [g[::-1] for g in f], "paper", np.c_[np.outer(np.tile([0.65, 0.95, 1.1, 0.95, 0.65], 2), t[:3]).clip(0, 1), np.zeros(10)], smooth=True)


def tinsel_rope(p: Mesh, c: np.ndarray, out: np.ndarray, wide: float, tint: Tint) -> None:
    """Tinsel along the points c, whose way out from the tree is out: two crossed ribbons with ragged edges, every other tooth in the light."""
    n = len(c)
    up = np.array([0, 0, 1.0])
    r = np.where(np.arange(n) % 2, wide, wide * 0.32)[:, None]
    tone = np.where(np.arange(n) % 2, 1.35, 0.55)
    for k, d in enumerate((out * 0.8 + up * 0.6, up * 0.8 - out * 0.6)):
        a, b = c - d * (r if k else np.roll(r, 1, 0)), c + d * r
        v = np.vstack([a, b])
        turn = 1 if np.cross(v[1] - v[0], v[n] - v[0]) @ (out[0] * 0.5 + up * 0.5) > 0 else -1
        t = np.c_[np.clip(np.outer(np.r_[tone if k else np.roll(tone, 1), tone], tint[:3]), 0, 1), np.zeros(2 * n)]
        p.add(v, [(i, i + 1, n + i + 1, n + i)[::turn] for i in range(n - 1)], "tinsel", t)


def garland(a: Asset, rng: np.random.Generator, points: Sequence[Sequence[float]], lights: str = "warm", every: float = 0.11, thick: float = 0.075, bows: Sequence[float] = (), string: int = 70, step: float = 0.062) -> None:
    """Evergreen rope along the points (seen from -y), with minis in it. bows: places along it, 0 to 1."""
    p = a.near
    q = np.asarray(points, float)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    along = lambda s: np.array([np.interp(s, run, q[:, k]) for k in range(3)])
    n = int(run[-1] / step)
    green = (0.6, 1.0, 0.64, 0)
    for i in range(n):
        s = (i + 0.5) * step
        c, d = along(s), along(min(run[-1], s + 0.03)) - along(max(0, s - 0.03))
        d = unit(d)
        for k in range(3):
            way = d * (1 if (i + k) % 2 else -1) * 0.9 + (0, float(rng.uniform(-0.55, -0.1)), (0.55, -0.6, -0.1)[k] + float(rng.uniform(-0.3, 0.3)))
            spray(p, c, way, thick * float(rng.uniform(1.6, 2.3)), dim(green, float(rng.uniform(0.6, 1.15))), c + (float(rng.uniform(-0.4, 0.4)), -1.0, float(rng.uniform(-0.2, 0.5))), "small", 0.12, 0, 1.5, 1, True, flip=k == 1)
    names = LIGHTS[lights]
    for i in range(int(run[-1] / every)):
        c = along((i + 0.5) * every)
        a.bulb("mini", str(names[i % len(names)]), c + (0, -thick * 0.75, float(rng.uniform(-0.03, 0.035))), (float(rng.uniform(-0.5, 0.5)), -1, 0.3), string=string, clear=lights == "warm")
    for b in bows:
        bow(p, along(b * run[-1]) + (0, -thick * 0.8, 0), 0.075)


def bow(p: Mesh, c: Sequence[float], r: float = 0.08, tint: Tint | None = None) -> None:
    """Tied of wired ribbon: two full loops, a knot, two tails cut to a swallow's."""
    t = tint or srgb("#a81418", "cloth_plain")
    wide = r * 0.3
    with at(p, c):
        for s in (-1, 1):
            q = np.linspace(0, 1, 7)
            x = s * r * 1.12 * np.sin(q * math.pi) ** 0.8
            z = r * (0.34 * np.sin(q * 2 * math.pi + 0.35) + 0.12 * np.sin(q * math.pi))
            y = -0.012 - 0.03 * np.sin(q * math.pi)
            half = wide * np.interp(q, [0, 0.25, 0.75, 1], [0.4, 1, 1, 0.4])
            # A loop is a band seen from its edge and a little from the front: its near side is bright, its hollow dark.
            v = np.vstack([np.c_[x, y - half * 0.6, z - half * 0.55], np.c_[x, y + half * 0.6, z + half * 0.55]])
            tone = np.r_[0.55, 0.95, 1.2, 1.25, 1.0, 0.75, 0.5]
            f = [(i, i + 1, 8 + i, 7 + i) for i in range(6)]
            ink = np.c_[np.clip(np.outer(np.tile(tone, 2), t[:3]), 0, 1), np.zeros(14)]
            p.add(v, f, "cloth_plain", ink, smooth=True)
            p.add(v * (0.96, 1, 0.94) + (s * 0.0008, 0.0008, 0), [g[::-1] for g in f], "cloth_plain", ink * (0.55, 0.55, 0.55, 1), smooth=True)
            tail = np.array([(s * 0.004, -0.016, 0.002), (s * r * 0.3, -0.03, -r * 0.55), (s * r * 0.52, -0.024, -r * 1.05), (s * r * 0.82, -0.03, -r * 1.7), (s * r * 0.5, -0.03, -r * 1.55), (s * r * 0.36, -0.03, -r * 1.82), (s * r * 0.14, -0.024, -r * 1.1), (s * -0.004, -0.03, -r * 0.55)])
            p.add(tail, [(0, 7, 1)[::s], (7, 6, 2, 1)[::s], (6, 5, 4)[::s], (6, 4, 2)[::s], (4, 3, 2)[::s]], "cloth_plain", np.array([dim(t, k) for k in (0.5, 1.1, 0.85, 1.05, 0.95, 1.05, 0.8, 1.0)]), smooth=True)
        ball(p, (0, -0.03, 0), r * 0.17, "cloth_plain", dim(t, 0.95), 6, 4, 1.15)


def wreath(a: Asset, rng: np.random.Generator, r: float = 0.22, lit: str = "", bowed: bool = True, side: int = -1) -> None:
    """Hung on a wall at y 0, middle at the origin: the same as on the front doors (tools/houses/wreaths.py). Its string goes in by the crack where it hangs on a door that stands open, with a pane or without,
    down the wall to a socket, or, where there is neither, to batteries behind it.
    side: where the door's hinges are, -1 left."""
    sys.path += [q for q in (str(Path(__file__).resolve().parents[1] / "houses"),) if q not in sys.path]
    import wreaths

    p = a.near
    # What stands in a room after it was drawn from the same numbers: as many are taken as ever.
    own = np.random.default_rng(int(rng.uniform(0, 1, max(12, int(r * 105)) * 15)[0] * 2**31))
    thick = 0.2 * r + 0.004
    many = 12 if lit else 0
    start = -math.pi / 2 + side * 0.88
    at_ = [start + 2 * math.pi * (i + 0.5 + float(own.uniform(-0.25, 0.25))) / 12 for i in range(many)]
    skin = wreaths.Skin(p, a.pane) if lit else None
    glass = LIGHTS[lit] if lit else ()
    end = wreaths.ring(p, r, thick, own, at_, lambda i, q, w: a.bulb("mini", str(glass[i % len(glass)]), q, w, string=71, clear=lit == "warm"), start=start, bowed=bowed, cones=2)
    if skin:
        door, drop = wreaths.leaf(skin, r), 0.75 * r
        flat = [skin(float(end[0]) + u, float(end[2]) - drop + v) for u in (-0.03, 0.03) for v in (-0.07, 0.03)]
        if door:  # over whatever moulding is in the way, and in at the hinges
            wreaths.lead(p, skin, end, abs(door[1 if side > 0 else 0] - float(end[0])), door[2], side)
        elif all(q is not None and abs(q) < 0.012 for q in flat):
            wreaths.plugged(p, end, drop)
        else:
            wreaths.boxed(p, r, thick)
    if bowed:
        wreaths.bow(p, (0, -2.25 * thick, -r * 0.95), 0.46 * r, srgb("#a81418", "cloth_plain"), rng=own)
