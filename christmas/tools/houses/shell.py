"""The parts a house is made of. A house is described once and built twice: `fine` for 0 to 14 m, and coarse, where every part draws less of itself.

Work happens in frames. Inside `with h.wall(...)` x runs along the wall from its left end as seen from outside, z is height, -y points out of the house; windows and
doors declared there cut their own holes, and the wall is laid around them when the block ends.
"""

from __future__ import annotations

import math
import os
import sys
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rooms"))
import itertools

import sills
from kit import PLAIN, Asset, Mesh, srgb

Rect = tuple[float, float, float, float]
"""x0, z0, x1, z1 on a wall"""
QUICK = bool(os.environ.get("HOUSES_QUICK"))
"""The shell alone, for rounds.py: rooms are left out and their windows closed with a dark sheet."""
Tint = tuple[float, ...]


def hue(hex_: str, base: str = "trim", wear: float = 0.0) -> Tint:
    """A tint; what is lighter than the material can go keeps its hue."""
    c = np.array([int(hex_.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)])
    want = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    unit = np.array(srgb("#404040", base)[:3]) / 0.05126945837404324
    t = want * unit
    if t.max() > 1:
        t /= t.max()
    return (*map(float, t), wear)


def coat(hex_: str) -> tuple[str, Tint]:
    """Paint in any colour: light ones on the light base."""
    c = [int(hex_.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
    return ("trim", hue(hex_, "trim")) if max(c) > 0xAC else ("paint", hue(hex_, "paint"))


FOOT = 0.22
"""How high the concrete shows below siding."""
SILLS = {"brick": "#a4604a", "brick_old": "#96604c", "brick_tan": "#c0a077"}
"""The clay of bricks laid on edge below windows, by the wall's material"""
WHITE, BLACK = hue("#e9e6dc"), hue("#17181a", "metal")
ROOM = hue("#e2cfa6", "plaster")


def smooth(a: float, b: float, x: np.ndarray | float) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ripple(x: np.ndarray, y: np.ndarray, seed: float) -> np.ndarray:
    """Soft lumps a metre or two across, about -1 to 1: the same for the near and the far house."""
    s = seed * 2.39
    return (np.sin(x * 1.7 + s + 1.4 * np.sin(y * 0.9 + s * 1.7)) + 0.7 * np.sin(y * 2.3 + s * 0.6 + 0.9 * np.sin(x * 1.3 + s)) + 0.45 * np.sin(x * 4.1 - y * 1.6 + s * 2.2)) / 2.0


class House:
    def __init__(self, a: Asset, fine: bool, rooms: dict) -> None:
        self.a, self.fine, self.m = a, fine, a.near if fine else a.far
        self.holes: list[Rect] = []
        self.roofs: list = []
        self.strings = 0
        self.windows = 0
        self.claimed: list[tuple[str, np.ndarray, np.ndarray]] = []
        self.lip = 0.062 if fine else 0.045
        """how far into the wall a window's casing reaches; what stands behind begins there"""
        self.rooms = rooms
        """What the fine pass put in each room, for the coarse one to thin out."""

    def rand(self, tag: str) -> np.random.Generator:
        return np.random.default_rng(zlib.crc32(f"{self.a.name}/{tag}".encode()))

    @contextmanager
    def at(self, p: Sequence[float], yaw: float = 0, pitch: float = 0, roll: float = 0) -> Iterator[None]:
        meshes = [self.m] + ([self.a.pane] if self.fine else [])
        for q in meshes:
            q.push(p, yaw, pitch, roll)
        yield
        for q in meshes:
            q.pop()

    # --- Walls
    @contextmanager
    def wall(self, p: Sequence[float], yaw: float, w: float, z0: float, z1: float, skin: tuple[str, Tint], patches: Sequence[tuple[float, float, float, float, str, Tint]] = (),
             tops: Sequence[tuple[float, float]] | None = None, corners: Tint | None = None, corner_from: float = 0.0, corner_to: float | None = None, ends: str = "lr") -> Iterator[None]:
        """tops: the wall's upper edge as (x, z) from left to right, bulging upward only; left out it is level at z1. patches lie over the skin, later ones over earlier ones.
        Siding does not go into the ground: where nothing else is told it stands on a hand's breadth of concrete, and it stands out a little over whatever carries it."""
        base = min((q[3] for q in patches if q[1] <= z0), default=None)
        if base is None and z0 < 0 and skin[0].startswith("siding"):
            base, patches = FOOT, [(0, z0, w, FOOT, "concrete", PLAIN), *patches]
        with self.at(p, yaw):
            before, self.holes = self.holes, []
            yield
            top = list(tops or [(0, z1), (w, z1)])
            lay(self.m, z0, top, self.holes, [(-1e9, -1e9, 1e9, 1e9, *skin), *patches])
            if base is not None and base < 0.6 and skin[0].startswith("siding"):
                corner_from = max(corner_from, base)
                cuts = sorted((q[0] - 0.1, q[2] + 0.1) for q in self.holes if q[1] < base + 0.03 < q[3])
                for a, b in zip([0.0, *(q[1] for q in cuts)], [*(q[0] for q in cuts), w]):
                    if b - a > 0.05:
                        self.m.box((a, -0.016, base - 0.005), (b, 0, base + 0.028), *skin, skip="k" if self.fine else "kblr")
            if corners:
                for end in ends:
                    x0, x1 = (-0.018, 0.085) if end == "l" else (w - 0.085, w + 0.018)
                    t = corner_to or (top[0][1] if end == "l" else top[-1][1])
                    self.m.box((x0, -0.018, corner_from), (x1, 0.01, t), "trim", corners, skip="kbt" + ("l" if end == "l" else "r"))
            self.holes = before

    def way(self, r: Rect) -> None:
        """A doorway that stands open into an inside of its own; rounds.py, which has no inside, sees it closed."""
        self.holes.append(r)
        if QUICK:
            self.m.poly([(r[0], 0.08, r[1]), (r[2], 0.08, r[1]), (r[2], 0.08, r[3]), (r[0], 0.08, r[3])], "glass_dark")

    def masonry_sill(self, x0: float, x1: float, z: float, tall: float, mat: str, tint: Tint) -> None:
        """Under a window in a brick wall: bricks set on edge, falling a little outward, or one stone where the wall has it so."""
        m, out = self.m, 0.068
        if mat not in SILLS:
            nosed(m, (x0, -out, z - tall), (x1, 0.05, z), mat, tint, 0.012)
            return
        clay = hue(SILLS[mat], "concrete")
        if not self.fine:
            m.box((x0, -out, z - tall), (x1, 0.05, z), "concrete", clay, skip="k")
            return
        m.box((x0 + 0.003, -out + 0.007, z - tall + 0.003), (x1 - 0.003, 0.05, z - 0.006), "concrete", hue("#b5aea2", "concrete"), skip="k")
        n, rng = round((x1 - x0) / 0.067), self.rand(f"sill{x0:.2f}{z:.2f}")
        for k in range(n):
            a, b = x0 + (x1 - x0) * k / n + 0.0045, x0 + (x1 - x0) * (k + 1) / n - 0.0045
            y, up = -out + rng.uniform(-0.002, 0.002), rng.uniform(-0.0015, 0.0015)
            v = np.array([(q, w, t) for t0, t1 in ((z - tall, z - tall), (z - 0.009 + up, z + up)) for q, w, t in ((a, y, t0), (b, y, t0), (b, 0.045, t1), (a, 0.045, t1))])
            shade = rng.uniform(0.8, 1.18)
            m.add(v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (3, 0, 4, 7)], "concrete", (*(min(1.0, c * shade) for c in clay[:3]), clay[3]))

    def quoin(self, end: str, z1: float, skin: tuple[str, Tint], w: float) -> None:
        """Brick on a front is four inches thick and ends round the corner: that end, on a side wall w long, at its left (l) or right."""
        x0, x1 = (-0.004, 0.1) if end == "l" else (w - 0.1, w + 0.004)
        self.m.box((x0, -0.024, -0.3), (x1, 0, z1), *skin, skip="kb")

    def bell(self, x: float, z: float) -> None:
        """The button by a door, with the small light that finds it."""
        if not self.fine:
            return
        self.m.bevel_box((x - 0.019, -0.014, z - 0.04), (x + 0.019, 0.004, z + 0.04), 0.005, "metal", hue("#a8772c", "metal"))
        with self.at((x, -0.013, z), 0, 90):
            self.m.lathe([(0.0105, 0), (0.0095, 0.004), (0, 0.0055)], "lit", 12, tint=(1.0, 0.62, 0.28, 0.02))

    def ledge(self, x0: float, x1: float, z: float, mat: str = "brick", tint: Tint = PLAIN, out: float = 0.05, tall: float = 0.075, snow: bool = True) -> None:
        """A course standing out of the wall, where brick stops and siding begins."""
        self.m.box((x0, -out, z - tall), (x1, 0.0, z), mat, tint, skip="k")
        if snow and self.fine:
            self.snow_bar([(x0 + 0.01, -out / 2, z), (x1 - 0.01, -out / 2, z)], out, 0.035, seg=0.35, tag=f"ledge{x0}{z}")

    # --- Windows
    def window(self, x: float, sill: float, w: float, tall: float, units: Sequence[tuple[str, float]] = (("dh", 1),), grid: tuple[int, int] = (1, 1), trim: float = 0.07, tint: Tint = WHITE,
               shutters: tuple[str, Tint] | None = None, louvre: bool = True, shutter: float = 0.33, sill_of: tuple[str, Tint] | None = None, behind: str = "curtain", arch: bool = False, fill: tuple[str, Tint] = ("trim", WHITE), deep: float = 0.13,
               snow: float = 1.0, **more: object) -> Rect:
        """x: its middle. units: sashes side by side with their share of the width: dh (double-hung), fix, slide, case. grid: lights across and up in each sash."""
        m, fine = self.m, self.fine
        r = x0, z0, x1, z1 = (x - w / 2, sill, x + w / 2, sill + tall)
        self.holes.append(r)
        ring(m, r, trim, -0.028, 0.0, "trim", tint, inner=self.lip, grow=True, arch=arch, fill=fill)
        if fine and not arch and trim > 0.05:
            nosed(m, (x0 - trim - 0.012, -0.044, z1 + trim), (x1 + trim + 0.012, 0.0, z1 + trim + 0.018), "trim", tint, 0.005)
        run = sum(k for _, k in units)
        at, n = x0, len(units)
        spring = z1 - w / 2 if arch else z1
        for i, (kind, share) in enumerate(units):
            wide = w * share / run
            u0, u1 = at + (0.02 if i else 0), at + wide - (0.02 if i < n - 1 else 0)
            at += wide
            if i < n - 1:
                m.box((u1, 0.0, z0), (u1 + 0.04, 0.06, z1), "trim", tint, skip="kbt")
            self._sashes((u0, z0, u1, spring), kind, grid, tint)
        if arch:
            m.box((x0, 0.0, spring - 0.03), (x1, 0.06, spring + 0.03), "trim", tint, skip="klr")
            self._sunburst(x, spring + 0.03, w / 2, tint)
        if sill_of:
            wide = trim + (0.008 if shutters else 0.03)  # the casings end on it
            self.masonry_sill(x0 - wide, x1 + wide, z0 + 0.005, trim + 0.03, *sill_of)
        else:
            board = (x0 - trim - 0.02, -0.06, z0 - 0.04), (x1 + trim + 0.02, 0.05, z0 + 0.004)
            nosed(m, *board, "trim", tint) if fine else m.box(*board, "trim", tint, skip="k")
        if snow > 0:
            self.snow_bar([(x0 - 0.02, -0.012, z0 + 0.004), (x1 + 0.02, -0.012, z0 + 0.004)], 0.095, 0.075 * snow, seg=0.17, tag=f"sill{x:.2f}{sill:.2f}", sag=0.45)
            if fine and "dh" in {k for k, _ in units}:
                at = x0
                for kind, share in units:
                    wide = w * share / run
                    if kind == "dh":
                        zm = z0 + (spring - z0) / 2
                        self.snow_bar([(at + 0.05, 0.043, zm + 0.02), (at + wide - 0.05, 0.043, zm + 0.02)], 0.024, 0.016 * snow, seg=0.3, tag=f"rail{at:.2f}{sill:.2f}", sag=0.5)
                    at += wide
        if shutters:
            for side in (-1, 1):
                c = x + side * (w / 2 + trim + 0.01 + shutter / 2)
                self.shutter((c - shutter / 2, z0 - 0.01, c + shutter / 2, z1 + 0.01), shutters, louvre)
        if behind == "room":
            if QUICK:
                m.poly([(x0, self.lip, z0), (x1, self.lip, z0), (x1, self.lip, z1), (x0, self.lip, z1)], "glass_dark")
        else:
            self.behind(r, behind, y=deep, **more)  # type: ignore[arg-type]
        return r

    def _sashes(self, r: Rect, kind: str, grid: tuple[int, int], tint: Tint) -> None:
        x0, z0, x1, z1 = r
        if kind == "dh":
            zm = (z0 + z1) / 2
            parts = [((x0, zm - 0.018, x1, z1), 0.022, 0.04), ((x0, z0, x1, zm + 0.018), 0.045, 0.045)]
        elif kind == "slide":
            xm = (x0 + x1) / 2
            parts = [((x0, z0, xm + 0.02, z1), 0.022, 0.04), ((xm - 0.02, z0, x1, z1), 0.045, 0.04)]
        else:
            parts = [(r, 0.03, 0.045 if kind == "case" else 0.028)]
        for s, y, t in parts:
            ring(self.m, s, t, y, y + 0.022, "trim", tint, inner=y + 0.022, sides="foi" if self.fine else "f")
            a, b, c, d = s[0] + t, s[1] + t, s[2] - t, s[3] - t
            if self.fine:
                self.a.pane.poly([(a, y + 0.012, b), (c, y + 0.012, b), (c, y + 0.012, d), (a, y + 0.012, d)], "glass_dark")
            nx, nz = grid
            for i in range(1, nx):
                g = a + (c - a) * i / nx
                self._bar((g - 0.01, b, g + 0.01, d), y + 0.004, tint)
            for j in range(1, nz):
                g = b + (d - b) * j / nz
                self._bar((a, g - 0.01, c, g + 0.01), y + 0.004, tint)

    def _bar(self, r: Rect, y: float, tint: Tint) -> None:
        if r[2] - r[0] > r[3] - r[1]:
            y += 0.002  # behind the upright ones: two faces in one place are black
        if self.fine:
            self.m.box((r[0], y, r[1]), (r[2], y + 0.014, r[3]), "trim", tint, skip="kbt" if r[3] - r[1] > r[2] - r[0] else "klr")
        else:
            self.m.poly([(r[0], y, r[1]), (r[2], y, r[1]), (r[2], y, r[3]), (r[0], y, r[3])], "trim", tint)

    def _sunburst(self, x: float, z: float, r: float, tint: Tint) -> None:
        n = 16 if self.fine else 8
        a = np.linspace(0, math.pi, n + 1)
        rim = np.stack([x + r * np.cos(a), np.full(n + 1, 0.0), z - 0.03 + r * np.sin(a)], -1)
        rim[:, 2] = np.maximum(rim[:, 2], z)
        inner = np.stack([x + (r - 0.04) * np.cos(a), np.full(n + 1, 0.0), np.maximum(z - 0.03 + (r - 0.04) * np.sin(a), z)], -1)
        for q, y in ((rim, 0.03), (inner, 0.03)):
            q[:, 1] = y
        self.m.add(np.vstack([rim, inner]), [(k, k + 1, n + 2 + k, n + 1 + k) for k in range(n)], "trim", tint)
        if self.fine:
            self.a.pane.add(np.vstack([inner + (0, 0.012, 0), [(x, 0.042, z)]]), [(k, k + 1, n + 1) for k in range(n)], "glass_dark")
        for t in np.linspace(0, math.pi, 7)[1:-1]:
            d, s = np.array([math.cos(t), 0, math.sin(t)]), np.array([-math.sin(t), 0, math.cos(t)]) * 0.009
            p, q = np.array([x, 0.034, z]) + d * r * 0.3, np.array([x, 0.034, z - 0.02]) + d * (r - 0.03)
            self.m.poly([p - s, q - s, q + s, p + s], "trim", tint)
        b = np.linspace(0, math.pi, 9)
        for k in range(8):
            v = [(x + q * math.cos(t), 0.033, z + q * math.sin(t)) for q, t in ((r * 0.32, b[k]), (r * 0.32, b[k + 1]), (r * 0.27, b[k + 1]), (r * 0.27, b[k]))]
            self.m.poly(v, "trim", tint)

    def shutter(self, r: Rect, paint: tuple[str, Tint], louvre: bool = True) -> None:
        x0, z0, x1, z1 = r
        if not self.fine:
            self.m.box((x0, -0.03, z0), (x1, 0, z1), *paint, skip="kb")
            return
        if not louvre:
            zm = z0 + (z1 - z0) * 0.55
            panels = [(x0 + 0.055, z0 + 0.07, x1 - 0.055, zm - 0.035), (x0 + 0.055, zm + 0.035, x1 - 0.055, z1 - 0.07)]
            self.slab((x0, z0, x1, z1), -0.03, panels, *paint, 0.012, edge=0.03)
            worn = (paint[0], (*(min(1.0, 1.55 * c) for c in paint[1][:3]), 0.3))
            for q in (r, *panels):  # where the paint has gone from the edges
                ring(self.m, q, 0.006, -0.0312, -0.0312, *worn, sides="f", grow=q is not r)
            return
        zm = (z0 + z1) / 2
        ring(self.m, r, 0.045, -0.032, 0.0, *paint, inner=-0.008)
        worn = (paint[0], (*(min(1.0, 1.55 * c) for c in paint[1][:3]), 0.3))
        ring(self.m, r, 0.006, -0.0332, -0.0332, *worn, sides="f")  # where the paint has gone from its edges
        ring(self.m, (x0 + 0.045, z0 + 0.045, x1 - 0.045, z1 - 0.045), 0.004, -0.0332, -0.0332, *worn, sides="f", grow=True)
        self.m.box((x0 + 0.045, -0.032, zm - 0.03), (x1 - 0.045, -0.008, zm + 0.03), *paint, skip="klr")
        for a, b in ((z0 + 0.045, zm - 0.03), (zm + 0.03, z1 - 0.045)):
            n = max(3, round((b - a) / 0.052))
            for k in range(n):
                p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                self.m.poly([(x0 + 0.045, -0.026, p), (x1 - 0.045, -0.026, p), (x1 - 0.045, -0.006, q), (x0 + 0.045, -0.006, q)], *paint)

    # --- What stands close behind the glass where nobody gets to look into a room
    def behind(self, r: Rect, style: str, y: float = 0.13, much: float = 0.1, cloth: Tint | None = None, depth: float | None = None, pad: tuple[float, float, float, float] = (0.3, 0.35, 0.3, 0.25), wall: Tint | None = None,
               lamp: str = "table", candles: int = 0, down: float = 0.5, color: Sequence[float] = (1, 0.42, 0.10), room: str = "", at: float | None = None, high: float = 0.45, gap: float = 0.0, lip: float | None = None,
               look: str = "", thing: str | None = None, thing_at: float | None = None, part: str | None = None, paper: str = "", tilt: float | None = None, hem: str = "", faint: float = 0.006) -> None:
        """Cloth, what stands on the sill, a slice of a room and a lamp in it, in a shallow box. style: curtain (drawn, see look), tied (two, held back), blind (slats, open by `tilt`), shade (roller, `down` of the
        way), open (nothing); dark: open, or half drawn. much: the lamp; 0 is dark but for `faint`, what comes in from a landing.
        look: how a curtain hangs: parted, sheer (thin, between drapes), cafe (lower half and a frill), aside (one pulled over, one not), drawn; thing: what stands on the sill, by its name in rooms/sills.py; part: a slice there.
        What is left open is dealt out so that no two windows of a house are alike."""
        m, fine, (x0, z0, x1, z1) = self.m, self.fine, r
        w, n = x1 - x0, self.windows
        slit = min(w, z1 - z0) < 0.45  # the panes beside and over a door: a scrap of cloth and nothing else
        self.windows += not slit
        k = zlib.crc32(self.a.name.encode()) % 97 + n
        dark = much <= 0 and not candles
        mat, tint = sills.PAPERS[paper or ("cream", "rose", "sage", "blue", "mustard", "white")[(k * 5 + 1) % 6]]
        if wall:
            mat, tint = "plaster", wall
        if slit:
            look, thing, part = "drawn", "", ""
        if dark and not look:
            look = ("parted", "aside")[k % 2]
        look = look or ("parted" if gap else ("parted", "sheer", "aside", "drawn", "parted", "cafe" if z0 > 0 and z1 - z0 < 1.2 else "sheer")[k % 6])
        if thing is None:
            thing = "" if candles else ("poinsettia", "", "books", "vase", "", "jars", "spider", "bear", "", "globe", "violet", "tree", "clock", "", "rubber")[k * 4 % 15]
        if part is None:
            part = ("wardrobe", "gallery", "shelf", "poster", "door", "wardrobe", "coats")[k * 3 % 7] if not dark else ("door", "wardrobe", "door", "shelf")[k % 4]
        depth = depth or (1.15 if not slit else 0.35)
        a, b, c, d = x0 - pad[0], z0 - pad[1], x1 + pad[2], z1 + pad[3]
        back = y + depth
        if not slit:
            self.claim(f"window {n} at {x0:.1f},{z0:.1f}", (a, y, b), (c, back, d))
        tunnel(m, r, lip or self.lip, y, "trim", WHITE)
        m.poly([(a, back, b), (c, back, b), (c, back, d), (a, back, d)], mat, tint)
        m.poly([(a, y, b), (a, back, b), (a, back, d), (a, y, d)], mat, tint)
        m.poly([(c, back, b), (c, y, b), (c, y, d), (c, back, d)], mat, tint)
        m.poly([(a, y, b), (c, y, b), (c, back, b), (a, back, b)], "carpet")
        m.poly([(a, back, d), (c, back, d), (c, y, d), (a, y, d)], "plaster", ROOM)
        lay(m, b, [(a, d), (c, d)], [r], [(-1e9, -1e9, 1e9, 1e9, "plaster", ROOM)], y=y, flip=True)
        t = cloth or hue(("#efe4cb", "#d8b8a4", "#c8ceb0", "#e6d3a0", "#b9c4d2", "#e8e2d6")[k * 5 % 6], "curtain")
        lace, drape = hue("#f0e9da", "curtain"), sills.dim(t, 0.8)
        over = lambda q: min(0.12, q - 0.012) if q > 0.03 else 0.0
        u0, u1, foot, top = x0 - over(pad[0]), x1 + over(pad[2]), z0 - 0.06, z1 + 0.05
        yc, s = (y + 0.17 if not slit else y + 0.05), n * 3 + 1
        if not slit:  # the board things stand on, and the cloth hangs behind it
            board = (x0 - 0.02, y - 0.01, z0 - 0.028), (x1 + 0.02, y + 0.135, z0)
            nosed(m, *board, "trim", WHITE) if fine else m.box(*board, "trim", WHITE, skip="kb")
        run = lambda p, q, t_, lo=foot, hi=top, dy=0.0, **o: sills.cloth(m, fine, p, q, lo, hi, yc + dy, t_, s, **o)
        xm = (x0 + x1) / 2
        trim = hue(hem, "curtain") if hem else None
        if style == "curtain" or (style == "dark" and look in ("parted", "aside")):
            if look == "drawn":
                run(u0, u1, t, hem=trim, fold=0.11)
            elif look == "sheer":
                run(u0, u1, lace, fold=0.055, deep=0.011)
                for p, q in ((u0, x0 + w * 0.2), (x1 - w * 0.17, u1)):
                    run(p, q, drape, dy=-0.045, fold=0.09, hem=trim)
            elif look == "cafe":
                mid = z0 + (z1 - z0) * 0.5
                run(u0, u1, t, hi=mid, fold=0.07, deep=0.018, hem=trim)
                m.tube([(u0, yc, mid + 0.012), (u1, yc, mid + 0.012)], 0.008, "metal", 5 if fine else 3, hue("#a87c34", "metal"), caps=False)
                sills.valance(m, fine, u0, u1, top, (z1 - z0) * 0.2, yc, t, s, trim or hue("#a83a34", "curtain"))
            elif look == "aside":
                cut = x0 + w * (0.68 if k % 4 < 2 else 0.3)
                run(u0, cut, t, hem=trim, fold=0.12 if cut > xm else 0.075)
                run(cut + w * 0.16, u1, t, hem=trim, fold=0.075 if cut > xm else 0.12)
            else:
                g, cut = gap or 0.09 + 0.05 * (k % 3), xm + 0.09 * w * math.sin(k * 2.4) * (0 if gap else 1)
                run(u0, cut - g / 2, t, hem=trim)
                run(cut + g / 2, u1, t, hem=trim, fold=0.115)
        elif style == "tied":
            hold = (0.36, 0.3, 0.42)[k % 3]
            run(u0, xm + 0.03, t, tie=-1, hem=trim, hold=hold, keep=0.62 - 0.06 * (k % 3))
            run(xm - 0.03, u1, t, tie=1, hem=trim, hold=hold, keep=0.5 + 0.06 * (k % 3), dy=0.02)
            if k % 2:
                sills.valance(m, fine, u0, u1, top, (z1 - z0) * 0.13, yc - 0.045, t, s, trim)
        elif style == "blind":
            low = z0 + (z1 - z0) * (1 - max(down, 0.02)) if down < 0.98 else z0 + 0.012
            sills.slats(m, fine, x0 + 0.012, x1 - 0.012, low, z1 - 0.004, y - 0.022, t, tilt if tilt is not None else (48, 62, 40)[k % 3], self.windows * 7 + k, lean=0.0 if down > 0.9 else 0.03)
        elif style == "shade" or (style == "dark" and k % 2):
            sills.roller(m, fine, x0 + 0.008, x1 - 0.008, z1 - (z1 - z0) * down, z1 - 0.003, y - 0.02, t)
        if part:
            sills.slice_of(m, fine, part, a, c, yc + 0.08, back, z0, d, k, tint)
        if thing:
            sx = thing_at if thing_at is not None else (0.0, 0.24, -0.26, 0.12, -0.14)[k % 5] * (w - 0.3)
            with self.at((xm + sx, y + 0.07, z0)):
                sills.stand(self.a, m, fine, thing, k, self.next_string)
        if candles == 3:  # an arch of three on one foot
            wood = hue("#5a3420", "walnut")
            m.box((xm - 0.125, y - 0.052, z0 + 0.002), (xm + 0.125, y - 0.008, z0 + 0.024), "walnut", wood, skip="b")
            m.box((xm - 0.034, y - 0.046, z0 + 0.024), (xm + 0.034, y - 0.014, z0 + 0.078), "walnut", hue("#6a3e26", "walnut"), skip="b")
            for dx, up in ((-0.095, 0.02), (0, 0.075), (0.095, 0.02)):
                self.candle(xm + dx, z0 + up, y - 0.03, 0.1)
        elif candles:
            self.candle(xm, z0, y - 0.03)
        if much > 0:
            # The lamp is halfway into the box, so the cloth is brightest beside it and what stands between throws its shape on it.
            lx = at if at is not None else xm + (0.24 if k % 2 else -0.22) * w * (0 if slit else 1)
            lz, ly = z0 + (z1 - z0) * high, back - 0.25 if slit else yc + (back - yc) * 0.52
            if not slit:
                with self.at((lx, ly, lz)):
                    sills.lampshade(m, fine, min(1.6, 7 * much), foot=max(0.12, lz - z0 + 0.05), hue="#ffb860" if color[0] >= color[2] else "#a8c0ff")
            if fine:
                self.a.lamp(lamp, (lx, ly, lz), much, color, 0.05, room=room)
                # Shadow rays do not get through cloth, but light does. For the snow outside and the air, a drawn window is a lamp of its own, as wide as it is; walls do not count it.
                through = {"curtain": 0.9, "blind": 0.55, "shade": 0.5 * down}.get(style, 0.0)
                for q in range(n_ := max(1, round(w / 0.9)) if through else 0):
                    self.a.lamp("window", (x0 + w * (q + 0.5) / n_, -0.35, (z0 + z1) / 2), much * through / n_, color, 0.3)
        elif faint > 0 and fine and not slit and part == "door":
            self.a.lamp("ceiling", (xm, back - 0.35, d - 0.12), faint, (1, 0.45, 0.14), 0.05, room=room)

    def claim(self, what: str, lo: Sequence[float], hi: Sequence[float]) -> None:
        """Rooms and boxes behind windows lie in one house: says so if two of them would stand in each other."""
        if not self.fine:
            return
        q = np.array([self.m.world((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        p, r = q.min(0), q.max(0)
        for other, u, v in self.claimed:
            deep = np.minimum(r, v) - np.maximum(p, u)
            if (deep > 0.02).all():
                print(f"  IN EACH OTHER: {what} and {other}, by {np.round(deep, 2)}", flush=True)
        self.claimed.append((what, p, r))

    def drape(self, x0: float, x1: float, z0: float, z1: float, y: float, tint: Tint, tie: int = 0, mat: str = "curtain") -> None:
        """Cloth hanging in folds. tie: -1 or 1, held back to that side."""
        sills.cloth(self.m, self.fine, x0, x1, z0, z1, y, tint, x0 * 3.2 + z0, tie=tie, mat=mat)

    def blind(self, r: Rect, down: float, tint: Tint = WHITE, tilt: float = 40, lean: float = 0.0, y: float = 0.108) -> None:
        """Slats before a real room, let down so far."""
        sills.slats(self.m, self.fine, r[0] + 0.012, r[2] - 0.012, r[3] - (r[3] - r[1]) * down, r[3] - 0.004, y, tint, tilt, 5, lean=lean)

    def handprint(self, x: float, z: float, k: float = 0.5, y: float = 0.052) -> None:
        """Flour, on the inside of the glass, small. Thin enough for the room's light to come through."""
        if not self.fine:
            return
        t = hue("#f0e8d8", "curtain")
        self.m.poly([(x + k * u, y, z + k * v) for u, v in ((-0.03, 0.0), (0.02, -0.008), (0.042, 0.02), (0.042, 0.062), (0.0, 0.074), (-0.038, 0.06), (-0.044, 0.025))], "curtain", t)
        for u, v, a, long in ((-0.034, 0.068, 108, 0.045), (-0.01, 0.078, 96, 0.056), (0.013, 0.077, 84, 0.052), (0.036, 0.066, 70, 0.04), (0.046, 0.03, 28, 0.036)):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            self.m.poly([(x + k * (u + c * p - s * q), y, z + k * (v + s * p + c * q)) for p, q in ((0.004, -0.0075), (long - 0.006, -0.0075), (long, 0.0), (long - 0.006, 0.0075), (0.004, 0.0075))], "curtain", t)

    def candle(self, x: float, z: float, y: float = 0.1, tall: float = 0.15) -> None:
        """An electric candle on the sill: ivory plastic, a drip, a C7."""
        ivory = hue("#efe6cf", "plastic")
        if self.fine:
            self.m.lathe([(0.036, 0), (0.036, 0.008), (0.016, 0.02), (0.0115, 0.03), (0.0115, tall), (0.0135, tall + 0.005), (0.0135, tall + 0.022), (0.0, tall + 0.023)], "plastic", 8, (x, y, z), ivory)
            self.a.bulb("candle", "white", (x, y, z + tall + 0.02), (0, 0, 1), string=self.next_string())
        else:
            self.m.lathe([(0.02, 0), (0.0115, 0.03), (0.0115, tall + 0.02)], "plastic", 3, (x, y, z), ivory)

    def next_string(self) -> int:
        self.strings += 1
        return self.strings - 1

    # --- Rooms
    def room(self, kind: str, x0: float, x1: float, deep: float, floor: float, ceil: float, windows: Sequence[Rect], seed: int = 0, y: float = 0.18, inside: tuple[str, Tint] = ("plaster", ROOM), preset: str = "", detail: int = 0, far: int = 3000,
             **options: object) -> None:
        """A real room behind windows of the wall being built, x0 to x1 along it. The window wall's inside and its reveals are ours, the rest is rooms.furnish's.
        detail: thin it to so many triangles even close by, for rooms nobody gets near."""
        if QUICK:
            return
        lay(self.m, floor, [(x0, ceil), (x1, ceil)], list(windows), [(-1e9, -1e9, 1e9, 1e9, *inside)], y=y, flip=True)
        for r in windows:
            tunnel(self.m, r, self.lip, y, "trim", WHITE)
        from thin import thinned

        name = str(options.get("name", kind))
        seen = np.array([[self.m.world((x, 0, z)) for x, z in ((a, b), (c, b), (c, d), (a, d))] for a, b, c, d in windows])
        self.claim(f"room {name}", (x0, y, floor), (x1, y + deep, ceil))
        with self.at((x0, y, floor)):
            if self.fine:
                from rooms import furnish, furnish_preset

                m, i, j = self.m, len(self.m.faces), len(self.m.verts)
                k = m.count
                a, b, c, d = windows[0]
                options.setdefault("window", ((a + c) / 2 - x0, c - a, d - b, b - floor))
                got = furnish_preset(self.a, preset, x1 - x0, deep, ceil - floor, **options) if preset else furnish(self.a, kind, x1 - x0, deep, ceil - floor, seed, **options)
                m.uvs[i:] = [np.nan_to_num(q) for q in m.uvs[i:]]  # faces without area come with no direction
                self.rooms[name] = (m.faces[i:], m.uvs[i:], m.mats[i:], m.tints[i:], m.smooth[i:], np.vstack(m.verts[j:]), k)
                self.strings = max([self.strings, *(b["string"] + 1 for b in self.a.bulbs)])
                print(f"  room {name}: {got.get('triangles', '?')} triangles")
                if detail:
                    for part in (m.faces, m.uvs, m.mats, m.tints, m.smooth):
                        del part[i:]
                    del m.verts[j:]
                    m.count = k
                    thinned(m, self.rooms[name], detail, seen, (2.5, 6.0, 12.0))
            else:
                n = self.m.triangles
                thinned(self.m, self.rooms[name], far, seen)
                print(f"  far {name}: {self.m.triangles - n} triangles", flush=True)

    # --- Doors
    def slab(self, r: Rect, y: float, panels: Sequence[Rect], mat: str, tint: Tint, depth: float = 0.012, edge: float = 0.0) -> None:
        """A board with raised panels sunk into it."""
        m = self.m
        if not self.fine:
            m.poly([(r[0], y, r[1]), (r[2], y, r[1]), (r[2], y, r[3]), (r[0], y, r[3])], mat, tint)
            dim = (*(v * 0.8 for v in tint[:3]), tint[3])
            for a, b, c, d in panels:
                m.poly([(a, y - 0.004, b), (c, y - 0.004, b), (c, y - 0.004, d), (a, y - 0.004, d)], mat, dim)
            return
        lay(m, r[1], [(r[0], r[3]), (r[2], r[3])], list(panels), [(-1e9, -1e9, 1e9, 1e9, mat, tint)], y=y)
        for a, b, c, d in panels:
            v = []
            for inset, back in ((0, 0), (0.012, depth), (0.03, depth), (0.055, depth * 0.25)):
                v += [(a + inset, y + back, b + inset), (c - inset, y + back, b + inset), (c - inset, y + back, d - inset), (a + inset, y + back, d - inset)]
            f = [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in (0, 1, 2) for i in range(4)]
            m.add(np.array(v), [*f, (12, 13, 14, 15)], mat, tint)
        if edge:
            ring(m, r, 0.001, y, y + edge, mat, tint, inner=y, sides="o")

    def door(self, x: float, z: float, paint: tuple[str, Tint], w: float = 0.91, tall: float = 2.03, style: str = "six", storm: tuple[str, Tint] | None = None, sides: Sequence[int] = (), side: float = 0.32, trim: float = 0.09, trim_tint: Tint = WHITE,
             hall: float = 0.12, transom: float = 0.0, knob: int = 1, brass: Tint | None = None, step: bool = True) -> Rect:
        """x: the slab's middle; z: its foot. sides: -1 and or 1 for sidelights. knob: 1 right, -1 left. hall: how bright it is behind."""
        m, fine = self.m, self.fine
        x0, x1, z1 = x - w / 2, x + w / 2, z + tall
        a, b = x0 - (side + 0.05 if -1 in sides else 0), x1 + (side + 0.05 if 1 in sides else 0)
        top = z1 + (transom + 0.05 if transom else 0)
        whole = (a, z, b, top)
        self.holes.append(whole)
        ring(m, whole, trim, -0.03, 0.0, "trim", trim_tint, inner=0.09, grow=True)
        if fine:
            nosed(m, (a - trim - 0.015, -0.05, top + trim), (b + trim + 0.015, 0.0, top + trim + 0.022), "trim", trim_tint, 0.006)
        gold = brass or hue("#c08a34", "metal")
        glass: list[Rect] = []
        for s in sides:
            c0, c1 = (a, x0 - 0.05) if s < 0 else (x1 + 0.05, b)
            m.box((x0 - 0.05 if s < 0 else x1, 0.0, z), (x0 if s < 0 else x1 + 0.05, 0.09, z1), "trim", trim_tint, skip="kbt")
            self._sashes((c0, z + 0.55, c1, z1), "fix", (1, 4), trim_tint)
            self.slab((c0, z, c1, z + 0.55), 0.03, [(c0 + 0.05, z + 0.08, c1 - 0.05, z + 0.47)], "trim", trim_tint, 0.01)
            glass.append((c0, z + 0.55, c1, z1))
        if transom:
            m.box((a, 0.0, z1), (b, 0.09, z1 + 0.05), "trim", trim_tint, skip="klr")
            self._sashes((a, z1 + 0.05, b, top), "fix", (max(3, round((b - a) / 0.3)), 1), trim_tint)
            glass.append((a, z1 + 0.05, b, top))
        y, p = 0.055, []
        c, g = 0.115, 0.055
        l, r = (x0 + c, x - g), (x + g, x1 - c)
        if style == "six":
            p = [(q[0], z + u, q[1], z + v) for q in (l, r) for u, v in ((0.2, 0.75), (0.93, 1.57), (1.68, 1.9))]
        elif style in ("oval", "fan"):
            p = [(q[0], z + u, q[1], z + v) for q in (l, r) for u, v in (((0.18, 0.5),) if style == "oval" else ((0.2, 0.75), (0.93, 1.5)))]
        elif style == "lights":  # three small panes stepping up, as on ranches of the sixties
            p = []
        self.slab((x0, z + 0.01, x1, z1), y, p, *paint, 0.014)
        warm = (1.0, 0.36, 0.075, 0.006 + 0.05 * min(hall, 0.5))
        if style == "lights":
            for k in range(3):
                q = (x - 0.27 + k * 0.19, z + 1.28 + k * 0.13, x - 0.11 + k * 0.19, z + 1.5 + k * 0.13)
                ring(m, q, 0.018, y - 0.012, y, *paint, inner=y)
                m.poly([(q[0], y - 0.003, q[1]), (q[2], y - 0.003, q[1]), (q[2], y - 0.003, q[3]), (q[0], y - 0.003, q[3])], *(("lit", warm) if hall > 0 else ("glass_dark", PLAIN)))
        if style in ("oval", "fan"):
            n = 32 if fine else 8
            t = np.linspace(0, 2 * np.pi if style == "oval" else np.pi, n + 1)
            cz, rx, rz = (z + 1.18, 0.21, 0.52) if style == "oval" else (z + 1.62, 0.3, 0.24)
            o = np.stack([x + (rx + 0.035) * np.cos(t), np.full(n + 1, y - 0.014), cz + (rz + 0.035) * np.sin(t)], -1)
            i = np.stack([x + rx * np.cos(t), np.full(n + 1, y - 0.004), cz + rz * np.sin(t)], -1)
            m.add(np.vstack([o, i]), [(k, k + 1, n + 2 + k, n + 1 + k) for k in range(n)], *paint)
            m.add(np.vstack([i, [(x, y - 0.003, cz)]]), [(k, k + 1, n + 1) for k in range(n)], *(("lit", warm) if hall > 0 else ("glass_dark", PLAIN)))
            if fine:
                for q in (np.linspace(0, np.pi, 6)[1:-1] if style == "fan" else np.linspace(0, 2 * np.pi, 9)[:-1]):
                    m.tube([(x, y - 0.006, cz), (x + rx * math.cos(q), y - 0.006, cz + rz * math.sin(q))], 0.004, "metal", 3, gold, caps=False)
        if fine:
            kx = x + knob * (w / 2 - 0.07)
            for dz, rad in ((0.95, 0.028), (1.13, 0.022)):
                m.push((kx, y, z + dz), 0, 90)
                m.lathe([(0.032, 0), (0.03, 0.008), (0.012, 0.014), (0.012, 0.03), (rad, 0.04), (rad * 0.85, 0.056), (0, 0.06)] if dz < 1 else [(0.026, 0), (0.024, 0.014), (0, 0.016)], "metal", 10, tint=gold)
                m.pop()
            if z > 0.2 and style != "lights":  # a spyhole
                with self.at((x, y, z + 1.52 if style == "six" else z + 1.5), 0, 90):
                    m.lathe([(0.011, 0), (0.0105, 0.003), (0.007, 0.004)], "metal", 12, tint=gold)
                    m.lathe([(0.007, 0.003), (0, 0.0035)], "glass_dark", 12)
            for q in (0.2, 1.0, 1.8):  # hinges, on the side the knob is not
                m.box((x - knob * (w / 2 + 0.004) - 0.008, y - 0.012, z + q), (x - knob * (w / 2 + 0.004) + 0.008, y + 0.002, z + q + 0.09), "metal", gold, skip="k")
        if step:
            pale = hue("#c4bfb2", "trim")  # a worn board: metal would be a black gap at night
            nosed(m, (a, -0.055, z - 0.03), (b, 0.062, z + 0.026), "trim", pale, 0.008) if fine else m.box((a, -0.055, z - 0.03), (b, 0.062, z + 0.026), "trim", pale, skip="kb")
        if storm:
            s = (x0 + 0.005, z + 0.012, x1 - 0.005, z1 - 0.005)
            ring(m, s, 0.065, -0.012, 0.012, *storm, inner=0.012)
            mid = z + 0.86
            m.box((s[0] + 0.06, -0.012, mid - 0.03), (s[2] - 0.06, 0.012, mid + 0.03), *storm, skip="klr")
            self.slab((s[0] + 0.065, z + 0.07, s[2] - 0.065, z + 0.42), 0.0, [], *storm)
            if fine:
                for u, v in ((z + 0.42, mid - 0.03), (mid + 0.03, z1 - 0.07)):
                    self.a.pane.poly([(s[0] + 0.065, 0, u), (s[2] - 0.065, 0, u), (s[2] - 0.065, 0, v), (s[0] + 0.065, 0, v)], "glass_dark")
                kx = x + knob * (w / 2 - 0.035)
                m.box((kx - 0.012, -0.05, z + 0.93), (kx + 0.012, -0.012, z + 1.07), "metal", BLACK, skip="k")
                m.tube([(x - knob * (w / 2 - 0.05), 0.018, mid - 0.06), (x + knob * 0.02, 0.018, mid - 0.06)], 0.014, storm[0], 12, storm[1])
                m.tube([(x + knob * 0.02, 0.018, mid - 0.06), (x + knob * 0.2, 0.018, mid - 0.06)], 0.0045, "metal", 8, hue("#a9abab", "metal"))
                m.box((kx - 0.019, -0.016, z + 0.9), (kx + 0.019, -0.012, z + 1.1), "metal", BLACK, skip="k")
                for q in (0.12, 1.0, 1.84):
                    m.box((x - knob * (w / 2 - 0.004) - 0.011, -0.02, z + q), (x - knob * (w / 2 - 0.004) + 0.011, -0.008, z + q + 0.07), *storm, skip="k")
        if glass and hall > 0:
            # The hall's light shows through the side panes: a shallow box with a thin curtain.
            d = 0.11
            for r_ in glass:
                self.behind(r_, "curtain", y=d, much=hall * 0.5, depth=0.35, pad=(0.01, 0.01, 0.01, 0.01), high=0.7, at=(r_[0] + r_[2]) / 2, lip=0.09)
        elif glass:
            for r_ in glass:  # wider than the pane, or one looks past it from the side
                q = (r_[0] - 0.06, r_[1] - 0.05, r_[2] + 0.06, r_[3] + 0.05)
                m.poly([(q[0], 0.1, q[1]), (q[2], 0.1, q[1]), (q[2], 0.1, q[3]), (q[0], 0.1, q[3])], "glass_dark")
        return whole

    def garage(self, x: float, w: float, tall: float = 2.13, z: float = -0.12, cols: int = 8, rows: int = 4, paint: tuple[str, Tint] = ("trim", WHITE), trim: Tint = WHITE, windows: bool = False, flush: bool = False) -> Rect:
        """Four sections with pressed panels. windows: a row of small dark panes in the third section."""
        m = self.m
        r = x0, z0, x1, _z1 = (x - w / 2, z, x + w / 2, z + tall)
        self.holes.append(r)
        ring(m, r, 0.1, -0.025, 0.0, "trim", trim, inner=0.12, grow=True)
        y, h, c = 0.09, tall / rows, w / cols
        panes = []
        for j in range(rows):
            a, b = z0 + j * h + (0.004 if self.fine else 0), z0 + (j + 1) * h
            cells = [(x0 + i * c + 0.05, a + 0.085, x0 + (i + 1) * c - 0.05, b - 0.085) for i in range(cols)]
            if windows and j == rows - 2:
                panes = cells
            self.slab((x0, a, x1, b), y, [] if flush or (windows and j == rows - 2) else cells, *paint)
            if self.fine and j:
                m.poly([(x0, y + 0.012, a - 0.004), (x1, y + 0.012, a - 0.004), (x1, y, a), (x0, y, a)], "rubber")
        for q in panes:
            ring(m, q, 0.02, y - 0.012, y, *paint, inner=y)
            m.poly([(q[0], y - 0.002, q[1]), (q[2], y - 0.002, q[1]), (q[2], y - 0.002, q[3]), (q[0], y - 0.002, q[3])], "glass_dark")
        m.box((x0, y - 0.01, z0 - 0.03), (x1, y + 0.02, z0 + 0.02), "rubber", skip="kblr")
        if self.fine:
            m.box((x - 0.06, y - 0.04, z0 + h + 0.1), (x + 0.06, y - 0.03, z0 + h + 0.125), "metal", BLACK)
            for k in (-0.05, 0.05):
                m.box((x + k - 0.008, y - 0.035, z0 + h + 0.1), (x + k + 0.008, y, z0 + h + 0.125), "metal", BLACK, skip="kf")
        return r

    # --- Snow lying on narrow things: sills, rails, sockets, gutters
    def snow_bar(self, path: Sequence[Sequence[float]], w: float, tall: float, seg: float = 0.2, tag: str = "", over: float = 0.006, sag: float = 0.0, gaps: float = 0.0) -> None:
        """A ridge along the path. sag: how much lower in the middle than at the ends; gaps: share of it that has dropped off."""
        rng, p = self.rand("bar" + tag), np.asarray(path, float)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if run[-1] < 0.03:
            return
        long = float(run[-1])
        # It thins out toward both ends; on a sill the wind has pushed it into one corner, where it is higher and ends sooner.
        side_, near, far = 1.0 if rng.random() < 0.5 else -1.0, min(0.09 if sag else 0.07, 0.3 * long), min(0.34 if sag else 0.07, 0.45 * long)
        e0, e1 = (near, far) if side_ < 0 else (far, near)
        mid = np.linspace(e0, long - e1, max(1, round((long - e0 - e1) / (seg if self.fine else seg * 5))) + 1)
        rise = np.array([0, 0.06, 0.2, 0.42, 0.7] if self.fine else [0, 0.3])
        d_ = np.r_[e0 * rise, mid, long - (e1 * rise)[::-1]]
        s = d_ / long
        q = np.stack([np.interp(d_, run, p[:, k]) for k in range(3)], -1)
        d = np.gradient(q, axis=0)
        side = np.stack([d[:, 1], -d[:, 0], np.zeros(len(d))], -1)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        full = np.sqrt(np.clip(1 - (1 - np.clip(np.minimum(d_ / e0, (long - d_) / e1), 0, 1)) ** 2, 0, 1))
        corner = np.exp(-(d_ if side_ < 0 else long - d_) / (0.2 * long + 0.06))
        amp = tall * (1 - 0.8 * sag + 1.5 * sag * corner) * full * (1 + 0.14 * np.sin(d_ * 5.1 + rng.uniform(0, 6)) + 0.05 * np.sin(d_ * 13 + rng.uniform(0, 6)))
        if gaps:
            amp = amp * smooth(-0.15, 0.1, np.sin(d_ * 2.3 + rng.uniform(0, 6)) + 1 - 2 * gaps)
        amp = np.maximum(amp, 0.03 * tall)
        w_ = (w * (0.3 + 0.7 * full**0.7))[:, None]
        section = [(-0.5, 0, -1), (-0.5, 0.42, -1), (-0.3, 0.88, 0), (0.02, 1, 0), (0.3, 0.86, 0), (0.5, 0.4, 1), (0.5, 0, 1)] if self.fine else [(-0.5, 0, 0), (0, 1, 0), (0.5, 0, 0)]
        k = len(section)
        v = np.concatenate([q + side * (a * w_ + o * over) + np.stack([0 * s, 0 * s, amp * b - (0.004 if b == 0 else 0)], -1) for a, b, o in section])
        r = len(s)
        first = len(self.m.faces)
        self.m.add(v, [(c * r + i, (c + 1) * r + i, (c + 1) * r + i + 1, c * r + i + 1) for c in range(k - 1) for i in range(r - 1)], "snow", PLAIN, smooth=True)
        # What is only a hand wide has a rim of a finger, or crumbling would eat it whole and show the shade behind it.
        rimmed(self.m, first, wide=min(0.04, 0.16 * w))


def rimmed(m: Mesh, first: int, lowest: Sequence[tuple[int, int]] = (), wide: float = 0.04) -> None:
    """Tells the page where a lump of snow ends, so that it can crumble it into grains there: blue of the tint is 0 along the edge of what was added last (its faces from `first` on), 0.5 from
    `wide` metres inward. lowest: further lines that count as its edge, as pairs of its corners, for sheets that roll in under themselves."""
    v = m.verts[-1]
    base = m.count - len(v)
    _, same = np.unique(np.round(v, 5), axis=0, return_inverse=True)
    same = same.ravel()
    met: dict[tuple[int, int], int] = {}
    ends: dict[tuple[int, int], tuple[int, int]] = {}
    for f in m.faces[first:]:
        for i, j in zip(f, (*f[1:], f[0]), strict=True):
            a, b = int(same[i - base]), int(same[j - base])
            if a != b:
                key = (min(a, b), max(a, b))
                met[key] = met.get(key, 0) + 1
                ends[key] = (i - base, j - base)
    line = np.array([ends[k] for k, n in met.items() if n == 1] + list(lowest))
    if not len(line):
        return
    a, along = v[line[:, 0]], v[line[:, 1]] - v[line[:, 0]]
    t = np.clip(((v[:, None] - a[None]) * along[None]).sum(-1) / np.maximum((along**2).sum(-1), 1e-12), 0, 1)
    far = np.linalg.norm(v[:, None] - a[None] - along[None] * t[..., None], axis=-1).min(1)
    blue = 0.5 * smooth(0, wide, far)
    for k in range(first, len(m.faces)):
        m.tints[k] = np.array(m.tints[k])
        m.tints[k][:, 2] = blue[[i - base for i in m.faces[k]]]


# --- Flat things
def lay(m: Mesh, z0: float, tops: Sequence[tuple[float, float]], holes: Sequence[Rect], skins: Sequence[tuple], y: float = 0.0, flip: bool = False) -> None:
    """A wall with holes, as one sheet without loose joints. tops: upper edge from left to right. flip: seen from the other side (+y)."""
    left, right = tops[0][0], tops[-1][0]
    top = max(z for _, z in tops)
    patches = skins[1:]
    clip = lambda vals, lo, hi: sorted({round(min(max(v, lo), hi), 5) for v in vals})
    xs = clip([left, right, *(v for h in holes for v in (h[0], h[2])), *(v for p in patches for v in (p[0], p[2])), *(x for x, _ in tops)], left, right)
    zs = clip([z0, top, *(v for h in holes for v in (h[1], h[3])), *(v for p in patches for v in (p[1], p[3])), *(z for _, z in tops)], z0, top)
    many: dict[int, tuple[dict, list]] = {}
    for a, b in itertools.pairwise(xs):
        for c, d in itertools.pairwise(zs):
            u, v = (a + b) / 2, (c + d) / 2
            if any(h[0] < u < h[2] and h[1] < v < h[3] for h in holes):
                continue
            poly = [(a, c), (b, c), (b, d), (a, d)]
            for (p, q), (r, s) in itertools.pairwise(tops):
                if r > p + 1e-9:
                    poly = below(poly, p, q, (s - q) / (r - p))
            if len(poly) < 3:
                continue
            which = max(i for i, k in enumerate(skins) if k[0] < u < k[2] and k[1] < v < k[3])
            index, faces = many.setdefault(which, ({}, []))
            f = list(dict.fromkeys(index.setdefault((round(p, 5), round(q, 5)), len(index)) for p, q in poly))
            if len(f) > 2:
                faces.append(f[::-1] if flip else f)
    for which, (index, faces) in many.items():
        m.add(np.array([(p, y, q) for p, q in index]), faces, skins[which][4], skins[which][5])


def below(poly: list[tuple[float, float]], x: float, z: float, slope: float) -> list[tuple[float, float]]:
    """The part of a polygon under a line."""
    side = [q - z - slope * (p - x) for p, q in poly]
    out = []
    for i, (p, s) in enumerate(zip(poly, side)):
        r, t = poly[(i + 1) % len(poly)], side[(i + 1) % len(poly)]
        if s <= 1e-9:
            out.append(p)
        if (s > 1e-9) != (t > 1e-9) and abs(s - t) > 1e-9:
            k = s / (s - t)
            out.append((p[0] + (r[0] - p[0]) * k, p[1] + (r[1] - p[1]) * k))
    return out


def ring(m: Mesh, r: Rect, t: float, y0: float, y1: float, mat: str, tint: Tint, inner: float | None = None, sides: str = "foi", grow: bool = False, arch: bool = False, fill: tuple[str, Tint] = ("trim", WHITE)) -> None:
    """A frame. A sash lies inside r; a casing grows outward from the opening r by t. inner: how far back its inside goes. sides: front, outside, inside."""
    x0, z0, x1, z1 = r
    o, i = ((x0 - t, z0 - t, x1 + t, z1 + t), r) if grow else (r, (x0 + t, z0 + t, x1 - t, z1 - t))
    inner = y1 if inner is None else inner
    if arch:
        n, w = 16, (x1 - x0) / 2
        a = np.linspace(0, math.pi, n + 1)
        c, s = (x0 + x1) / 2, z1 - w
        outline = lambda g, bottom: [(x0 - g, bottom), (x1 + g, bottom), *((c + (w + g) * math.cos(q), s + (w + g) * math.sin(q)) for q in a)]
        p, q = outline(t, z0 - t), outline(0, z0)
        # What the square hole leaves open above the arch.
        for k in range(n):
            (u, v), (u2, v2) = q[k + 2], q[k + 3]
            m.poly([(u, 0, v), (u, 0, z1), (u2, 0, z1), (u2, 0, v2)], *fill)
    else:
        p, q = [[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])] for b in (o, i)]
    n = len(p)
    v = [(x, y0, z) for x, z in p] + [(x, y0, z) for x, z in q] + [(x, y1, z) for x, z in p] + [(x, inner, z) for x, z in q]
    f = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)] if "f" in sides else []
    if "o" in sides:
        f += [(k, 2 * n + k, 2 * n + (k + 1) % n, (k + 1) % n) for k in range(n)]
    if "i" in sides:
        f += [(n + k, n + (k + 1) % n, 3 * n + (k + 1) % n, 3 * n + k) for k in range(n)]
    m.add(np.array(v), f, mat, tint)


def square(m: Mesh, points: Sequence[Sequence[float]], r: float, mat: str, tint: Tint, sides: int = 4) -> None:
    """A square bar along the points, its faces flat; r: from its middle to its corners."""
    first = len(m.faces)
    m.tube(points, r, mat, sides, tint, caps=False)
    m.smooth[first:] = [False] * (len(m.faces) - first)


def nosed(m: Mesh, lo: Sequence[float], hi: Sequence[float], mat: str, tint: Tint, r: float = 0.007) -> None:
    """A board whose front edge (-y) is rounded over: sills, inside and out. Its back is left open."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    prof = [(y1, z1), (y0 + r, z1), (y0 + r * 0.3, z1 - r * 0.3), (y0, z1 - r), (y0, z0 + r), (y0 + r, z0), (y1, z0)]
    n = len(prof)
    v = np.array([(x, y, z) for x in (x0, x1) for y, z in prof])
    m.add(v, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], mat, tint, smooth=False)
    m.add(v, [tuple(range(n))[::-1], tuple(range(n, 2 * n))], mat, tint)


def tunnel(m: Mesh, r: Rect, y0: float, y1: float, mat: str, tint: Tint) -> None:
    """The four sides of an opening, seen from within it."""
    x0, z0, x1, z1 = r
    v = [(x, y, z) for y in (y0, y1) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
    m.add(np.array(v), [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)], mat, tint)
