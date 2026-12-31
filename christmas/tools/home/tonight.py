"""What is not the same any more when one comes back (docs/DEEDS.md), and what these four own in 1996. Somebody is always just out of the room: a present gets wrapped and is under the tree, a mother has been home for her supper, the
receiver by the sofa breathes until one has looked in on the baby. And her strip of film over the set: twelve black frames, one for every other house of the street, and in each what this camera has seen since.
Comes after the rooms, on what they have built: nothing of theirs is left out because something here hides it. World axes of the plan, floor at 0."""

from __future__ import annotations

import math

import numpy as np
from girl import height
from kit import Asset, Mesh, srgb
from kitchen import TX, TY, TZ, fork, saved, stroke
from nineties import (
    baby_monitor,
    ball_pen,
    catalogue,
    tape_player,
    video_tape,
)
from parents import BED, LIES
from prints import NINETIES, hang
from small import blob, ink
from things import at, ball, dim, present, quad
from walls import on

from film import strip

STREET = [n[5:] for n in NINETIES if n.startswith("n_at_")]
LIVING, PARENTS, GIRL, BATH, BABY = (-4.2, 0.7, -0.75, 3.35), (-6.0, 4.5, -2.7, 7.3), (-8.7, 0.3, -6.2, 2.5), (-5.9, 1.0, -4.6, 3.2), (-8.7, 4.5, -6.35, 7.3)
DINING, KITCHEN, FAR, YARD, PORCH = (1.3, 0.2, 3.7, 2.4), (-1.8, 4.6, 3.7, 7.4), (-8.8, 3.35, -6.2, 4.3), (-1.6, 8.0, 0.2, 9.4), (-1.0, -2.6, 1.0, -0.4)


def any_of(a: Asset, name: str, boxes: tuple, after: str = "") -> None:
    for box in boxes:
        a.deed(name, box, after=after)


def boxed(p: Mesh, first: int, room: float = 0.001) -> tuple[list[float], list[float]]:
    """The box round every corner added since `first` (a count of p.verts), in the asset's axes."""
    q = np.vstack(p.verts[first:])
    return (q.min(0) - room).tolist(), (q.max(0) + room).tolist()


def strip_of_film(a: Asset) -> None:
    """Black card and a white pencil: she has drawn herself a strip of film as long as the set is wide, twice. Its frames are black until she, who holds the camera tonight, has stood at that door."""
    p = a.near
    w, h, frame, tall = 1.34, 0.125, 0.0985, 0.0745
    black, white = srgb("#141416", "paper"), srgb("#c8c4b8", "paper")
    with on(p, "W", -4.40, 2.655, 1.86, roll=-0.7):
        n = 16  # it bellies a little between its tapes
        u = np.linspace(-w / 2, w / 2, n + 1)
        out = -0.002 - 0.0035 * np.sin((u / w + 0.5) * 3 * math.pi) ** 2
        off = lambda x: float(np.interp(x, u, out))
        v = np.vstack([np.c_[u, out, np.full(n + 1, z)] for z in (-h / 2, h / 2)])
        p.add(v, [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)], "paper", black, smooth=True)
        for k in range(34):  # holes along both its edges, cut from white paper, none quite where it should be
            x = -w / 2 + 0.022 + k * (w - 0.044) / 33
            for z in (-h / 2 + 0.0115, h / 2 - 0.0115):
                d = 0.0012 * math.sin(k * 2.7 + z * 90)
                quad(p, x - 0.0052, z - 0.0042 + d, x + 0.0052, z + 0.0042 + d, "paper", white, off(x) - 0.0007)
        for k, house in enumerate(STREET):
            x = -w / 2 + 0.062 + k * (w - 0.124) / 11
            with at(p, (x, off(x) - 0.0009, 0), roll=0.5 * math.sin(k * 1.9)):
                for x0, z0, x1, z1 in ((-frame / 2, -tall / 2, frame / 2, -tall / 2 + 0.0014), (-frame / 2, tall / 2 - 0.0014, frame / 2, tall / 2), (-frame / 2, -tall / 2, -frame / 2 + 0.0014, tall / 2), (frame / 2 - 0.0014, -tall / 2, frame / 2, tall / 2)):
                    quad(p, x0, z0, x1, z1, "paper", (0.42, 0.41, 0.38, 0), 0)
                first = len(p.verts)
                with at(p, (0, -0.0034, 0), roll=1.4 * math.sin(k * 2.3 + 1)):
                    hang(p, "wares", f"n_at_{house}", frame - 0.003, tall - 0.003, 0)
                lo, hi = boxed(p, first)
            a.piece(f"seen_{house}", lo, hi, "comes", f"been:{house}")
        for x, z, yaw in ((-w / 2 + 0.012, h / 2, 48), (w / 2 - 0.012, h / 2, -44), (-w / 2 + 0.012, -h / 2, -40), (w / 2 - 0.012, -h / 2, 47)):
            with at(p, (x, -0.0052, z), roll=yaw):
                strip(p, 0.05, 0.017, round(x * 9))


def parcel(p: Mesh) -> None:
    """The player in the red paper from the bed, a ribbon round it both ways, a card without a name."""
    present(p, 0.17, 0.132, 0.054, np.random.default_rng(5), 0, bow=True, pattern="plain")


def the_player(a: Asset) -> None:
    """Ringed twice in the catalogue. First it lies on the quilt beside the paper; then it is wrapped; then it is not there any more, and one parcel more lies by the tree."""
    p = a.near
    lies = LIES[0] if LIES else None
    up = (lambda x, y: height(lies, y - BED, -6.15 - x) + 0.011) if lies is not None else (lambda x, y: 0.56)
    top = lambda x, y, r: max(up(x + r * i, y + r * k) for i in (-1, 0, 1) for k in (-1, 0, 1)) + 0.002
    # On a dark patch, both of them: where a thing has lain its shadow stays baked, and on a pale one it would tell
    x, y = -5.159, 6.01
    first = len(p.verts)
    clear, p.through = p.through, None  # clear glass is a mesh of its own, which answers to nobody: its window would stay behind
    with at(p, (x, y, top(x, y, 0.05)), -9):
        tape_player(p, phones=None)
    p.through = clear
    lo, hi = boxed(p, first)
    any_of(a, "the player", (PARENTS,))
    any_of(a, "wrapped", (LIVING, KITCHEN, GIRL, BATH, BABY, FAR), "the player")
    any_of(a, "the parcel", (PARENTS,), "wrapped")
    any_of(a, "under the tree", (KITCHEN, DINING, GIRL, BATH, BABY, FAR, YARD, PORCH), "the parcel")
    a.piece("player", lo, hi, "goes", "wrapped")
    first, (x, y) = len(p.verts), (-4.82, 5.868)
    with at(p, (x, y, top(x, y, 0.06)), 3):
        parcel(p)
    a.piece("parcel_bed", *boxed(p, first), "comes", "wrapped", until="under the tree")
    first = len(p.verts)
    with at(p, (-0.90, 1.83, 0.0025), 24):
        parcel(p)
    a.piece("parcel_tree", *boxed(p, first), "comes", "under the tree")


def eaten(p: Mesh) -> None:
    """A dinner plate, larger than the one from under the foil: gravy wiped round with bread, a few peas she never liked, a crust, the fork across it."""
    china, blue = srgb("#d9d2bf", "glaze"), srgb("#4a6a94", "glaze")
    p.lathe([(0.082, 0.0), (0.086, 0.0), (0.090, 0.004), (0.118, 0.0095), (0.1405, 0.0165), (0.1425, 0.0182), (0.1415, 0.0196)], "glaze", 48, tint=dim(china, 0.9))
    p.lathe([(0.1415, 0.0196), (0.1385, 0.0194), (0.1345, 0.0184)], "glaze", 48, tint=blue)
    p.lathe([(0.1345, 0.0184), (0.108, 0.0112), (0.098, 0.0078), (0.090, 0.0062), (0.0004, 0.0060)], "glaze", 48, tint=china)
    brown = srgb("#6a3a18", "plastic")
    for k, (x, y, r, sq) in enumerate(((-0.028, 0.022, 0.034, 0.55), (0.020, 0.040, 0.022, 0.8), (-0.050, -0.012, 0.015, 1.2), (0.036, -0.040, 0.018, 0.6), (0.004, -0.058, 0.008, 1.0))):
        p.poly([(x + (u - x), y + (v - y) * sq, 0.0064 + 0.0001 * k) for u, v in blob(x, y, r, k + 3, 22, 0.8)], "plastic", dim(brown, 1.0 + 0.12 * (k % 3)))
    for x, y in ((0.046, 0.030), (0.054, 0.022), (0.047, 0.016), (-0.012, -0.050), (0.060, 0.034)):
        ball(p, (x, y, 0.0098), 0.0038, "plastic", srgb("#5e7e2c", "plastic"), 10, 6)
    with at(p, (-0.055, 0.050, 0.0066), 34):  # what is left of a slice
        for e, z, hue in ((0.0, 0.0, "#a8743c"), (0.0035, 0.0006, "#d8c49a")):
            o = [(-0.026 + e, -0.012 + e), (0.024 - e, -0.014 + e), (0.029 - e, 0.004), (0.016, 0.013 - e), (0.004, 0.008 - e), (-0.012, 0.014 - e), (-0.028 + e, 0.006)]
            p.add(np.array([(u, v, 0.0) for u, v in o] + [(u * 0.96, v * 0.96, 0.0105 + z) for u, v in o]), [(q, (q + 1) % 7, 7 + (q + 1) % 7, 7 + q) for q in range(7)] + [tuple(range(7, 14))], "paint", srgb(hue, "paint"))
    r = np.random.default_rng(12)
    for _ in range(14):
        x, y, t = float(r.normal(-0.02, 0.035)), float(r.normal(0.03, 0.03)), float(r.uniform(0, 3))
        with at(p, (x, y, 0.0068), math.degrees(t)):
            p.box((-0.0015, -0.001, 0), (0.0015, 0.001, 0.0012), "paint", srgb("#b8843c", "paint"), skip="b")
    with at(p, (0.052, -0.050, 0.0160), 40, pitch=-6.6), at(p, (0, 0, -0.0010)):  # its neck on the rim, its tines in the middle
        fork(p)


def her_plate(a: Asset, there: tuple[float, float, float], when: str) -> None:
    """Where a plate has stood under foil all evening no light was ever baked, so nothing that is built there can be seen. This one is lit elsewhere: in the coat closet, which is shut and empty, in a box of its own under a lamp that
    hangs over it as the one in the corner hangs over the table. The deed swings it across, about a hinge so far off that it hardly turns, and its light comes along."""
    p = a.near
    low = p.frames[1][2, 3]
    b, c = np.array((1.38, 4.10)), np.array(there[:2])
    x0, y0, x1, y1, z0, z1 = 1.08, 3.50, 1.68, 4.27, there[2] - 0.0006, 2.05
    for q in (((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)), ((x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1)), ((x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0)),
              ((x1, y1, z1), (x0, y1, z1), (x0, y1, z0), (x1, y1, z0)), ((x0, y1, z1), (x0, y0, z1), (x0, y0, z0), (x0, y1, z0)), ((x1, y0, z1), (x1, y1, z1), (x1, y1, z0), (x1, y0, z0))):
        p.poly(q, "plaster", (0.30, 0.25, 0.17, 0))
    a.lamp("ceiling", (float(b[0] + TX - c[0]), float(b[1] + TY - c[1]), 1.91 - low), 0.45, room="dining", size=0.035)
    for _ in range(6):  # the light is worked out finely only where a face could be: nobody can stand here, but the bake must think so
        a.floor([(x0 + 0.04, y0 + 0.04), (x1 - 0.04, y0 + 0.04), (x1 - 0.04, y1 - 0.04), (x0 + 0.04, y1 - 0.04)], 0, "wood")
    first = len(p.verts)
    with at(p, (*b, there[2]), 12):
        eaten(p)
    d, far = c - b, 20.0
    long = float(np.hypot(*d))
    hinge = (b + c) / 2 + np.array((-d[1], d[0])) / long * math.sqrt(far**2 - long**2 / 4)
    turn = 2 * math.degrees(math.asin(long / 2 / far))
    w = math.radians(turn)
    got = hinge + np.array(((math.cos(w), -math.sin(w)), (math.sin(w), math.cos(w)))) @ (b - hinge)
    assert np.hypot(*(got - c)) < 1e-6, "the plate would miss the table"
    a.piece("her plate", *boxed(p, first, 0.0003), "swings", when, hinge=(float(hinge[0]), float(hinge[1])), turn=turn, takes=0.05)


def her_supper(a: Asset) -> None:
    """Under foil, with a card. While one was elsewhere in the house she has been home for it and has gone back to her night: what is left is her plate, eaten off, and a heart cut from the red paper."""
    p = a.near
    first = len(p.verts)
    with at(p, (TX - 0.02, TY + 0.57, TZ + 0.0131), 178):
        saved(p)
    any_of(a, "the supper", (DINING,))
    any_of(a, "she was home", (GIRL, BATH, BABY, PARENTS, FAR, YARD, PORCH), "the supper")
    a.piece("supper", *boxed(p, first, 0.0004), "goes", "she was home")
    first = len(p.verts)
    with at(p, (TX - 0.02, TY + 0.57, TZ + 0.0065), 178), at(p, (-0.178, -0.005, 0.0055), 2):  # her fork, clean, on the napkin
        fork(p)
    a.piece("clean fork", *boxed(p, first, 0.0004), "goes", "she was home")
    her_plate(a, (TX - 0.02, TY + 0.57, TZ + 0.0126), "she was home")
    with at(p, (TX - 0.335, TY + 0.455, TZ + 0.0048), -70):  # a napkin nobody has used, dark, so that the shadow of what is to come does not show on it
        green = srgb("#1c3a2a", "cloth_plain")
        for k in range(2):
            with at(p, (0.002 * k, -0.002 * k, 0.0028 * k), 2.5 * k):
                p.bevel_box((-0.066, -0.066, 0), (0.066, 0.066, 0.0026), 0.0011, "cloth_plain", green)
    first = len(p.verts)
    t = np.linspace(-math.pi, 0, 17)
    k = 0.034
    half = np.c_[k * np.sin(t) ** 3, k * (0.8125 * np.cos(t) - 0.3125 * np.cos(2 * t) - 0.125 * np.cos(3 * t) - 0.0625 * np.cos(4 * t))]
    with at(p, (TX - 0.335, TY + 0.46, TZ + 0.0106), -76):
        for side in (1, -1):  # cut double, and it has not quite unfolded
            v = np.c_[half[:, 0] * side, half[:, 1], 0.0003 + 0.26 * np.abs(half[:, 0])]
            p.add(v, [range(17)[::-side]], "paper", ink("#b01820" if side > 0 else "#9c141c"))
    a.piece("heart", *boxed(p, first, 0.0002), "comes", "she was home")


def on_the_glass(a: Asset) -> None:
    """Beside her man in the fog of the mirror there is, the second time, somebody with a camera."""
    p = a.near
    wet = (0.16, 0.17, 0.19, 0)
    with on(p, "E", -4.50, 2.12, 1.35):
        p.push((-0.33, -0.115, 0))
        first = len(p.verts)
        ring_ = lambda x, z, r: np.array([(x + r * math.cos(t) * (1 + 0.05 * math.sin(2 * t)), z + r * math.sin(t)) for t in np.linspace(0.3, 0.3 + 2 * math.pi, 17)])
        for k, line in enumerate((ring_(0.262, 0.262, 0.0155), [(0.262, 0.246), (0.261, 0.20)], [(0.261, 0.20), (0.251, 0.163)], [(0.261, 0.20), (0.273, 0.164)], [(0.262, 0.232), (0.245, 0.238), (0.236, 0.255)],
                                  [(0.231, 0.255), (0.248, 0.255), (0.248, 0.269), (0.231, 0.269), (0.231, 0.255)])):
            stroke(p, np.array(line), 0.0056, wet, -0.0202 - 0.00004 * k, k, mat="chrome")
        lo, hi = boxed(p, first, 0.0002)
        p.pop()
    any_of(a, "the glass", (BATH,))
    any_of(a, "somebody drew", (LIVING, KITCHEN, GIRL, BABY, PARENTS, FAR), "the glass")
    a.piece("somebody", lo, hi, "comes", "somebody drew")


def the_receiver(a: Asset) -> None:
    """On the low table: its five lamps rise and fall as somebody breathes. Until one has gone and looked."""
    p = a.near
    with at(p, (-2.4, 2.78, 0), -4), at(p, (0.03, 0.055, 0.4102), 94):  # square to the house, or the box round its lamps would hold more than them
        breath = baby_monitor(p)
    a.deed("looked in", BABY)
    a.piece("breath", *breath, "blinks", "looked in")
    with on(p, "S", -8.22, 4.40), at(p, (-0.2, -0.13, 0.658), 14):
        baby_monitor(p, listens=True)


def carpet(p: Mesh) -> None:
    """Where she lies on her front to choose: the catalogue, open at the page, and the pen."""
    with at(p, (-3.42, 2.93, 0.003), -28):
        catalogue(p)
        with at(p, (0.02, -0.175, 0.0), 12):
            ball_pen(p)
    with at(p, (-7.52, 1.93, 0.002), 36):  # by the stage: what is done, part by part
        video_tape(p, 3, 2)


def tonight(a: Asset) -> None:
    p = a.near
    strip_of_film(a)
    the_player(a)
    her_supper(a)
    on_the_glass(a)
    the_receiver(a)
    carpet(p)
    from living import CLOCK
    if CLOCK:  # nobody has ever set it; in the end nobody has to
        a.piece("clock", *CLOCK[0], "blinks", "filmed")
