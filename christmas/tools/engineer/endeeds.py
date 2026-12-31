"""What answers to whoever walks through (docs/DEEDS.md): one star less on the wagon when one comes back to the kitchen; and, once somebody has been out at the garden's loop and is in the house again, the signs that one more has come home:
the clock that had kept the hour of the branch's last train goes with the others, the small house in the street has its door shut and a lamp in the window that was dark, and the case from the small platform stands in the passage, as large as life."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from enplan import X0, X1, Y1
from kit import Asset

BENCH = (X0, 0.18, -1.15, 6.05)
ROOM = 0.0004
"""Round a piece's box: the page keeps places to a fifth of a millimetre."""


def deeds(a: Asset) -> None:
    a.deed("snack", (1.0, 5.3, X1, Y1), on="leave")
    # The post (enpost.py): what one leaves behind is sent, and is there when one comes to where it goes
    a.deed("star found", BENCH, on="enter", after="snack")
    a.deed("bitten", BENCH, on="leave", after="star found")
    a.deed("packet sent", BENCH, on="leave")
    a.deed("packet found", (0.15, 5.3, X1, Y1), on="enter", after="packet sent")
    a.deed("laid", (0.15, 5.3, X1, Y1), on="leave", after="packet found")
    a.deed("out", (-9.0, 13.0, 9.5, 24.0), on="enter")
    a.deed("home", (X0, -1.6, X1, 9.3), on="enter", after="out")  # on either doorstep: from there one does not yet see what has changed


@contextmanager
def piece(a: Asset, name: str, does: str, when: str, until: str = "") -> Iterator[None]:
    """Whatever is drawn into `near` within comes or goes with that deed."""
    p = a.near
    first = len(p.verts)
    yield
    v = np.vstack(p.verts[first:])
    a.piece(name, tuple((v.min(0) - ROOM).tolist()), tuple((v.max(0) + ROOM).tolist()), does, when=when, until=until)


def check(a: Asset) -> None:
    """As tools/pack.py will: a box holds its thing whole and nothing of anything else, with room to spare."""
    v = np.vstack(a.near.verts)
    for q in a.pieces:
        lo, hi = np.array(q["lo"]), np.array(q["hi"])
        held, near = ((v > lo) & (v < hi)).all(1), ((v > lo - ROOM / 2) & (v < hi + ROOM / 2)).all(1)
        cut = sum(0 < sum(held[i] for i in f) < len(f) for f in a.near.faces) if held.any() else -1
        if cut > 0:
            print("   ", [(a.near.mats[k], np.round(v[list(f)] - lo, 4).tolist()) for k, f in enumerate(a.near.faces) if 0 < sum(held[i] for i in f) < len(f)][:3], np.round(hi - lo, 4))
        print(f"  piece {q['name']}: {held.sum()} corners, {cut} faces cut, {(near & ~held).sum()} corners of others too near", flush=True)
