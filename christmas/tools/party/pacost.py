"""How many triangles each function of a room puts in, itself and those it calls, and which of them are near a way. usage: ~/.cache/vantage-agents/cpu tools/blender.sh -b --factory-startup -P tools/party/pacost.py -- ROOM [ROOM ...]"""

from __future__ import annotations

import collections
import importlib
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in ("props", "gran", "home", "houses", "kit", "rooms", "blue", "couple"):
    sys.path.insert(0, str(HERE.parent / q))
sys.path.insert(0, str(HERE))
from kit import Asset, Mesh, fresh

fresh()
cost: collections.Counter[str] = collections.Counter()
calls: collections.Counter[str] = collections.Counter()


def total(m: Mesh) -> int:
    done, n = getattr(m, "_told", (0, 0))
    n += sum(len(f) - 2 for f in m.faces[done:])
    m._told = (len(m.faces), n)  # type: ignore[attr-defined]
    return n


def watched(name: str, fn: types.FunctionType) -> types.FunctionType:
    def go(*a: object, **k: object) -> object:
        m = next((q if isinstance(q, Mesh) else q.near for q in a if isinstance(q, (Mesh, Asset))), None)
        if m is None:
            return fn(*a, **k)
        n = total(m)
        out = fn(*a, **k)
        cost[name] += total(m) - n
        calls[name] += 1
        return out
    return go  # type: ignore[return-value]


rooms = sys.argv[sys.argv.index("--") + 1 :]
where = {"hall": "pahall", "living": "paliving", "picture": "papicture", "kitchen": "pakitchen", "garage": "pagarage", "wing": "pacoats", "coats": "pacoats", "bath": "pabath"}
mods = {importlib.import_module(where[r]) for r in rooms}
new: dict[object, object] = {}
for m in mods:
    for n, f in list(vars(m).items()):
        if isinstance(f, types.FunctionType) and f not in new and f.__name__ not in ("at", "on", "dim", "srgb", "glow"):
            new[f] = watched(f"{f.__module__}.{n}", f)
for m in mods:
    for n, f in list(vars(m).items()):
        if isinstance(f, types.FunctionType) and f in new:
            setattr(m, n, new[f])
a = Asset("party_in", house=True)
a.near.push((0, 0, 0.35))
for r in rooms:
    getattr(importlib.import_module(where[r]), r)(a)
for k, v in cost.most_common(45):
    print(f"COST {v:7d} {calls[k]:4d} x {k}")
