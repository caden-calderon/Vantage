"""What each piece of a room costs in triangles. usage: tools/blender.sh -b --factory-startup -P tools/home/cost.py -- MODULE FUNCTION"""

from __future__ import annotations

import collections
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in (HERE.parent / "houses", HERE.parent / "kit", HERE.parent / "rooms", HERE):
    sys.path.insert(0, str(q))
from kit import Asset

module, name = sys.argv[sys.argv.index("--") + 1 :][:2]
m, a = importlib.import_module(module), Asset("cost")
spent, calls, deep = collections.Counter(), collections.Counter(), [0]


def watched(key: str, fn):
    def run(*args, **more):
        before, deep[0] = a.near.triangles if deep[0] == 0 else 0, deep[0] + 1
        try:
            return fn(*args, **more)
        finally:
            deep[0] -= 1
            if deep[0] == 0:
                spent[key] += a.near.triangles - before
                calls[key] += 1
    return run


for key, fn in list(vars(m).items()):
    if callable(fn) and getattr(fn, "__module__", "") in ("things", "rooms", "trees", "small", "borrow", module) and key not in (name, "at", "Room", "on", "flatly") and not isinstance(fn, type):
        setattr(m, key, watched(key, fn))
getattr(m, name)(a)
for key, n in spent.most_common(22):
    print(f"COST {n:6d} {calls[key]:4d} x {key}")
print("COST", a.near.triangles, "in all; the rest is plain boxes and tubes:", a.near.triangles - sum(spent.values()))
