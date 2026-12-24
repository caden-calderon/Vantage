"""Builds props: everything that stands about, bar houses and trees.

usage: tools/blender.sh -b --factory-startup -P tools/props/build.py -- NAME ... | all | list

One file for each kind: figures.py the plastic ones that light up, snowmen.py what children made of snow, cars.py, park.py, street.py. shape.py is what they share.
Cars stand with their middle on the origin and their nose toward -y; everything else as docs/PLAN.md has it.
"""

import importlib
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "kit")]
from kit import fresh  # noqa: E402

FILES = ("figures", "snowmen", "cars", "park", "street")
MADE = {fn.__name__: fn for name in FILES if (Path(__file__).parent / f"{name}.py").exists() for fn in importlib.import_module(name).ASSETS}

words = sys.argv[sys.argv.index("--") + 1 :]
if words == ["list"]:
    print(*MADE)
for word in MADE if words == ["all"] else [w for w in words if w != "list"]:
    began = time.time()
    fresh()
    MADE[word]().save()
    print(f"  {time.time() - began:.1f} s", flush=True)
