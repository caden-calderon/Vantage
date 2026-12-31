"""Builds props: everything that stands about, bar houses and trees.

usage: tools/blender.sh -b --factory-startup -P tools/props/build.py -- NAME ... | all | list

One file for each kind: figures.py the plastic ones that light up, snowmen.py what children made of snow, cars.py, park.py, street.py,
yards.py what somebody put down in a yard a minute ago, kerb.py what the street and the park collect, sky.py what passes over. shape.py is what they share.
Cars stand with their middle on the origin and their nose toward -y; everything else as docs/PLAN.md has it.
"""

import importlib
import os
import sys
import time
from pathlib import Path

# numpy would wake every core for each tiny product.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "kit")]
import kit
from kit import fresh

if "PROPS_OUT" in os.environ:  # to try something without touching what others are using
    kit.KIT = Path(os.environ["PROPS_OUT"])

FILES = ("figures", "snowmen", "cars", "park", "street", "sky", "yards", "yards2", "kerb", "lawn", "fronts")
MADE = {fn.__name__: fn for name in FILES if (Path(__file__).parent / f"{name}.py").exists() for fn in importlib.import_module(name).ASSETS}
# What stands behind the houses: tools/backs/by_*.py, each with ASSETS of its own.
BACKS = Path(__file__).resolve().parents[1] / "backs"
sys.path.append(str(BACKS))
for file in sorted(BACKS.glob("by_*.py")):
    try:
        MADE |= {fn.__name__: fn for fn in importlib.import_module(file.stem).ASSETS}
    except Exception as e:  # noqa: BLE001 somebody is in the middle of writing it: the others still build
        print(f"{file.stem}: left out, {e!r}", flush=True)

words = sys.argv[sys.argv.index("--") + 1 :]
if words == ["list"]:
    print(*MADE)
for word in MADE if words == ["all"] else [w for w in words if w != "list"]:
    began = time.time()
    fresh()
    MADE[word]().save()
    print(f"  {time.time() - began:.1f} s", flush=True)
