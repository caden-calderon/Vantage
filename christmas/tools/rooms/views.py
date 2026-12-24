"""Looks at several assets in one Blender, which saves starting it each time. usage: blender-gpu.sh ... -P tools/rooms/views.py -- "NAME VIEW --flag ..." "NAME ..." """

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
import night

jobs = sys.argv[sys.argv.index("--") + 1 :]
for job in jobs:
    t = time.time()
    sys.argv = ["blender", "--", *job.split()]
    night.main()
    print(f"wrote in {time.time() - t:.1f} s", flush=True)
