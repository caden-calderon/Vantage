#!/usr/bin/env bash
# Several views at once: splits them over up to three Blenders of two threads each. usage: tools/candles/calook.sh VIEW ... [-- OPTIONS of colook.py]     then one sheet: out/v5/candles/look/sheet.png ($CANDLES_OUT/look/ if that is set)
cd "$(dirname "$0")/../.."
views=() opts=()
while (($#)); do if [ "$1" = -- ]; then shift; opts=("$@"); break; fi; views+=("$1"); shift; done
n=${#views[@]}; jobs=$((n < 3 ? n : 3)); blender=tools/blender.sh
if [[ " ${opts[*]} " == *" --gpu "* ]]; then jobs=1; blender=tools/blender-gpu.sh; fi  # one card, one lock
for ((j = 0; j < jobs; j++)); do
  mine=(); for ((i = j; i < n; i += jobs)); do mine+=("${views[i]}"); done
  BLENDER_THREADS=$((8 / jobs)) ~/.cache/vantage-agents/cpu "$blender" -b --factory-startup -P tools/candles/calook.py -- "${mine[@]}" "${opts[@]}" 2>&1 | grep -E "wrote|Error|error|line " &
done
wait
uv run -q --with pillow python - "${views[@]}" <<'PY'
import os
import sys
from pathlib import Path
from PIL import Image
at = Path(os.environ.get('CANDLES_OUT', 'out/v5/candles')) / 'look'
pics = [Image.open(q).convert("RGB") for v in sys.argv[1:] for q in [at / f"{v}.png" if ">" not in v else at / ("v" + "".join(c if c.isalnum() else "_" for c in v)[:24] + ".png")] if q.exists()]
w, h = pics[0].size
across = 1 if len(pics) == 1 else 2 if len(pics) < 5 else 3
sheet = Image.new("RGB", (w * across, h * -(-len(pics) // across)))
for i, q in enumerate(pics):
    sheet.paste(q.resize((w, h)), (i % across * w, i // across * h))
sheet.save(at / "sheet.png")
PY
