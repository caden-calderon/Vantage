#!/usr/bin/env bash
# Puts the page as it is now behind the link that is already out. usage: scripts/share.sh VERSION [--dry]     e.g. v5; --dry builds and tries it, and stops before the link changes
# Every version lies under an address of its own, so that no browser mixes an old version's files with new code. What was shared before is kept in out/share-old.
set -euo pipefail
cd "$(dirname "$0")/.."
v=${1:?say which version, e.g. v5}; dry=${2:-}; port=5293; next=out/share-next
[[ $v =~ ^[a-z0-9.]+$ ]] || { echo "Letters, digits and dots only" >&2; exit 2; }
if [ -d "out/share/$v" ] && [ -z "$dry" ]; then echo "$v is what is shared now: a new version needs a new name, or browsers keep the old files" >&2; exit 2; fi
rm -rf "$next"
npx tsc --noEmit
npx vite build --base="/$v/" --outDir "$next/$v" --emptyOutDir 2>&1 | tail -1
python3 - "$next" "$v" <<'P'
import sys
from pathlib import Path
root, v = Path(sys.argv[1]), sys.argv[2]
page = (root / v / "index.html").read_text()
assert "<body>" in page and f"/{v}/assets/" in page
wait = """<div id="wait" style="position:fixed;inset:0;display:grid;place-content:center;text-align:center;color:#b99a5c;font:16px/1.8 system-ui">Loading, about a minute. Headphones on.<br>Click to look around, WASD to walk, wheel to zoom, V for your own eyes.</div>
<script>new MutationObserver((_, o) => { if (document.querySelector('canvas') || document.getElementById('fail').style.display === 'grid') { document.getElementById('wait').remove(); o.disconnect(); } }).observe(document.body, { childList: true, subtree: true, attributes: true });</script>"""
page = page.replace('<meta charset="utf-8" />', '<meta charset="utf-8" /><link rel="icon" href="data:," />', 1).replace("<body>", "<body>" + wait, 1)
(root / "index.html").write_text(page)
(root / v / "index.html").unlink()
P
if grep -rIlE "/home/|$USER" "$next"; then echo "Something private is in the files above" >&2; exit 1; fi
sed "s/5291/$port/; s#/ \"share\"#/ \"share-next\"#" out/serve_share.py > out/.serve_next.py
python3 -I out/.serve_next.py & serve=$!
trap 'kill $serve 2>/dev/null; rm -f out/.serve_next.py' EXIT
sleep 0.5
VANTAGE_URL="http://127.0.0.1:$port/" ~/.cache/vantage-agents/gpu timeout 100 node scripts/smoke.mjs '' 8 KeyV,KeyV,Digit1
echo "$v: $(du -sh "$next" | cut -f1), $(find "$next" -type f | wc -l) files, runs"
[ -z "$dry" ] || { echo "Dry: the link still has what it had; this one lies in $next"; exit 0; }
# The one before goes, the present one becomes the one before.
rm -rf out/share-old; mv out/share out/share-old; mv "$next" out/share
systemctl --user is-active vantage-share-files vantage-share-tunnel || { echo "The link's services are down: README, Sharing" >&2; exit 1; }
link=$(journalctl --user -u vantage-share-tunnel -o cat | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -1)
curl -s -m 20 "$link/" | grep -q "/$v/assets/" && echo "Live: $link"
(cd out/share && find . -type f -printf '%P\n') | xargs -P 6 -I{} curl -s -m 60 -o /dev/null -w "%{http_code}\n" "$link/{}" | sort | uniq -c
