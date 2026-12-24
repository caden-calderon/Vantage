# The Christmas neighborhood: brief (2026-12-24)

The second place in Vantage: first person, in the browser (three.js WebGPU), a real place where something is slightly impossible. The first is `../bridge`.
Caden (the owner) is asleep; the parent agent decides and reviews.

## What it is
Christmas Eve, very late, in an ordinary American suburb as someone who was eight in the 90s or 2000s remembers it. Every light is on, televisions glow,
snow falls, nobody is anywhere. 80% cozy, 20% "wait, where is everyone?". Never horror.

## What Caden has decided
- **The lights are the point:** old incandescent C7 and C9 bulbs and warm mini-lights, "before they ruined the colors with leds". Rich red, amber and green, deep dim
  blue, warm white; hot filaments, soft pools of colour on snow, snow glowing from inside where it covers a bulb. No LEDs, projectors or anything modern.
- 90s and 2000s homes blurred together: split-levels, ranches, two-storey colonials, vinyl and brick, attached garages. Nothing recent.
- Snow falling, snowmen, snow angels, plastic light-up figures, street lights, cars under snow, some windows you can see into (tree, presents, TV).
- **A closed oval road with houses on the outside only.** The whole middle is a park: one great lit tree, perhaps a frozen pond, and something creative.
- **Dense woods behind the houses are the loop:** walk in, see lights far ahead through the trees, and walk back out into the same neighborhood.
- Night is deep blue, so the bulbs are the main light; a few orange sodium street lamps stand in it as islands.
- Free walking everywhere, right up to the windows. No interface, no people, no visible body.
- Two ways of seeing on V: your own eyes, or a 90s/2000s camcorder.
- Odd things, each behind a switch: a power cut (the street dies, then warms back up house by house), and Santa far overhead, never clear.
  A house that keeps coming back changed is for later; do not build it.
- Desktop only. Target: his laptop's NVIDIA T550 (4 GB) at 1680x945, about 8 ms a frame median and 11 at the 95th percentile. Quality first, but it must stay smooth.

Concept pictures, liked: `out/concepts/*.png` (2 is the night to aim for, 3 the clutter, 4 the rooms, 5 the power cut, 8 the bulbs; 7's inner houses are gone).

## Rules for every agent
- The machine is shared. Start everything heavier than a grep through `~/.cache/vantage-agents/cpu CMD` (pins to shared cores), and headless Chrome through
  `~/.cache/vantage-agents/gpu CMD`. Blender: `cpu tools/blender-gpu.sh`, one at a time. Never open a window on the desktop or play sound aloud.
- The repo is public. Only CC0 or public domain assets, each credited with its URL. No brands, no characters under copyright, no songs still in copyright
  (tune AND recording must be free). Never send names or personal details to outside services. Spend no money. Install nothing system-wide.
- Any agent may use Codex's built-in image generation for reference: `codex exec -m gpt-6.2-sol --effort high --sandbox read-only --skip-git-repo-check`, asking for its
  image_gen tool; pictures land in `~/.codex/generated_images/THREAD/`. Reference only, never shipped. Keep it to a few pictures a task.
- Stay inside the files your task names. Do not commit unless told to. No AI attribution anywhere.
- Say what you measured, what you saw, and what you guessed. Never call something done that you have not looked at.
- `tools/blender.sh` builds shapes (no lock, several at once); `tools/blender-gpu.sh` renders and bakes (one at a time over all agents, so keep previews small and few: 960x540, 48 samples).
- `out/concepts/round2/` holds more liked pictures: a1, a2, b1, b2 are houses to model from, c1 the park, c2 the woods, d1 the camcorder, d2 rooms.
- Facts and sizes: `docs/research/real-place.md`. Free textures, models, sounds: `docs/research/assets.md`, files in `out/assets/`. The bridge's hard-won traps: `../bridge/docs/HANDOFF.md`.
- You all share one checkout. Write only in the folders your task names, never `git add`, commit, switch or stash. If something in `tools/kit/` stands in your way, say so in your report, or work round it in your own files.
- Python: type hints, pathlib, ruff clean (`uvx ruff check FILES`), dense and commented in the style of the files already there.
