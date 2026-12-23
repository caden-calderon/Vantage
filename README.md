# Vantage

First-person places in the browser: real ones where something is slightly impossible. No interface, nobody else there.

## Run
```sh
pnpm install
pnpm play    # opens on the NVIDIA GPU
```
Click to look around, WASD or arrows to walk, Shift for a brisker pace, Esc to let go of the mouse.
V changes between two ways of seeing: your own eyes, or a phone's video. `?look=video` starts with the second.

Use `pnpm play` on a laptop with two graphics chips. An ordinary `nvidia-offload` Chrome window loses the GPU here;
[scripts/play.sh](scripts/play.sh) says why. Address switches: `?px=1.2` (megapixels drawn), `?flakes=`, `?steps=`, `?fog=`, `?msaa=`.

## Check
```sh
pnpm check                                                  # types
pnpm dev &                                                  # the tools below need the page served
scripts/sheet.sh out/r01 reference.png                      # standard views on one sheet
node scripts/shoot.mjs out/r01 1680x945 walk=time@hero      # GPU time a frame while walking
node scripts/shoot.mjs out/r01 1280x720 clip=walk@hero@150  # frames of a moving shot: walk, run, start, stop, halt, turn, look, trip
node scripts/motion.mjs out/eyes.json eyes                  # head, gaze and roll over time as numbers, no drawing
python scripts/plot-motion.py out/eyes.json out/eyes.png    # plots them and checks comfort
```
Page switches such as `look=video` reach the tools through `QUERY=`.

## Stone
Lions, posts and railings are sculpted by code and their light is baked in, bounces included, so the page only draws it.
```sh
LIONS="ball calm" tools/lions/all.sh                        # sculpt, light, export to public/lions; all eight without LIONS
tools/blender-gpu.sh -b --factory-startup -P tools/stone/rail.py -- 1 2048 48   # railing bay, variant 1 of 4, to public/stone
```
- Shapes: `tools/lions/lion.py` and `tools/stone/rail.py`, on the distance-field clay in `tools/lions/clay.py`. Light: `tools/lions/bake.py`.
- `tools/blender-gpu.sh` needs the official Blender unpacked in `out/blender-cuda/`; nixpkgs' build cannot use the NVIDIA card.
  Any Blender works through `BLENDER=... tools/lions/all.sh`, several times slower.

## Scenes
- `src/scenes/bridge`: the Seventeen-Arch Bridge on a snowy night, without ends.

Research and measurements: [docs/research](docs/research).
