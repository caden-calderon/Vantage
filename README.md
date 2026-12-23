# Vantage

First-person places in the browser: real ones where something is slightly impossible. No interface, nobody else there.

## Run
```sh
pnpm install
pnpm play    # opens on the NVIDIA GPU
```
Click to look around, WASD or arrows to walk, Shift for a brisker pace, Esc to let go of the mouse.

Use `pnpm play` on a laptop with two graphics chips. An ordinary `nvidia-offload` Chrome window loses the GPU here;
[scripts/play.sh](scripts/play.sh) says why. Address switches: `?px=1.2` (megapixels drawn), `?flakes=`, `?steps=`, `?fog=`, `?msaa=`.

## Check
```sh
pnpm check                                                  # types
pnpm dev &                                                  # the tools below need the page served
scripts/sheet.sh out/r01 reference.png                      # standard views on one sheet
node scripts/shoot.mjs out/r01 1680x945 walk=time@hero      # GPU time a frame while walking
node scripts/shoot.mjs out/r01 1280x720 clip=walk@hero@150  # frames of a moving shot
```

## Stone
Lions, posts and railings are sculpted by code and their light is baked in, bounces included, so the page only draws it.
```sh
LIONS="ball calm" tools/lions/all.sh                        # sculpt, light, export to public/lions; all eight without LIONS
tools/blender-gpu.sh -b --factory-startup -P tools/stone/rail.py -- 1 2048 48   # railing bay, variant 1 of 4, to public/stone
```
After either, run `tools/blender-gpu.sh -b --factory-startup -P tools/mid.py -- 3600 FILE.glb ...` on the new files: it makes the
close and middle versions the page dissolves between.
- Shapes: `tools/lions/lion.py` and `tools/stone/rail.py`, on the distance-field clay in `tools/lions/clay.py`. Light: `tools/lions/bake.py`.
- `tools/blender-gpu.sh` runs one Blender at a time over every copy of the repo, on 4 threads at the lowest priority; others wait their turn.
  `BLENDER_THREADS=8` lifts the threads for one run.
- `tools/blender-gpu.sh` needs the official Blender unpacked in `out/blender-cuda/`; nixpkgs' build cannot use the NVIDIA card.
  Any Blender works through `BLENDER=... tools/lions/all.sh`, several times slower.

## Scenes
- `src/scenes/bridge`: the Seventeen-Arch Bridge on a snowy night, without ends.

Research and measurements: [docs/research](docs/research).
