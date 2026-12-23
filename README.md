# Vantage

First-person places in the browser: real ones where something is slightly impossible. No interface, nobody else there.

## Run
```sh
pnpm install
pnpm play    # opens on the NVIDIA GPU
```
Click to look around, WASD or arrows to walk, Shift for a brisker pace, M for music, Esc to let go of the mouse. Best with headphones.
V changes between two ways of seeing: your own eyes, or a phone's video. `?look=video` starts with the second.

The light changes as you walk, and not only its colour: every hill is lit from somewhere else. Lamp strips on amber and teal; small fires in iron bowls in a blue night; near dark, with a cold light far off to the left; red, from
under the ice; and a dawn that has not come, low on the right. They melt into each other in the hollows between. C sends the next one running down the bridge. Lightning comes now and then, though never on the amber hill: mostly a glow in the clouds kilometres off, sometimes a channel dimly made out through the
snow, seldom a strike on the ice close by, and the thunder of each as late and as dull as it is far. L sets one off somewhere in view, a close one within five
presses; `?storm=0` keeps it from coming by itself, `?strike=120` puts every one 120 m away (58 at the least).

Odd things, all off until asked for, on the number keys or as `?strange=hush,above`:

| Key | Name | What it does |
|---|---|---|
| 1 | `hush` | Stand still, and the snow stops in the air until you walk |
| 2 | `company` | Someone walks behind you. Look round: only their prints |
| 3 | `colossus` | Something sits out on the lake. Only lightning shows it (press L) |
| 4 | `wake` | The lamps burn only where you are |
| 5 | `above` | Another bridge comes down out of the dark, upside down |
| 6 | `bell` | A bell across the lake, once, as each new hill begins |
| 7 | `lions` | The lions turn to you, but never while you look |

Use `pnpm play` on a laptop with two graphics chips. An ordinary `nvidia-offload` Chrome window loses the GPU here;
[scripts/play.sh](scripts/play.sh) says why. Address switches: `?px=1.2` (megapixels drawn), `?flakes=`, `?steps=`, `?fog=`, `?msaa=`.

## Check
```sh
pnpm check                                                  # types
pnpm dev &                                                  # the tools below need the page served
scripts/sheet.sh out/r01 reference.png                      # standard views on one sheet
node scripts/shoot.mjs out/r01 1680x945 walk=time@hero      # GPU time a frame while walking
node scripts/shoot.mjs out/r01 1280x720 clip=walk@hero@150  # frames of a moving shot: walk, run, start, stop, halt, turn, look, trip
scripts/flashes.sh out/r01/clip                              # looks for one-frame flashes in such a shot
node scripts/smoke.mjs                                       # the page as a visitor gets it: every key pressed while walking, errors and late frames
node scripts/listen.mjs                                     # the sound, as WAVs and spectrograms in out/audio; needs no server
node scripts/motion.mjs out/eyes.json eyes                  # head, gaze and roll over time as numbers, no drawing
python scripts/plot-motion.py out/eyes.json out/eyes.png    # plots them and checks comfort
```
Page switches such as `look=video` reach the tools through `QUERY=`; so does `mood=2`, and `hero~2` is the opening view two moods on. `STRIKE=5,0,80` starts every clip with lightning (which one,
which way in radians, how many metres off); as a fourth part of a job it goes for that clip alone: `near=stand@hero@45@5,0,80`.

To compare two builds in one browser, in turns (cost of every pass, or pictures and how far apart they are):
```sh
pnpm vite build --outDir out/a                              # before a change, and out/b after it
node scripts/bench.mjs time out/r01 out/a out/b hero rail
node scripts/bench.mjs look out/r01 out/a out/b             # A, B and their difference, eight times brighter
```

## Stone
Lions, posts and railings are sculpted by code and their light is baked in, bounces included, so the page only draws it.
```sh
LIONS="ball calm" tools/lions/all.sh                        # sculpt, light, export to baked/lions; all eight without LIONS
tools/blender-gpu.sh -b --factory-startup -P tools/stone/rail.py -- 1 2048 48   # railing bay, variant 1 of 6, to baked/stone
```
After either, run `tools/blender-gpu.sh -b --factory-startup -P tools/mid.py -- 6000 FILE.glb ...` on the new files (4500 for lions): it makes the
close and middle versions the page dissolves between. Then `node tools/pack.mjs [NAME ...]` cuts the railings' distant version from the middle one and packs
them all for the page, which loads only `public/carved` (19 MB; the sculpted originals are 100).
Then `tools/blender-gpu.sh -b --factory-startup -P tools/lights.py -- NAME ...` bakes the other hills' six lights onto the shapes those files hold (1.5 minutes for a lion, 2 to 4 for a railing), without changing
anything in them; it needs the sculpts `all.sh` keeps in `out/cache`, and says how well they match. Pack again after it.
Last, `uv run tools/deck/light.py` works out what the stone and the air throw on the deck's snow (20 s, no Blender) and writes `src/scenes/bridge/deckmap.ts`.
- Shapes: `tools/lions/lion.py` and `tools/stone/rail.py`, on the distance-field clay in `tools/lions/clay.py`. Light: `tools/lions/bake.py` for the lamps, `tools/lights.py` for everything else.
- `tools/blender-gpu.sh` runs one Blender at a time over every copy of the repo, on 4 threads at the lowest priority; others wait their turn.
  `BLENDER_THREADS=8` lifts the threads for one run.
- `tools/blender-gpu.sh` needs the official Blender unpacked in `out/blender-cuda/`; nixpkgs' build cannot use the NVIDIA card.
  Any Blender works through `BLENDER=... tools/lions/all.sh`, several times slower.

## Sound
```sh
uv run tools/audio/cut.py                                   # fetch the recordings and cut them into public/audio
```
Real snow steps, air, cloth and breath; the lamps' hum and the music are made as they play. Where each recording comes from: [public/audio/CREDITS.md](public/audio/CREDITS.md).
It all lives in `src/audio`, on one graph that the page and `scripts/listen.mjs` both play.

## Scenes
- `src/scenes/bridge`: the Seventeen-Arch Bridge on a snowy night, without ends.

Where it stands, weak spots and traps: [docs/HANDOFF.md](docs/HANDOFF.md). Research and measurements: [docs/research](docs/research).
