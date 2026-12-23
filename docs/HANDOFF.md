# Where the bridge stands (2026-12-23)

An endless Seventeen-Arch Bridge on a snowy night, walked alone. Tag `before-night` is the last version Caden walked and liked.
README.md says how to run, check, sculpt, bake and listen. Research, measurements and dead ends are in `docs/research/`.

## What Caden has decided
- Realism and craft first. Desktop only, no interface, nobody else there, no visible body when looking down.
- Dark shaft overhead is the signature: it is the handrails' shade, never painted on. Keep it.
- Likes: lions, railing shapes, snow on the railing, snowfall, sound, both looks (V), how smoothly it runs.
- Dislikes: anything popping in, stray flashes, bodycam styling.
- Next: colour moods by area as you walk, starting in amber. Strange ideas are welcome, each behind a switch and off by default.

## Map
| Part | Where |
|---|---|
| Frame: passes in order | `src/scenes/bridge/index.ts` |
| Light: one closed-form lamp model shared by air, flakes, deck | `light.ts` (`airLight`, `deckLight`, `surfaceLight`) |
| Haze, far snow, upsample | `haze.ts`, `weather.ts` |
| Flakes, sifted on the GPU | `snow.ts`, `flurry.ts` |
| Deck, prints, loose snow | `deck.ts`, `footprints.ts`, `boots.ts`, `snowfield.ts` |
| Stone: baked light, marble, levels of detail | `solids.ts`, `carvings.ts`, `src/core/stone.ts` |
| Colour by place: `moodAt(z)` says which mood, `tint` its colours; `C` | `moods.ts` |
| Lightning, its light and thunder's delay; the shade it throws | `storm.ts`, `shade.ts` |
| Odd ideas behind switches | `strange.ts` |
| Lights across the lake | `shore.ts` |
| Which carving stands in which bay | `bays.ts` |
| Eyes and video looks, breath, exposure | `lens.ts`, `optics.ts`, `breath.ts` |
| Body | `src/core/gait.ts`, `gaze.ts`, `walker.ts` |
| Sound | `src/audio/` |
| Sculpting and baking | `tools/lions`, `tools/stone/rail.py`, `tools/mid.py`, `tools/pack.mjs` |

Baked stone stores two lights apart: red is the lamps, green the glowing air, blue is where snow lies.

## Weak spots, measured or seen
1. **Ground light.** The deck gets one even glow: no shade under rails or posts, no spill of light by the openings, prints look
   like dark stickers with no lit edge. `deckLight` is a formula, not a bake.
2. **Blacks are lifted.** Darkest 1% of the hero picture is at level 42 of 255; in the teal video it is 3, and in the amber clips 1 to 14.
   Median is right (72 against 70), brightest is a little low (99.9% at 214 against 245). This flattens everything.
3. **Breath.** Every exhale makes two clouds (`breath.ts`: one at 12%, one at 50% of it): the double puff Caden sees. The rate is
   14 a minute at rest, about 17 walking, 33 spent (`gait.ts`), and each cloud stays up to 5 s, so there is nearly always one in view.
   The breathing sound is at the edge of hearing; he has not noticed it.
4. **Railing up close.** 10,000 triangles a bay and 1.2 mm of light a texel. Outlines show facets at half a metre, the snow
   looks like cloth or wax, the stone has no gloss, frost or fine roughness. The side facing the lake hardly matters.
5. **Colour.** `lamp` is one colour for lamps and air both. In the teal video they differ.
6. **Repeats.** Four railing bays and eight lions.
7. **Not walked by anyone:** the jump back every 600 m has only been compared in stills.

## The teal video (`~/Downloads/snapgram.io_b9tod5a8nn58.mp4`, 1276x718, 20 s)
The same bridge in a cool grade. Mean colours: glow (31, 105, 114), shaft (21, 64, 79), right sky (29, 92, 102), near deck (21, 53, 63).
Lamps and the stone they strike stay pale yellow-green to white (238, 246, 225). The lake is black with reflections; posts are
near-black shapes with one burning edge. Ours at the same spots: (135, 96, 40), (95, 67, 27), (133, 94, 39), (81, 57, 23).

## Speed to defend
T550 at 1680x945: hero 6.7 ms median, 8.3 at the 95th percentile; rail 5.4. `docs/research/performance.md` has the passes and what was tried.
`scripts/bench.mjs` compares two builds; heat changes the clock, so only trust numbers from the same run.

## Traps already paid for
- Values stored on vertices or in texture atlases overshoot at multisampled edges, and one wild pixel blooms into a flash. Use
  centroid interpolation and clamp. Check a moving shot with `scripts/flashes.sh`.
- Two levels of detail dissolving must overlap by a hair, or the lamp shows through the holes.
- Cycles lets light through walls when a big plain block is smooth-shaded. `slab` in `bake.py` is flat for that reason.
- Pinholes in a sculpt eat a light mesh's triangles: blur the field before meshing.
- After sculpting or baking stone: `tools/mid.py`, then `node tools/pack.mjs NAME`. The page loads only `public/carved`.
- Everything tied to a place must repeat over 600 m; snow and haze are pure functions of time and place.
- Chrome loses the NVIDIA card in an ordinary window: `pnpm play` for people, `scripts/shoot.mjs` for pictures.
- Python loops with numpy wake every core for nothing; `tools/blender-gpu.sh` caps that, and runs one Blender at a time.
- Neon and other critics judge stills well, but overstate amounts. Measure against the photos and clips.

## References
Caden's clips in `~/Downloads` (`snapgram.io_*.mp4`) are other people's reels: look and measure, never commit a frame.
This repo is public.
