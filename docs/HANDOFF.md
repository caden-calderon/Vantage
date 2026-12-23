# Where the bridge stands (2026-12-23, after the night run)

An endless Seventeen-Arch Bridge on a snowy night, walked alone. Every hill has its own light. Branch `night` holds the overnight work, for Caden to
review and merge; tag `before-night` is what he last walked and liked.
README.md says how to run, check, sculpt, bake and listen, and lists the keys. Research, measurements and dead ends are in `docs/research/`.

## What Caden has decided
- Realism and craft first. Desktop only, no interface, nobody else there, no visible body when looking down.
- Dark shaft overhead is the signature: it is the handrails' shade, never painted on. Keep it.
- Likes: lions, railing shapes, snow on the railing, snowfall, sound, both looks (V), how smoothly it runs.
- Dislikes: anything popping in, stray flashes, bodycam styling.
- Colour moods by area as you walk, starting in amber. Strange ideas are welcome, each behind a switch and off by default.
- Reviewed and liked on 2026-12-23: the night run, solid far railings, lightning that strikes (15% of those that come by themselves are close), quieter steps. Approved: a light of its own for every hill, fires in bowls on blue, and no dark shaft on blue, dark and rose, where the lamps are out.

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
| Lightning: when, where, how far, its light, thunder's delay; the channel, its glow in the snow and the hit; the shade it throws | `storm.ts`, `bolt.ts`, `shade.ts` |
| Odd ideas behind switches | `strange.ts` |
| Lights across the lake | `shore.ts` |
| Which carving stands in which bay | `bays.ts` |
| Eyes and video looks, breath, exposure | `lens.ts`, `optics.ts`, `breath.ts` |
| Body | `src/core/gait.ts`, `gaze.ts`, `walker.ts` |
| Sound; how it leans with the mood, thunder, the bell | `src/audio/`: `lean.ts`, `thunder.ts`, `bell.ts` |
| Light the railing throws on the deck, traced | `tools/deck/light.py` to `deckmap.ts` |
| Grain of stone and snow up close | `grit.ts` |
| Sculpting and baking | `tools/lions`, `tools/stone/rail.py`, `tools/mid.py`, `tools/pack.mjs` |

Baked stone stores two lights apart: red is the lamps, green the glowing air, blue is where snow lies.

## Weak spots, measured or seen
1. **Nobody has listened** to the breath, thunder (new, by distance), bell, the follower's steps, or the music's key changes. Levels were judged by numbers and spectrograms.
2. **Prints from straight above** in the middle of the deck are still a little flat: the light comes equally from both sides.
3. **Amber panels** are paler than in the clips (50, 35, 14 against 34, 24, 10), and the darkest 1% is at 23 where the clips have 1 to 39.
4. **The carved leaves** round the balusters are soft up close.
5. **Lions turned to face you** (`lions`) keep the light baked for where they first stood. Seen so far only as a dark front, which is right by luck.
6. **Far snow** is drawn with the slant of the first mood's wind, whatever the wind is now.

## Decisions made overnight, open to change
- Colour is a place, not a time: `moodAt(z)`. Moods meet in the hollows, so from each crest the next colour lies below. Rays carry one mean mood, not colours.
- The bare wet strip along the railing is not from the light bake (that dims the snow there by 15% only): the clips show it, so it is swept.
- Flakes get little of the light that has bounced about in the air, or they would sparkle in the shaft, which is clean in the clips.
- Lightning comes by itself every few minutes, never on the amber hill: 15% close (58 to 150 m), 19% middle (170 to 420), the rest far. 2.5 s between strikes. Each measures
  as one general flash (WCAG), restrikes and all, over a quarter of the picture; keep it so. With reduced motion it is one slow dim swell, and never close by itself.
- What shows of a channel is decided by the haze already marched for the picture: the light that is left over the way to it. Its brightness is held down close by, for the eye's sake.
- It never strikes within 58 m of the walker or 36 m of the bridge's middle; past 116 m from it the foot is hidden behind the far shore.

## The teal video (`~/Downloads/snapgram.io_b9tod5a8nn58.mp4`, 1276x718, 20 s)
The same bridge in a cool grade. Mean colours: glow (31, 105, 114), shaft (21, 64, 79), right sky (29, 92, 102), near deck (21, 53, 63).
Lamps and the stone they strike stay pale yellow-green to white (238, 246, 225). The lake is black with reflections; posts are
near-black shapes with one burning edge. Ours at the same spots: (135, 96, 40), (95, 67, 27), (133, 94, 39), (81, 57, 23).

## Speed to defend
T550 at 1680x945, hero, against `before-night` in one run at a fixed clock: 7.6 ms median and 10.1 at the 95th percentile, from 6.6 and 8.1. All of the
extra millisecond is the finer stone. A lightning flash adds about 1 ms while it lasts, a close strike 1.5, the bridge overhead (`above`) about 4 ms while it is on.
`docs/research/performance.md` has the passes and what was tried. `scripts/bench.mjs` compares two builds; heat changes the clock, so only trust numbers from the same run.

## Traps already paid for
- Values stored on vertices or in texture atlases overshoot at multisampled edges, and one wild pixel blooms into a flash. Use
  centroid interpolation and clamp. Check a moving shot with `scripts/flashes.sh`.
- Two levels of detail dissolving must overlap by a hair, or the lamp shows through the holes.
- Cycles lets light through walls when a big plain block is smooth-shaded. `slab` in `bake.py` is flat for that reason.
- Stone thinned by shape alone (Blender's Decimate) smears snow and lamplight over whole panels, and from afar that reads as holes. `tools/pack.mjs` thins
  railings by shape, light and snow together, and hides a dark sheet inside the middle and far ones: a pinhole with a lamp behind it sparkles.
- Pinholes in a sculpt eat a light mesh's triangles: blur the field before meshing.
- After sculpting or baking stone: `tools/mid.py`, then `node tools/pack.mjs NAME`. The page loads only `public/carved`.
- WGSL `pow` of a negative number is undefined, and three's additive blending multiplies by alpha: light with alpha 0 adds nothing.
- `scripts/shoot.mjs` never runs `main.ts`, and unlit switches hide broken shaders: run `scripts/smoke.mjs` before you call anything done.
- New files in `public/` need the dev server started again.
- After new railings or lions: `uv run tools/deck/light.py`, for what they throw on the deck.
- Everything tied to a place must repeat over 600 m; snow and haze are pure functions of time and place.
- Chrome loses the NVIDIA card in an ordinary window: `pnpm play` for people, `scripts/shoot.mjs` for pictures.
- Python loops with numpy wake every core for nothing; `tools/blender-gpu.sh` caps that, and runs one Blender at a time.
- Neon and other critics judge stills well, but overstate amounts. Measure against the photos and clips.

## References
Caden's clips in `~/Downloads` (`snapgram.io_*.mp4`) are other people's reels: look and measure, never commit a frame.
This repo is public.
