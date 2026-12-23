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
| Light: closed forms shared by air, flakes, deck: the lamps (`airLight`), a low sky (`lowSky`), shining ice (`iceAir`), a mood's mix of them (`glowAt`) | `light.ts`, also `deckLight`, `otherLight`, `surfaceLight` |
| Fires on blue: which bays, flame and halo, bowls, light on the deck, the way round them | `fires.ts` |
| Haze, far snow, upsample | `haze.ts`, `weather.ts` |
| Flakes, sifted on the GPU | `snow.ts`, `flurry.ts` |
| Deck, prints, loose snow | `deck.ts`, `footprints.ts`, `boots.ts`, `snowfield.ts` |
| Stone: baked light, marble, levels of detail | `solids.ts`, `carvings.ts`, `src/core/stone.ts` |
| Colour and light by place: `moodAt(z)` says which mood, `tint` its colours, `Other` what lights it besides lamps; `C` | `moods.ts` |
| Lightning: when, where, how far, its light, thunder's delay; the channel, its glow in the snow and the hit; the shade it throws | `storm.ts`, `bolt.ts`, `shade.ts` |
| Odd ideas behind switches | `strange.ts` |
| Lights across the lake | `shore.ts` |
| Which carving stands in which bay | `bays.ts` |
| Eyes and video looks, breath, exposure | `lens.ts`, `optics.ts`, `breath.ts` |
| Body | `src/core/gait.ts`, `gaze.ts`, `walker.ts` |
| Sound; how it leans with the mood, thunder, the bell | `src/audio/`: `lean.ts`, `thunder.ts`, `bell.ts` |
| Light the railing throws on the deck, traced | `tools/deck/light.py` to `deckmap.ts` |
| Grain of stone and snow up close | `grit.ts` |
| Sculpting and baking | `tools/lions`, `tools/stone/rail.py`, `tools/mid.py`, `tools/lights.py`, `tools/pack.mjs` |

Baked stone stores two lights apart: red is the lamps, green the glowing air, blue is where snow lies. That is all amber and teal use.

The other hills mix six more, each grey, baked once for all of them (`tools/lights.py` says what each is): a low sky from outside the railing and from the
deck's side, a high overcast, a fire in this bay and in the next ones, and the ice from below. Lions carry them on their corners, railings in a second, smaller picture.
A mood gives colours for the right and the left of the world, and the shader hands them to `out` or `in` by which railing it is, so a light can come from one side only.
Fires are not a mood's colour alone: `fires.ts` writes how strongly each one burns into a small picture every frame, and stone, deck and flakes all read that.

## Weak spots, measured or seen
1. **Nobody has listened** to the breath, thunder (new, by distance), bell, the follower's steps, or the music's key changes. Levels were judged by numbers and spectrograms.
2. **Prints from straight above** in the middle of the deck are still a little flat: the light comes equally from both sides.
3. **Amber panels** are paler than in the clips (50, 35, 14 against 34, 24, 10), and the darkest 1% is at 23 where the clips have 1 to 39.
4. **The carved leaves** round the balusters are soft up close.
5. **Lions turned to face you** (`lions`) keep the light baked for where they first stood, on every hill. Seen so far only as a dark front, which is right by luck.
6. **The turn past a lion on red** scores 94 in `scripts/flashes.sh`, burning ice in the gap beside it going by; the old light gave 124 there. A walk on red gives 41.
7. **Far snow** is drawn with the slant of the first mood's wind, whatever the wind is now.

## Decisions made overnight, open to change
- Colour is a place, not a time: `moodAt(z)`. Moods meet in the hollows, so from each crest the next colour lies below. Rays carry one mean mood, not colours.
- The bare wet strip along the railing is not from the light bake (that dims the snow there by 15% only): the clips show it, so it is swept.
- Flakes get little of the light that has bounced about in the air, or they would sparkle in the shaft, which is clean in the clips.
- Lightning comes by itself every few minutes, never on the amber hill: 15% close (58 to 150 m), 19% middle (170 to 420), the rest far. 2.5 s between strikes. Each measures
  as one general flash (WCAG), restrikes and all, over a quarter of the picture; keep it so. With reduced motion it is one slow dim swell, and never close by itself.
- What shows of a channel is decided by the haze already marched for the picture: the light that is left over the way to it. Its brightness is held down close by, for the eye's sake.
- It never strikes within 58 m of the walker or 36 m of the bridge's middle; past 116 m from it the foot is hidden behind the far shore.

- Every hill is lit from its own places, so where the strips are out (blue, dark, rose) there is no dark shaft; red has a low tent of it, which is the bridge's own shade from the ice.
- Near dark is not lit evenly: its strips are dead but for a stretch now and then (`alive` in `moods.ts`), in the air, on stone and on the deck alike.
- Teal's strips stay pale; only their light that comes by way of other stone is tinted (`faint`).
- Fire bowls narrow the way beside the railing over a step or two (`Fires.room`), so you are led round them and never stopped.

## The teal video (`~/Downloads/snapgram.io_b9tod5a8nn58.mp4`, 1276x718, 20 s)
The same bridge in a cool grade. Mean colours: glow (31, 105, 114), shaft (21, 64, 79), right sky (29, 92, 102), near deck (21, 53, 63).
Lamps and the stone they strike stay pale yellow-green to white (238, 246, 225). The lake is black with reflections; posts are
near-black shapes with one burning edge. Ours at the same spots: (135, 96, 40), (95, 67, 27), (133, 94, 39), (81, 57, 23).

## Speed to defend
T550 at 1680x945, hero, against `before-night` in one run at a fixed clock: 7.6 ms median and 10.1 at the 95th percentile, from 6.6 and 8.1. All of the
extra millisecond is the finer stone. A lightning flash adds about 1 ms while it lasts, a close strike 1.5, the bridge overhead (`above`) about 4 ms while it is on.
Lighting every hill from its own places (2026-12-23, against the main before it, both in each run, card hot at 1.3 to 1.4 GHz and brought to 1650 MHz): medians 8.4 ms on amber
and teal, 8.7 on blue, 8.6 dark, 8.7 red, 8.4 rose, from 7.5 to 7.9; the 95th percentile 11.6 to 12.7, from 10.6 to 11.3. Beside a fire 6.8, from 6.0. It is nearly all stone:
a quarter of a millisecond for the lights every corner now carries, the rest for mixing them, which amber and teal skip. 15 MB more on the card (12 of pictures, 3 of corners), 4.4 MB more to download.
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
- A light is not only stone: a new one needs its share in the air (`glowAt`), on the deck (`otherLight`), in the lake, on the railing's far version, and in `wake` and `above`.
- The air has no direction to spare for a low sky seen against the ground: `lowSky` must fade below the horizon, or flakes blaze in front of the dark deck.
- After new railings or lions: `tools/mid.py`, `tools/lights.py`, `node tools/pack.mjs`, and `uv run tools/deck/light.py` for what they throw on the deck, in that order.
- Everything tied to a place must repeat over 600 m; snow and haze are pure functions of time and place.
- Chrome loses the NVIDIA card in an ordinary window: `pnpm play` for people, `scripts/shoot.mjs` for pictures.
- Python loops with numpy wake every core for nothing; `tools/blender-gpu.sh` caps that, and runs one Blender at a time.
- Neon and other critics judge stills well, but overstate amounts. Measure against the photos and clips.

## References
Caden's clips in `~/Downloads` (`snapgram.io_*.mp4`) are other people's reels: look and measure, never commit a frame.
This repo is public.
