# Light: how it is worked out, and what was measured (2026-12-24)

All on the T550 with warp 1.20 (CUDA), which runs on this NixOS once `libcuda.so.1` is loaded by hand (`tools/light/rays.py` does it). No Blender is needed but for the reference.

| Tool | Makes | Alone on the card | Memory |
|---|---|---|---|
| `air.py` | ground, shares, directions, cover, air | 90 s (4400 lights, 1.2 M triangles) | 420 MB |
| `house.py NAME ...` | four pictures of each house | 40 to 50 s each, all in one process | 350 MB |
| `things.py` | corners of everything in `things` | 70 s (81 things, 640,000 corners; a Blender shared the card) | 800 MB |
| `look.py VIEW --cycles` | the page's sum beside Cycles, with numbers | 10 s, Cycles 1 to 2 min | |

The first use after a change to a kernel adds 10 to 20 s of compiling. While Blender shares the card everything takes 2 to 4 times as long; at 87 degrees it runs at 1065 MHz.

A whole run (`AIR=1 tools/bake.sh`: export, air, 13 houses, things, pack) adds up to about 13 minutes before the pack. That is a sum of its parts, not yet one measured run.

What made it fast (a house took 105 s before, things more than 120):
- Texels and corners go to the card sorted by place and by the way they face (`together` in rays.py), not in the order of the picture: a third less time for the same rays (part of it may be the card's clock, which was not held).
- Only what a walker can see gets every ray: each triangle is tried from 400 of 6000 places outside, at eye height, right by the walls included. 75 to 85% is in sight; of the rest one texel in 16 is lit.
- Bounces: three rough rounds at a quarter of the size, then one careful round for what is in sight.
- One process for all houses; the next house's triangles are gathered and the last one's pictures written beside the card's work, which is busy 85% of the time.

## Units
A table lamp of 60 W gives out 1. Ground, corners and houses hold light on a square metre (cos / 4 pi d d), the air light through a point from all round (1 / 4 pi d d).
What night.py shows of a white surface is that times 26 / pi. Its sky on open ground is (0.00044, 0.00081, 0.0021) of our units, and `sky` 1 stands for that.
Sodium and television are the brightest channel of the lamp's light: the page multiplies by a colour whose largest part is 1.

## How
- Lights sit in a tree, a branch for each circuit. A branch that looks narrower than a tenth of its distance stands for all its bulbs, and the shadow ray goes to one drawn by strength.
- Lights below 2% of what a spot could get share rays: they are taken in turn as they add up, which leaves far less noise than drawing lots. Strong ones get up to 12 rays a sample, spread over the lamp.
- The tile repeats exactly: a ray that leaves on one side goes on at the other.
- Bounced light outdoors: 49 to 64 rays from each spot; where one meets the ground it reads the ground's light, elsewhere half of what passes through the air there.
- Houses: straight light at the texels of 2048, bounces on half of it in four rounds, each reading the last round's picture of the house itself, evened out among texels that lie close
  in space, not in the picture, so there are no seams. What later rounds would add is guessed from how fast they shrink.
- Buried bulbs: light leaves snow at a point r from the bulb and z under the surface as z / (2 pi r^3) (1 + r / 9 cm) exp(-r / 9 cm), the known form for light spread by snow. Half of a buried bulb's light still gets out.

## Against Cycles
The same scene, same lights, matt materials, 64 samples and denoised; patches of 12 pixels.
- Whole view of `show` from the street: houses 1.02, ground 1.10, things 1.02 of Cycles; median colour error 0.03 (houses, ground) and 0.08 (things).
- Bounces alone, lit rooms of a test house, median of the bright texels: 1.00, 1.00, 1.01 (rgb). Bounced sky is a third lower and television a fifth higher than in that bake. It left out most
  of the woods, which explains the sky at least in part; the television is unexplained.
- Things vary most from patch to patch (a tenth of them are below half): their light sits on corners, and a shadow's edge inside a triangle is lost.

## Traps
- Rays to far lights skim the ground. On the plan's own 1.8 million ground triangles they took ten times as long as on 115,000 of one metre. That coarse ground must lie below the fine one
  everywhere, or the feet of snow banks turn black.
- A tree of boxes with 2 triangles a leaf, built on the processor (`sah`), is twice as fast as cuBQL's here.
- About 5% of the houses' triangles face into their own wall (cornices, sills). They are lit on the side with room in front of it, judged for each triangle: judged by corners, a hidden strip
  behind a door frame turned the wall beside it black.
- Smoothing that weighs bright neighbours down against stray rays makes everything darker, by 6% over four rounds. A cap on what one ray may bring (2 units) does the job without that.
- A lamp's half shadow with two rays a texel shows as dark specks, not as noise.
- A bulb's shadow ray must stop just before the glass on the near shape (2 mm), or light leaks through railings; on the far shape 4 cm, since the bulbs hang where the near one is.
- A corner next to a bulb would make a whole wire glow: on things a light counts as no nearer than a third of the triangles' edges.
- Assets change while the light is worked out: `hash` in NAME.json and things.json says for which shape it was.
- warp: `int(0)` in a loop is a variable but ruff rewrites it to `0`, a constant: write `wp.int32(0)`.
- Cycles bakes a house's bounces in 100 to 150 s, but waits in line for the one Blender allowed on the card; ours needs 15 s. `house.py --cycles` still does it and compares.

## Still wrong
- On walls shaded from their main lamp a few red and green flecks are left: faint lights get too few rays there.
- Televisions light the ground steadily; only inside the house do they have a channel of their own.
- Ground is 10% brighter than Cycles: light bounced off walls is only estimated from the air in front of them.
- From near to far a house's light changes by 6 to 20% where measured (`look.py --far`), most on bushes, whose far shape is one lump.
