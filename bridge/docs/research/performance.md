# Performance (2026-12-23)

NVIDIA T550 laptop, 1680x945, walking ahead. Before is `ed191fd` (main); both builds were timed in turns in one Chrome, eight
rounds, each going first in half of them. The laptop throttled between 1000 and 1800 MHz while other work ran, so times are scaled
to 1650 MHz. Memory does not slow with the clock, so numbers from different runs can differ by half a millisecond: only compare within a run.

## Before and after
| GPU ms, median (p95) | hero | rail | lion | deck |
|---|---|---|---|---|
| Before | 11.8 (12.7) | 11.1 (12.2) | 8.6 (10.2) | 7.7 (9.1) |
| After | 6.7 (8.3) | 5.4 (6.4) | 4.6 (5.8) | 3.8 (4.7) |
| As it ran, throttled: before, after | 16.1, 6.9 | 14.0, 6.0 | 9.8, 5.8 | 8.4, 5.1 |
| Before, video look | 12.1 (12.7) | 11.0 (12.7) | | |
| After, video look | 6.9 (8.5) | 5.7 (6.8) | | |
| At `c342d1e`, less to draw: no middle level, marble or lens | 8.5 (9.3) | 8.1 (9.1) | | |

The goal was 6 ms with no spikes. Hero is 0.7 ms over it; the longest hero frame was 9.3 ms.

| Pass at hero, ms | Before | After |
|---|---|---|
| Stone, deck, ice (4 samples) | 7.2 | 3.0 |
| Air: march | 0.8 | 0.66 |
| Air and far snow over the solids | 1.5 | 2.1 with the flakes |
| Flakes | 1.6 | 0.17 to sift them |
| Glow | 0.36 | 0.35 |
| Lens | 0.22 | 0.24 |

| | Before | After |
|---|---|---|
| Page's own work a frame, median | 1.5 to 1.9 ms | 0.8 to 1.7 ms |
| Submits, uploads, garbage a frame | 19, 564 KB, 127 KB | 8, 2 KB, 100 KB |
| Textures and buffers on the GPU | 440 MB | 243 MB |
| Download | 64.9 MB | 12.7 MB |
| First frame begins, files from this machine | 0.8 to 1.4 s | 0.8 to 1.0 s: no clear gain |
| Late frames in 14 s of walking and turning at 60 a second | 0 | 0 |

## What did it
- **Bays out of the picture were drawn**, and every instance matrix was uploaded each frame: three re-sends an attribute marked
  `DynamicDrawUsage` every frame, changed or not. Now only bays in sight, nearest first.
- **Light textures cost bandwidth, not arithmetic.** Eightfold anisotropy on 12 textures of 21 MB took 0.7 ms. As BC7 they are 5.3 MB.
  One colour line a block (mode 6) left bright specks at texture seams; adding the split mode (1) brought them down to the uncompressed count.
- **`discard` costs even where nothing is discarded**: 0.45 ms. Only stone that is dissolving uses it.
- **Triangles in Blender's order** made the GPU work out 2.7 corners for each; reordered, 1.2.
- **Back faces.** Left-side stone is mirrored by its instance matrix, which the GPU cannot see. A mesh of its own for each side lets it cull.
- **Flakes** are sifted once each in a compute pass, and drawn indirectly. 81,000 of 520,000 are in sight; there is room for 156,000.
- **The GPU waited for the page.** With the sifting sent first it finished at once and stood idle until the stone arrived: 1 to 1.6 ms.
  Now it is sent once the stone is on its way. If the passes add up to less than the frame, look for this.

## Visible differences
- The left railing's snow is as bright as the right's, and the dark seam along its foot is gone. Its normals were reversed (above).
- Otherwise 48 to 72 dB against main with that one fix, 55 to 88 dB over 8 by 8 pixels. What is left is texture compression, a little
  different dither in the air, and lions beyond 58 m with 200 triangles.
- 150 frames of walking, 120 of side-stepping, 168 of turning: no more change from frame to frame than main, and no new flashes.

## Tried and dropped
- Noise without sines on the ice: no gain once the marble read its noise from a texture, and it moved the snow about on the lake.
- Light on far snow worked out at 4 or 8 fixed distances: 0.2 to 0.4 ms, but false bright patches where a distance meets a lamp.
- Fading out the marble's marks when finer than a pixel: no gain.
- Glow in an 11-bit format: it rounds down at each of twelve passes, which dims the glow and shifts the metered exposure.
- A 454-triangle railing far off: the lamps shone through.
- From Neon's audit: temporal accumulation (would lag when turning) and dropping multisampling were not built.

## What is left, and its price at hero
| Change | Saves about | Price |
|---|---|---|
| No multisampling (`?msaa=1`) | 1.5 ms | Jagged, crawling stone edges, unless another kind of smoothing replaces it |
| Air at 0.375 scale (`?fog=0.375`) | 0.3 to 0.6 ms | Softer air at stone edges: up to 18 levels on an 8 by 8 block |
| 350,000 flakes (`?flakes=350000`) | 0.3 to 0.7 ms | Visibly thinner snow |
| Stone levels at 4 to 6 and 14 to 18 m | 0.2 to 0.5 ms | Less detail on the third to sixth lion |
| Fewer steps through the air (`?steps=14`) | nothing measurable | |

These were timed over two rounds each, before the last change, so they are rougher than the tables above.

Measure with `scripts/bench.mjs`; the README says how.

## Railing up close (later the same night)
Six bays of 26,000 triangles close to and 6,000 in the middle, stone and snow with a grain, rime and gloss. Same method, two or three rounds, one run each.
Now: hero 7.5 ms median and 9.0 at the 95th percentile, rail 6.1 and 7.4. Before, in the same run: 6.8 and 8.2, 5.5 and 6.5.

| Added to a frame, ms | hero | rail |
|---|---|---|
| First version | 1.3 to 1.6 | 1.9 to 2.2 |
| As it is now | 0.7 | 0.7 |
| Of which the new shapes | 0.5 | 0.25 |

- **Two reads of an uncompressed 128-texel solid texture (8 MB each) were nearly all of the shader's cost**: 0.8 ms at hero, 1.6 at rail.
  Flat 512-texel tiles laid on whichever way the surface mostly faces look the same.
- Light from the scene's own directions, gloss and glints together: 0.15 ms.
- Skipping grain beyond the distance where it shows, and marble under snow, gained nothing measurable while the solid blocks were read.
- Grain bent by noise to hide its repeat drew swirls like a fingerprint when the noise was fine; slow noise did not.

## After the night run (2026-12-23)
`before-night` against `night`, in turns in one Chrome, scaled to 1650 MHz, 1680x945, walking. Milliseconds, median (95th percentile).

| | hero | rail | deck |
|---|---|---|---|
| Before | 6.6 (8.0) | 5.2 (6.3) | 3.4 (4.1) |
| After | 7.7 (10.1) | 6.7 (8.9) | 3.7 (4.3) |

- The solids pass takes all of the difference: 2.6 times the triangles a bay up close, and the grain of stone and snow.
- Free when idle, measured with and without: lightning's branches in every stone pixel, and the lights across the lake.
- Colour by place costs nothing that can be measured: rays carry one more number, a mean mood, and look its colour up at the end.
- `above` (a second bridge) adds about 4 ms at hero while it is on.
